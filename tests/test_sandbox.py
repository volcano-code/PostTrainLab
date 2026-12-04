"""Pure verifier and Docker transport tests; no candidate source runs on the host."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import subprocess
import time
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from posttrainlab.sandbox import CandidateFailure, DockerSandbox, _RPC, validate_sandbox_config
from posttrainlab.verifier import (
    WireValueError, compile_verifier, decode_value, encode_value,
    validate_verifier,
)


IMAGE = "python@sha256:" + "a" * 64


class VerifierTests(unittest.TestCase):
    def test_typed_values_preserve_sets_tuples_complex_and_mapping_keys(self):
        value = {("pair", 1): [True, None, 2.5, 1 + 2j, {3, 4}, frozenset((5, 6))]}
        self.assertEqual(decode_value(encode_value(value)), value)
        worker_path = Path(__file__).resolve().parents[1] / "sandbox/python_worker.py"
        spec = importlib.util.spec_from_file_location("worker_codec_only", worker_path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)  # Definitions only; main/candidate execution is never called.
        self.assertEqual(decode_value(worker.encode_value(value)), value)
        self.assertEqual(worker.decode_value(encode_value(value)), value)

    def test_worker_counter_is_plain_bounded_mapping_on_host(self):
        worker_path = Path(__file__).resolve().parents[1] / "sandbox/python_worker.py"
        spec = importlib.util.spec_from_file_location("worker_codec_only", worker_path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)  # Codec definitions only; never candidate execution.
        value = Counter([10, 10, 20, 30, 30, 30])
        decoded = decode_value(worker.encode_value(value))
        self.assertIs(type(decoded), dict)
        self.assertEqual(decoded, {10: 2, 20: 1, 30: 3})
        self.assertEqual(decode_value(worker.encode_value([value])), [decoded])
        with self.assertRaises(WireValueError):
            encode_value(value)  # Host still accepts exact builtin values only.
        with self.assertRaises(WireValueError):
            decode_value({"t": "Counter", "v": []})
        with self.assertRaises(ValueError):
            worker.encode_value(Counter(range(8193)))

        class CustomCounter(Counter):
            pass

        with self.assertRaises(ValueError):
            worker.encode_value(CustomCounter(value))

    def test_typed_wire_rejects_objects_nonfinite_duplicates_and_amplification(self):
        invalid = [
            {"t": "object", "v": "os.system"}, {"t": "float", "v": float("inf")},
            {"t": "int", "v": "01"}, {"t": "int", "v": "1" * 1301},
            {"t": "str", "v": "x" * 65537}, {"t": "none", "v": None},
            {"t": "dict", "v": [[{"t": "int", "v": "1"}, {"t": "none"}],
                                    [{"t": "bool", "v": True}, {"t": "none"}]]},
        ]
        for value in invalid:
            with self.subTest(value=type(value)), self.assertRaises(WireValueError):
                decode_value(value)
        nested = {"t": "none"}
        for _ in range(34):
            nested = {"t": "list", "v": [nested]}
        with self.assertRaises(WireValueError):
            decode_value(nested)
        with self.assertRaises(WireValueError):
            encode_value(object())

    def test_assertion_evaluation_preserves_actual_comparison_and_call_inputs(self):
        calls = []

        def remote(name, args, kwargs):
            calls.append((name, args, kwargs))
            return {"f": lambda a: a + 1, "values": lambda: [3, 2, 3]}[name](*args, **kwargs)

        plan = compile_verifier(["assert f(2) == 3", "assert set(values()) == {2, 3}"], [])
        self.assertTrue(plan.check(remote)["success"])
        self.assertEqual(calls, [("f", [2], {}), ("values", [], {})])
        self.assertFalse(plan.check(lambda *args: 0)["success"])

    def test_truth_projection_is_limited_to_boolean_contexts_and_short_circuits(self):
        raw = Mock(side_effect=AssertionError("value RPC should not be used"))
        truth = Mock(side_effect=lambda name, args, kwargs: bool(args[0]))
        plan = compile_verifier([
            "assert match(1)", "assert not match(0)",
            "assert match(1) or never_called()", "assert match(1) and not match(0)",
            "assert not (match(0) or match(0))",
        ], [], candidate_names=["match", "never_called"])
        result = plan.check(raw, truth_call=truth)
        self.assertTrue(result["success"])
        self.assertEqual(result["candidate_calls"], 7)
        self.assertEqual(truth.call_count, 7)
        self.assertTrue(all(call.args[0] == "match" for call in truth.call_args_list))
        raw.assert_not_called()

    def test_value_equality_identity_arguments_and_boolop_values_never_get_projected(self):
        raw = Mock(return_value=[1])
        truth = Mock(side_effect=AssertionError("comparison value must not become True"))
        plan = compile_verifier([
            "assert value() == [1]", "assert value() is not True",
            "assert value() != True", "assert (value() or never_called()) == [1]",
            "assert len(value()) == 1",
        ], [], candidate_names=["value", "never_called"])
        self.assertTrue(plan.check(raw, truth_call=truth)["success"])
        self.assertEqual(raw.call_count, 5)
        truth.assert_not_called()
        raw.reset_mock()
        projected = Mock(return_value=True)
        plan = compile_verifier(["assert consume(value())"], [], candidate_names=["consume", "value"])
        self.assertTrue(plan.check(raw, truth_call=projected)["success"])
        raw.assert_called_once_with("value", [], {})
        projected.assert_called_once_with("consume", [[1]], {})

    def test_truth_projection_rejects_nonbooleans_without_invoking_host_magic(self):
        class NeverTruthTestOnHost:
            def __bool__(self):
                raise AssertionError("candidate magic method reached controller")

        plan = compile_verifier(["assert value()"], [], candidate_names=["value"])
        for value in (1, [], "truthy", NeverTruthTestOnHost()):
            with self.subTest(kind=type(value).__name__), self.assertRaises(WireValueError):
                plan.check(Mock(), truth_call=lambda *args: value)
        # Without the callback, the compatibility path still rejects nonprimitive
        # objects before Python's root assertion truth test can invoke __bool__.
        with self.assertRaises(WireValueError):
            plan.check(lambda *args: NeverTruthTestOnHost())

    def test_truth_projection_shares_candidate_call_budget(self):
        plan = compile_verifier(["assert value() and value()"] * 128, [], candidate_names=["value"])
        truth = Mock(return_value=True)
        with self.assertRaisesRegex(WireValueError, "call count"):
            plan.check(Mock(), truth_call=truth)
        self.assertEqual(truth.call_count, 128)

    def test_math_complex_negative_and_named_underscore_candidates(self):
        plan = compile_verifier([
            "assert math.isclose(f(-2), 2.0, rel_tol=1e-8)",
            "assert z() == (1 + 2j)", "assert _sum([1, 2]) == 3",
        ], ["import math"])
        values = {"f": 2, "z": 1 + 2j, "_sum": 3}
        self.assertTrue(plan.check(lambda name, args, kwargs: values[name])["success"])

    def test_declared_builtin_name_is_candidate_and_keeps_host_comparison(self):
        calls = []
        plan = compile_verifier(["assert sum(10, 15) == 6"], [], candidate_names=["sum"])
        outcome = plan.check(lambda name, args, kwargs: calls.append((name, args, kwargs)) or 6)
        self.assertTrue(outcome["success"])
        self.assertEqual(calls, [("sum", [10, 15], {})])
        self.assertEqual(outcome["candidate_calls"], 1)
        self.assertFalse(plan.check(lambda *args: 5)["success"])

    def test_undeclared_builtin_stays_host_intrinsic(self):
        calls = []
        plan = compile_verifier(["assert sum([value(), 2]) == 3"], [], candidate_names=["value"])
        outcome = plan.check(lambda name, args, kwargs: calls.append((name, args, kwargs)) or 0)
        self.assertFalse(outcome["success"])
        self.assertEqual(calls, [("value", [], {})])
        self.assertEqual(outcome["candidate_calls"], 1)

    def test_explicit_candidate_names_reject_unknown_calls_and_invalid_declarations(self):
        for names in ([], ["different"], ["f", "f"], ["__import__"], ["class"], [1], "f"):
            with self.subTest(names=names):
                self.assertTrue(validate_verifier(["assert f() == 1"], [], candidate_names=names))
        self.assertEqual(validate_verifier(["assert f() == 1"], [], candidate_names=["f"]), [])
        self.assertEqual(validate_verifier(["assert f() == 1"], []), [])

    def test_expected_outputs_and_assertion_text_never_enter_candidate_call(self):
        observed = []
        plan = compile_verifier(["assert answer('input-only') == 'private-expected-value'"], [])
        plan.check(lambda name, args, kwargs: observed.append((name, args, kwargs)) or "wrong")
        self.assertEqual(observed, [("answer", ["input-only"], {})])
        self.assertNotIn("private-expected-value", json.dumps(observed))

    def test_host_dangerous_syntax_and_imports_are_rejected_statically(self):
        bad = [
            (["import os; assert True"], []), (["assert (x := 1) == 1"], []),
            (["assert [x for x in [1]] == [1]"], []), (["assert (lambda: 1)() == 1"], []),
            (["assert value().__class__ == int"], []), (["assert os.system('bad') == 0"], ["import os"]),
            (["assert __import__('os')"], []), (["assert f(**{'x': 1})"], []),
            (["assert True"], ["import math; print('bad')"]),
            (["assert True"], ["from math import *"]),
            (["assert True"], ["from . import math"]),
        ]
        for tests, imports in bad:
            with self.subTest(tests=tests):
                self.assertTrue(validate_verifier(tests, imports))

    def test_host_sequence_repetition_and_power_are_guarded_before_allocation(self):
        for test in ("assert f() * 1000000000 == []", "assert f() ** 1000000000 == 0"):
            plan = compile_verifier([test], [])
            with self.assertRaises(WireValueError):
                plan.check(lambda *args: [1] if " * " in test else 2)

    def test_system_size_is_narrowly_allowlisted(self):
        plan = compile_verifier(["assert f() == sys.getsizeof((1, 2))"], [])
        self.assertTrue(plan.check(lambda *args: __import__("sys").getsizeof((1, 2)))["success"])
        self.assertTrue(validate_verifier(["assert sys.exit(0)"], []))


class DockerPolicyTests(unittest.TestCase):
    def test_config_requires_immutable_image_and_bounded_typed_resources(self):
        self.assertEqual(validate_sandbox_config({"image": IMAGE}), [])
        for update in ({"image": "python:latest"}, {"memory_mb": True}, {"wall_time_seconds": float("inf")},
                       {"cpus": 10**1000}, {"output_bytes": 0}, {"network": "host"}):
            self.assertTrue(validate_sandbox_config({"image": IMAGE, **update}))

    def test_missing_docker_never_executes_candidate_or_spawns_host_process(self):
        with patch("posttrainlab.sandbox.shutil.which", return_value=None), \
             patch("posttrainlab.sandbox.subprocess.Popen") as process:
            result = DockerSandbox({"image": IMAGE}).run("raise RuntimeError('not executed')", ["assert f() == 1"], [])
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertFalse(result["candidate_executed"])
        process.assert_not_called()

    def test_unknown_declared_interface_fails_before_docker_preflight(self):
        sandbox = DockerSandbox({"image": IMAGE})
        with patch.object(sandbox, "preflight") as preflight, \
             patch("posttrainlab.sandbox.subprocess.Popen") as process:
            result = sandbox.run("def f(): return 1", ["assert f() == 1"], [], candidate_names=[])
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "unsupported_verifier")
        self.assertFalse(result["candidate_executed"])
        preflight.assert_not_called()
        process.assert_not_called()

    def test_preflight_inspects_resource_enforcement_image_and_implementation(self):
        sandbox = DockerSandbox({"image": IMAGE})
        info = {"OSType": "linux", "SecurityOptions": ["name=seccomp,profile=builtin"],
                "MemoryLimit": True, "SwapLimit": True, "PidsLimit": True, "CpuCfsQuota": True,
                "ServerVersion": "test", "CgroupVersion": "2"}

        def control(args):
            payload = ([{"Endpoints": {"docker": {"Host": "unix:///var/run/docker.sock"}}}]
                       if args[0] == "context" else info if args[0] == "info"
                       else [{"Id": "sha256:" + "b" * 64, "Os": "linux", "Architecture": "amd64"}])
            return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")

        with patch("posttrainlab.sandbox.shutil.which", return_value="/usr/bin/docker"), \
             patch.dict(os.environ, {"DOCKER_HOST": ""}), patch.object(sandbox, "_control", side_effect=control):
            result = sandbox.preflight()
            self.assertTrue(result["ok"], result)
            self.assertEqual(len(result["implementation_sha256"]), 64)
            self.assertEqual(set(result["implementation_files"]), {"sandbox.py", "verifier.py", "python_worker.py"})
            info["CpuCfsQuota"] = False
            self.assertFalse(sandbox.preflight()["ok"])
            info["CpuCfsQuota"] = True
            info["SecurityOptions"] = ["name=seccomp,profile=unconfined"]
            self.assertFalse(sandbox.preflight()["ok"])

    def test_flags_enforce_isolation_and_do_not_ignore_hash_seed(self):
        sandbox = DockerSandbox({"image": IMAGE})
        sandbox._ready = {"image_id": "sha256:" + "b" * 64}
        command = sandbox._create_arguments("unit-fixture")
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
                     "--security-opt=no-new-privileges:true", "--pids-limit=32",
                     "--memory=256m", "--memory-swap=256m", "--pull=never", "--ipc=none",
                     "--env=PYTHONHASHSEED=0", "--env=PYTHONPATH=", "--log-driver=none"):
            self.assertIn(flag, command)
        self.assertNotIn("-I", command)
        self.assertNotIn("--privileged", command)
        self.assertEqual(sum("type=bind" in arg for arg in command), 1)


class DockerStartupClassificationTests(unittest.TestCase):
    def run_mock(self, *, bootstrap=True, request_results=None, state=None, inspect_failed=False,
                 require_disconnected=False, disconnect_failed=False, tests=None):
        sandbox = DockerSandbox({"image": IMAGE})
        sandbox._ready = {
            "ok": True, "image": IMAGE, "image_id": "sha256:" + "b" * 64,
            "worker_sha256": hashlib.sha256(sandbox.worker.read_bytes()).hexdigest(),
            "implementation_sha256": "c" * 64,
        }
        state = state or {"Status": "exited", "Running": False, "OOMKilled": False,
                          "ExitCode": 0, "Error": "", "StartedAt": "2026-12-03T00:00:00Z"}
        process = Mock()
        process.poll.return_value = 0
        if disconnect_failed:
            process.stdout.close.side_effect = OSError("failed pipe close")
        rpc = Mock(read_bytes=0)
        if not bootstrap:
            rpc.wait_ready.side_effect = CandidateFailure("runtime_error", "worker ended")
        rpc.request.side_effect = request_results or [None, 1]

        def control(args):
            if args[0] == "create":
                return subprocess.CompletedProcess(args, 0, "d" * 64 + "\n", "")
            if args[0] == "inspect":
                return subprocess.CompletedProcess(args, 1 if inspect_failed else 0, json.dumps(state), "")
            if args[0] == "rm" and require_disconnected:
                # Reproduce the actual CI failure mode: forced removal is held
                # up by a still-attached, backpressured output client.
                if not all(stream.close.called for stream in (process.stdin, process.stdout, process.stderr)) or not process.wait.called:
                    raise subprocess.TimeoutExpired(["docker", "rm"], 15)
            return subprocess.CompletedProcess(args, 0, "removed\n", "")

        with patch.object(sandbox, "_control", side_effect=control), \
             patch("posttrainlab.sandbox.subprocess.Popen", return_value=process), \
             patch("posttrainlab.sandbox._RPC", return_value=rpc):
            result = sandbox.run("candidate source remains unexecuted in this mock", tests or ["assert f() == 1"], [])
        return result, rpc

    def test_truth_projection_rpc_contains_no_expected_tests_and_preserves_raw_comparison(self):
        result, rpc = self.run_mock(request_results=[None, True, False, 2],
                                    tests=["assert match('yes')", "assert not match('no')", "assert value() == 2"])
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["success"])
        self.assertEqual(result["candidate_calls"], 3)
        self.assertEqual(result["candidate_truth_calls"], 2)
        requests = [call.args[0] for call in rpc.request.call_args_list]
        self.assertEqual([request.get("return_projection") for request in requests[1:]], ["truth", "truth", None])
        self.assertEqual([request["name"] for request in requests[1:]], ["match", "match", "value"])
        self.assertNotIn("assert ", json.dumps(requests))
        self.assertTrue(all(set(request) <= {"op", "name", "return_projection", "args", "kwargs"}
                            for request in requests[1:]))

    def test_invalid_truth_result_is_candidate_protocol_failure(self):
        result, _ = self.run_mock(request_results=[None, 1], tests=["assert value()"])
        self.assertTrue(result["ok"])
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "runtime_error")
        self.assertTrue(result["cleanup_confirmed"])

    def test_oci_failure_before_ready_is_infrastructure_not_model_failure(self):
        state = {"Status": "created", "Running": False, "OOMKilled": False,
                 "ExitCode": 128, "Error": "OCI runtime startup failure", "StartedAt": "0001-01-01T00:00:00Z"}
        result, rpc = self.run_mock(bootstrap=False, state=state)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertFalse(result["candidate_executed"])
        self.assertFalse(result["worker_ready"])
        self.assertTrue(result["cleanup_confirmed"])
        rpc.request.assert_not_called()

    def test_missing_worker_python_or_bootstrap_failure_is_infrastructure(self):
        result, rpc = self.run_mock(bootstrap=False)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "infrastructure_error")
        rpc.request.assert_not_called()

    def test_real_candidate_exit_zero_after_ready_remains_model_failure(self):
        result, _ = self.run_mock(request_results=[CandidateFailure("runtime_error", "worker ended")])
        self.assertTrue(result["ok"])
        self.assertFalse(result["success"])
        self.assertTrue(result["worker_ready"])
        self.assertEqual(result["status"], "runtime_error")
        self.assertEqual(result["container_state"]["exit_code"], 0)

    def test_oom_after_ready_remains_model_failure(self):
        state = {"Status": "exited", "Running": False, "OOMKilled": True,
                 "ExitCode": 137, "Error": "", "StartedAt": "2026-12-03T00:00:00Z"}
        result, _ = self.run_mock(state=state, request_results=[None, CandidateFailure("runtime_error", "worker ended")])
        self.assertTrue(result["ok"])
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "runtime_error")
        self.assertTrue(result["container_state"]["oom_killed"])
        self.assertEqual(result["candidate_calls"], 1)

    def test_unverifiable_container_state_invalidates_a_pass(self):
        result, _ = self.run_mock(inspect_failed=True)
        self.assertFalse(result["ok"])
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertTrue(result["cleanup_confirmed"])

    def test_output_limit_disconnects_attach_before_forced_container_removal(self):
        result, _ = self.run_mock(
            request_results=[None, CandidateFailure("output_limit", "attached output exceeds byte budget")],
            require_disconnected=True,
        )
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "output_limit")
        self.assertTrue(result["attachment_disconnected"])
        self.assertTrue(result["cleanup_confirmed"])

    def test_attachment_failure_still_attempts_removal_and_invalidates_a_pass(self):
        result, _ = self.run_mock(disconnect_failed=True, require_disconnected=True)
        self.assertFalse(result["ok"])
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertFalse(result["attachment_disconnected"])
        self.assertTrue(result["cleanup_confirmed"])


class RPCTransportTests(unittest.TestCase):
    def setUp(self):
        self.fds = []
        self.streams = []
        pairs = [os.pipe() for _ in range(3)]
        self.input_read, input_write = pairs[0]
        output_read, self.output_write = pairs[1]
        error_read, self.error_write = pairs[2]
        self.fds.extend((self.input_read, self.output_write, self.error_write))
        self.process = types.SimpleNamespace(
            stdin=os.fdopen(input_write, "wb", buffering=0),
            stdout=os.fdopen(output_read, "rb", buffering=0),
            stderr=os.fdopen(error_read, "rb", buffering=0),
        )
        self.streams.extend((self.process.stdin, self.process.stdout, self.process.stderr))
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for stream in self.streams:
            stream.close()
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def rpc(self, seconds=0.1, limit=1024):
        rpc = _RPC(self.process, time.monotonic() + seconds, limit)
        self.addCleanup(rpc.close)
        return rpc

    def test_reads_typed_result_not_claimed_success_flag(self):
        response = {"id": 0, "ok": True, "value": encode_value((1, 2))}
        os.write(self.output_write, json.dumps(response).encode() + b"\n")
        self.assertEqual(self.rpc().request({"op": "call"}), (1, 2))

    def test_ready_handshake_consumes_no_candidate_input(self):
        os.write(self.output_write, b'{"event":"ready","protocol":"posttrainlab-function-rpc-v1"}\n')
        self.assertEqual(self.rpc().wait_ready()["event"], "ready")
        os.set_blocking(self.input_read, False)
        with self.assertRaises(BlockingIOError):
            os.read(self.input_read, 1)

    def test_forged_verdict_and_wrong_request_id_fail(self):
        for response in ({"id": 0, "success": True}, {"id": False, "ok": True, "value": {"t": "none"}}):
            os.write(self.output_write, json.dumps(response).encode() + b"\n")
            with self.assertRaises(CandidateFailure):
                self.rpc().request({"op": "call"})

    def test_raw_output_flood_is_bounded(self):
        os.write(self.output_write, b"x" * 1025)
        with self.assertRaises(CandidateFailure) as caught:
            self.rpc(limit=1024).request({"op": "call"})
        self.assertEqual(caught.exception.status, "output_limit")

    def test_deadline_covers_nonreading_worker_input(self):
        started = time.monotonic()
        with self.assertRaises(CandidateFailure) as caught:
            self.rpc(seconds=0.03).request({"code": "x" * 131072})
        self.assertEqual(caught.exception.status, "timeout")
        self.assertLess(time.monotonic() - started, 0.5)

    def test_premature_clean_eof_is_not_success(self):
        os.close(self.output_write)
        os.close(self.error_write)
        with self.assertRaises(CandidateFailure) as caught:
            self.rpc().request({"op": "call"})
        self.assertEqual(caught.exception.status, "runtime_error")


if __name__ == "__main__":
    unittest.main()
