"""Verify opt-in public observations with the real scorer and typed RPC decoder."""

import hashlib
import json
import os
import unittest
from unittest.mock import Mock, patch

from posttrainlab.sandbox import DockerSandbox
from posttrainlab.verifier import encode_value


def success(value):
    return {"ok": True, "value": encode_value(value)}


class PublicObservationTests(unittest.TestCase):
    def evaluate(self, assertion, *responses, load=None, **options):
        sandbox = DockerSandbox({"image": "sha256:" + "a" * 64})
        sandbox._ready = {
            "ok": True, "image": sandbox.config["image"], "image_id": sandbox.config["image"],
            "worker_sha256": hashlib.sha256(sandbox.worker.read_bytes()).hexdigest(),
            "implementation_sha256": "b" * 64,
        }
        process = Mock()
        process.poll.return_value = 0
        for stream in ("stdin", "stdout", "stderr"):
            reader, writer = os.pipe()
            self.addCleanup(os.close, reader if stream == "stdin" else writer)
            pipe = os.fdopen(writer, "wb") if stream == "stdin" else os.fdopen(reader, "rb")
            self.addCleanup(pipe.close)
            setattr(process, stream, pipe)
        state = {"StartedAt": "2026-12-12T00:00:00Z", "Error": ""}
        controls = [Mock(returncode=0, stdout=text) for text in ("a" * 64, json.dumps(state), "")]
        ready = {"event": "ready", "protocol": "posttrainlab-function-rpc-v1"}
        messages = [ready] + [{"id": i, **r} for i, r in enumerate((load or success(None), *responses))]
        with patch.object(sandbox, "_control", side_effect=controls), \
             patch("posttrainlab.sandbox.subprocess.Popen", return_value=process), \
             patch("posttrainlab.sandbox._RPC._message", side_effect=messages):
            return sandbox.run("unused", [assertion], [], **options)

    def test_default_off_and_scoring_unchanged_for_first_of_multiple_calls(self):
        args = ("assert f() == g()", success("private payload"), success(0))
        original = self.evaluate(*args)
        self.assertNotIn("diagnostic", original)
        result = self.evaluate(*args, public_diagnostics=True)
        for key in ("status", "candidate_calls", "tests_passed", "success"):
            self.assertEqual(result[key], original[key])
        self.assertEqual(result["status"], "assertion_failed")
        self.assertEqual(result["candidate_calls"], 2)
        self.assertEqual(result["diagnostic"],
                         {"projection": "value", "return_type": "str", "exception_type": None})
        self.assertNotIn("private payload", json.dumps(result))

    def test_truth_projection_does_not_claim_a_boolean_return_type(self):
        result = self.evaluate("assert f() and g()", success(False), public_diagnostics=True)
        self.assertEqual(result["candidate_calls"], 1)
        self.assertEqual(result["diagnostic"],
                         {"projection": "truth", "return_type": None, "exception_type": None})

    def test_only_allowlisted_exception_names_from_valid_failure_envelopes(self):
        for name in ("NameError", "TypeError", "IndexError", "AttributeError", "secret", ["secret"]):
            failure = {"ok": False, "error_type": name, "message": "secret"}
            result = self.evaluate("assert f() == 1", failure, public_diagnostics=True)
            expected = name if name in ("NameError", "TypeError", "IndexError", "AttributeError") else None
            self.assertEqual(result["status"], "runtime_error")
            self.assertEqual(result["diagnostic"],
                             {"return_type": None, "projection": "value", "exception_type": expected})
            self.assertNotIn("secret", json.dumps(result))
        failure = {"ok": False, "error_type": "SyntaxError"}
        result = self.evaluate("assert f()", load=failure, public_diagnostics=True)
        self.assertEqual(result["diagnostic"],
                         {"return_type": None, "projection": None, "exception_type": "SyntaxError"})

    def test_reject_invalid_opt_in_and_multiple_assertions_before_execution(self):
        sandbox = DockerSandbox({"image": "sha256:" + "a" * 64})
        for flag, count in ((1, 1), ("false", 1), (True, 0), (True, 2)):
            with self.assertRaises(ValueError):
                sandbox.run("unused", ["assert f()"] * count, [], public_diagnostics=flag)

    def test_shape_is_opt_in_and_omits_values(self):
        args = ("assert f() == 'one two'", success(["one","two"]))
        self.assertNotIn("structure", self.evaluate(*args, public_diagnostics=True))
        result = self.evaluate(*args, candidate_names=["f"], public_diagnostics=True, public_structure=True)
        self.assertEqual(result["structure"]["join"], "space")
        self.assertNotIn("one two", json.dumps(result))
        with self.assertRaises(ValueError):
            self.evaluate(*args, public_structure=True)
