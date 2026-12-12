"""Docker-only execution of candidate functions with an independent host scorer.

The host never executes candidate source or verifier source. Assertions use the
restricted interpreter in ``verifier``; only function inputs enter a hardened
container. Docker absence, missing resource enforcement, and cleanup failures
invalidate an evaluation instead of falling back to a local Python subprocess.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import selectors
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .verifier import UnsupportedVerifier, WireValueError, compile_verifier, decode_value, encode_value


_PINNED_IMAGE = re.compile(r"(?:sha256:[0-9a-f]{64}|[a-zA-Z0-9][a-zA-Z0-9._/:-]*@sha256:[0-9a-f]{64})\Z")
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
_DEFAULTS = {"wall_time_seconds": 5.0, "memory_mb": 256, "cpus": 1.0,
             "pids_limit": 32, "output_bytes": 65536}


# Closed diagnostic vocabulary. Types describe decoded wire values (e.g. a
# Counter crosses as a dict), never arbitrary candidate classes or messages.
_RETURN_TYPES = (type(None), bool, int, float, complex, str, list, tuple, set, frozenset, dict)
_PUBLIC_EXCEPTIONS = frozenset({
    "AssertionError", "AttributeError", "ImportError", "IndentationError", "IndexError",
    "KeyError", "ModuleNotFoundError", "NameError", "OverflowError", "RecursionError",
    "RuntimeError", "StopIteration", "SyntaxError", "TypeError", "UnboundLocalError",
    "ValueError", "ZeroDivisionError",
})


class CandidateFailure(RuntimeError):
    def __init__(self, status: str, reason: str):
        self.status, self.reason = status, reason
        super().__init__(reason)


def _json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def _constant(value):
    raise ValueError("nonfinite JSON value")


def _json_bytes(value: bytes):
    return json.loads(value, object_pairs_hook=_json_object, parse_constant=_constant)


def _disconnect_attachment(process: subprocess.Popen) -> list[str]:
    """Release output backpressure before asking the daemon to remove a container.

    A flooding worker can fill the attach client's stdout pipe. Force-removing
    that container while the client remains attached can leave the daemon
    waiting for its output copier. Close all local pipe ends and reap the CLI
    first; each cleanup action is attempted even if an earlier action failed.
    """
    errors = []
    for stream in (process.stdin, process.stdout, process.stderr):
        try:
            if stream:
                stream.close()
        except (OSError, ValueError) as exc:
            errors.append("Docker attachment pipe cleanup failed: " + type(exc).__name__)
    try:
        if process.poll() is None:
            process.terminate()
    except OSError as exc:
        errors.append("Docker attachment termination failed: " + type(exc).__name__)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
            process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append("Docker attachment reap failed: " + type(exc).__name__)
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append("Docker attachment reap failed: " + type(exc).__name__)
    return errors


def validate_sandbox_config(config: Any) -> list[str]:
    if not isinstance(config, dict):
        return ["sandbox config must be an object"]
    errors = []
    if not isinstance(config.get("image"), str) or not _PINNED_IMAGE.fullmatch(config["image"]):
        errors.append("sandbox.image must be an immutable repository digest or local sha256 image ID")
    for key, minimum, maximum in (("memory_mb", 64, 4096), ("pids_limit", 8, 128),
                                  ("output_bytes", 1024, 1048576)):
        value = config.get(key, _DEFAULTS[key])
        if type(value) is not int or not minimum <= value <= maximum:
            errors.append(f"sandbox.{key} must be an integer in [{minimum}, {maximum}]")
    for key, maximum in (("wall_time_seconds", 60), ("cpus", 4)):
        value = config.get(key, _DEFAULTS[key])
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and 0 < value <= maximum
        except OverflowError:
            valid = False
        if not valid:
            errors.append(f"sandbox.{key} must be finite, positive, and <= {maximum}")
    unknown = set(config) - set(_DEFAULTS) - {"image"}
    if unknown:
        errors.append("unknown sandbox options: " + ", ".join(sorted(map(str, unknown))))
    return errors


class _RPC:
    """Bound all attached stdout/stderr bytes and every response by one deadline."""

    def __init__(self, process: subprocess.Popen, deadline: float, output_bytes: int):
        self.process, self.deadline, self.output_bytes = process, deadline, output_bytes
        self.selector = selectors.DefaultSelector()
        self.selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        self.selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        os.set_blocking(process.stdout.fileno(), False)
        os.set_blocking(process.stderr.fileno(), False)
        os.set_blocking(process.stdin.fileno(), False)
        self.buffer = bytearray()
        self.read_bytes = 0
        self.request_id = 0
        self.diagnostic: dict | None = None

    def close(self):
        self.selector.close()

    def _read_event(self, key):
        try:
            chunk = os.read(key.fileobj.fileno(), min(self.output_bytes + 1, 16384))
        except BlockingIOError:
            return
        if not chunk:
            self.selector.unregister(key.fileobj)
            return
        self.read_bytes += len(chunk)
        if self.read_bytes > self.output_bytes:
            raise CandidateFailure("output_limit", "attached output exceeds byte budget")
        if key.data == "stdout":
            self.buffer.extend(chunk)

    def _message(self):
        while True:
            if b"\n" in self.buffer:
                line, _, remainder = self.buffer.partition(b"\n")
                self.buffer[:] = remainder
                try:
                    response = _json_bytes(bytes(line))
                except (ValueError, UnicodeError, RecursionError) as exc:
                    raise CandidateFailure("runtime_error", "invalid worker response") from exc
                if not isinstance(response, dict):
                    raise CandidateFailure("runtime_error", "worker response must be an object")
                return response
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise CandidateFailure("timeout", "candidate wall-time limit")
            if not self.selector.get_map():
                raise CandidateFailure("runtime_error", "worker ended without a valid result")
            for key, _ in self.selector.select(min(remaining, 0.1)):
                self._read_event(key)

    def wait_ready(self):
        """No candidate source has been sent before this bootstrap acknowledgement."""
        response = self._message()
        if response != {"event": "ready", "protocol": "posttrainlab-function-rpc-v1"}:
            raise CandidateFailure("runtime_error", "worker bootstrap handshake is invalid")
        return response

    def request(self, payload: dict):
        if time.monotonic() >= self.deadline:
            raise CandidateFailure("timeout", "candidate wall-time limit")
        diagnostic = self.diagnostic
        first_call = (diagnostic is not None and diagnostic["projection"] is None
                      and payload.get("op") == "call")
        if first_call:
            diagnostic["projection"] = "truth" if payload.get("return_projection") == "truth" else "value"
        identifier = self.request_id
        self.request_id += 1
        payload = {"id": identifier, **payload}
        raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        # Nonblocking writes are deadline-bound too: a worker that stops reading
        # must not hang the controller while a large source/call fills its pipe.
        self.selector.register(self.process.stdin, selectors.EVENT_WRITE, "stdin")
        offset = 0
        try:
            while offset < len(raw):
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise CandidateFailure("timeout", "candidate wall-time limit")
                for key, _ in self.selector.select(min(remaining, 0.1)):
                    if key.data == "stdin":
                        try:
                            offset += os.write(key.fileobj.fileno(), raw[offset:offset + 16384])
                        except BlockingIOError:
                            continue
                        except (BrokenPipeError, OSError) as exc:
                            raise CandidateFailure("runtime_error", "worker closed its input") from exc
                    else:
                        self._read_event(key)
        finally:
            self.selector.unregister(self.process.stdin)
        response = self._message()
        if type(response.get("id")) is not int or response["id"] != identifier:
            raise CandidateFailure("runtime_error", "worker response ID mismatch")
        if response.get("ok") is not True:
            if diagnostic is not None and response.get("ok") is False:
                name = response.get("error_type")
                if type(name) is str and name in _PUBLIC_EXCEPTIONS:
                    diagnostic["exception_type"] = name
            status = "output_limit" if response.get("error_type") == "OverflowError" else "runtime_error"
            raise CandidateFailure(status, "candidate raised or returned an unsupported value")
        try:
            value = decode_value(response.get("value"))
            if first_call and diagnostic["projection"] == "value" and type(value) in _RETURN_TYPES:
                diagnostic["return_type"] = type(value).__name__
            return value
        except (WireValueError, UnicodeError, TypeError, RecursionError) as exc:
            raise CandidateFailure("runtime_error", "invalid typed worker result") from exc


class DockerSandbox:
    def __init__(self, config: dict):
        errors = validate_sandbox_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        self.config = {**_DEFAULTS, **config}
        self.worker = Path(__file__).resolve().parents[2] / "sandbox" / "python_worker.py"
        self._ready: dict | None = None

    @staticmethod
    def _control(arguments: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["docker", *arguments], capture_output=True, text=True,
                              timeout=15, check=False)

    def preflight(self) -> dict:
        report = {"ok": False, "backend": "docker", "errors": [], "candidate_executed": False}
        try:
            if shutil.which("docker") is None:
                raise RuntimeError("Docker CLI is unavailable; host execution is forbidden")
            if platform.system() != "Linux":
                raise RuntimeError("this sandbox profile requires a Linux controller")
            if not self.worker.is_file() or self.worker.is_symlink():
                raise RuntimeError("repository worker file is unavailable or is a symlink")
            context = self._control(["context", "inspect"])
            if context.returncode:
                raise RuntimeError("Docker context cannot be inspected")
            contexts = json.loads(context.stdout)
            endpoint = os.environ.get("DOCKER_HOST") or contexts[0]["Endpoints"]["docker"]["Host"]
            if not isinstance(endpoint, str) or not endpoint.startswith("unix://"):
                raise RuntimeError("only a local Unix-socket Docker daemon is supported")
            info_result = self._control(["info", "--format", "{{json .}}"])
            if info_result.returncode:
                raise RuntimeError("Docker daemon is unavailable")
            info = json.loads(info_result.stdout)
            if info.get("OSType") != "linux":
                raise RuntimeError("Linux containers are required")
            options = info.get("SecurityOptions", [])
            seccomp = isinstance(options, list) and any(
                isinstance(value, str) and "name=seccomp" in value.split(",")
                and bool({"profile=builtin", "profile=default"}.intersection(value.split(",")))
                and "unconfined" not in value.lower()
                for value in options
            )
            if not seccomp:
                raise RuntimeError("Docker seccomp enforcement is required")
            for feature in ("MemoryLimit", "SwapLimit", "PidsLimit", "CpuCfsQuota"):
                if info.get(feature) is not True:
                    raise RuntimeError(f"Docker resource enforcement is unavailable: {feature}")
            image_result = self._control(["image", "inspect", self.config["image"]])
            if image_result.returncode:
                raise RuntimeError("pinned sandbox image is not present; pull it explicitly before evaluation")
            inspected = json.loads(image_result.stdout)
            if not isinstance(inspected, list) or len(inspected) != 1:
                raise RuntimeError("unexpected image inspection result")
            entry = inspected[0]
            image_id = entry.get("Id")
            if not isinstance(image_id, str) or not _IMAGE_ID.fullmatch(image_id) or entry.get("Os") != "linux":
                raise RuntimeError("sandbox image must resolve to a Linux content-addressed image")
            report.update({
                "ok": True, "image": self.config["image"], "image_id": image_id,
                "image_architecture": entry.get("Architecture"),
                "docker_version": info.get("ServerVersion"),
                "cgroup_version": info.get("CgroupVersion"),
                "security_options": options,
                "worker_sha256": hashlib.sha256(self.worker.read_bytes()).hexdigest(),
                "limits": self.config,
                "controller_python": platform.python_version(),
                "controller_implementation": platform.python_implementation(),
                "controller_machine": platform.machine(),
                "controller_pointer_bits": 64 if sys.maxsize > 2**32 else 32,
                "python_hash_seed": 0,
                "isolation_scope": "hardened Docker container; shared host kernel, not a VM boundary",
            })
            implementation = {
                "sandbox.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "verifier.py": hashlib.sha256(Path(__file__).with_name("verifier.py").read_bytes()).hexdigest(),
                "python_worker.py": report["worker_sha256"],
            }
            report["implementation_files"] = implementation
            report["implementation_sha256"] = hashlib.sha256(
                json.dumps(implementation, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            self._ready = report
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
            report["errors"].append(str(exc))
            self._ready = None
        return report

    def _create_arguments(self, name: str) -> list[str]:
        config = self.config
        return [
            "create", "--interactive", "--name", name, "--pull=never",
            "--network=none", "--read-only", "--cap-drop=ALL",
            "--ipc=none",
            "--security-opt=no-new-privileges:true", "--user=65534:65534",
            f"--pids-limit={config['pids_limit']}", f"--memory={config['memory_mb']}m",
            f"--memory-swap={config['memory_mb']}m", f"--cpus={config['cpus']}",
            "--ulimit=nofile=64:64", "--ulimit=core=0:0",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16777216,mode=1777",
            "--mount", f"type=bind,src={self.worker},dst=/worker.py,readonly",
            "--workdir=/tmp", "--env=PYTHONDONTWRITEBYTECODE=1", "--env=PYTHONHASHSEED=0",
            "--env=PYTHONPATH=", "--env=TZ=UTC", "--log-driver=none",
            # -I implies -E, which would ignore the explicitly frozen hash seed.
            # -P/-s/-S omit unsafe path/user-site/automatic site initialization.
            self._ready["image_id"], "python", "-P", "-s", "-S", "-B", "-u", "/worker.py",
        ]

    def run(self, code: str, tests: list[str], imports: list[str], *,
            candidate_names: list[str] | None = None, public_diagnostics: bool = False,
            public_structure: bool = False) -> dict:
        """Enable diagnostics only for a caller-selected single public assertion."""
        if type(public_diagnostics) is not bool:
            raise ValueError("public_diagnostics must be boolean")
        if type(public_structure) is not bool or (public_structure and (not public_diagnostics or not candidate_names)):
            raise ValueError("public structure requires public diagnostics and candidate names")
        if public_diagnostics and (not isinstance(tests, list) or len(tests) != 1):
            raise ValueError("public diagnostics require one public assertion")
        started = time.monotonic()
        result = {"ok": False, "success": False, "status": "infrastructure_error",
                  "tests_passed": 0, "tests_total": len(tests) if isinstance(tests, list) else 0,
                  "candidate_calls": 0, "candidate_truth_calls": 0, "candidate_executed": False, "errors": [],
                  "worker_ready": False,
                  "attachment_disconnected": False,
                  "model_quality_evaluated": False, "cleanup_confirmed": False}
        if public_diagnostics:
            result["diagnostic"] = {"return_type": None, "exception_type": None, "projection": None}
        if public_structure:
            result["structure"] = None
        process = rpc = None
        name = "posttrainlab-" + uuid.uuid4().hex
        created = creation_attempted = False
        try:
            try:
                plan = compile_verifier(tests, imports, candidate_names=candidate_names)
            except (UnsupportedVerifier, ValueError, TypeError, RecursionError) as exc:
                result.update(status="unsupported_verifier", errors=[str(exc)])
                return result
            if not isinstance(code, str) or not code.strip() or len(code.encode("utf-8")) > 131072:
                result.update(ok=True, status="runtime_error", errors=["candidate source is empty or oversized"])
                return result
            ready = self._ready or self.preflight()
            if not ready["ok"]:
                result["errors"] = ready["errors"]
                return result
            if hashlib.sha256(self.worker.read_bytes()).hexdigest() != ready["worker_sha256"]:
                raise RuntimeError("sandbox worker changed after preflight")
            result["sandbox"] = {"image": ready["image"], "image_id": ready["image_id"],
                                  "worker_sha256": ready["worker_sha256"],
                                  "implementation_sha256": ready["implementation_sha256"],
                                  "limits": self.config}
            creation_attempted = True
            creation = self._control(self._create_arguments(name))
            if creation.returncode or not _CONTAINER_ID.fullmatch(creation.stdout.strip()):
                raise RuntimeError("Docker container creation failed")
            created = True
            process = subprocess.Popen(
                ["docker", "start", "--attach", "--interactive", name],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            )
            rpc = _RPC(process, time.monotonic() + self.config["wall_time_seconds"], self.config["output_bytes"])
            try:
                rpc.wait_ready()
                if public_diagnostics:
                    rpc.diagnostic = result["diagnostic"]
            except CandidateFailure as exc:
                raise RuntimeError("container worker did not complete bootstrap: " + exc.reason) from exc
            result["worker_ready"] = True
            result["candidate_executed"] = True
            rpc.request({"op": "load", "code": code, "imports": list(plan.imports),
                         "output_bytes": self.config["output_bytes"]})

            def call(function, args, kwargs):
                result["candidate_calls"] += 1
                value = rpc.request({"op": "call", "name": function,
                                     "args": encode_value(args), "kwargs": encode_value(kwargs)})
                if public_structure and result["candidate_calls"] == 1:
                    from .structure_feedback import observation
                    result["structure"] = observation(value, tests[0], candidate_names)
                return value

            def truth_call(function, args, kwargs):
                result["candidate_calls"] += 1
                result["candidate_truth_calls"] += 1
                return rpc.request({"op": "call", "name": function, "return_projection": "truth",
                                    "args": encode_value(args), "kwargs": encode_value(kwargs)})

            outcome = plan.check(call, truth_call=truth_call, progress=lambda count: result.update(tests_passed=count))
            result.update(outcome)
            result.update(ok=True, status="passed" if outcome["success"] else "assertion_failed")
        except CandidateFailure as exc:
            result.update(ok=True, success=False, status=exc.status, errors=[exc.reason])
        except (TypeError, ValueError, ArithmeticError, LookupError, WireValueError) as exc:
            # Inputs passed static verifier admission. Primitive operations can
            # still fail because the candidate returned the wrong type/value.
            result.update(ok=True, success=False, status="runtime_error", errors=[type(exc).__name__])
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            result.update(ok=False, success=False, status="infrastructure_error", errors=[str(exc)])
        finally:
            if rpc is not None:
                result["attached_output_bytes"] = rpc.read_bytes
                rpc.close()
            if created:
                try:
                    inspection = self._control(["inspect", "--format", "{{json .State}}", name])
                    if inspection.returncode:
                        raise RuntimeError("cannot inspect final container state")
                    state = json.loads(inspection.stdout)
                    if not isinstance(state, dict):
                        raise RuntimeError("invalid final container state")
                    started_at = state.get("StartedAt")
                    was_started = isinstance(started_at, str) and bool(started_at) and not started_at.startswith("0001-")
                    result["container_state"] = {
                        "status": state.get("Status"), "running": state.get("Running"),
                        "oom_killed": state.get("OOMKilled"), "exit_code": state.get("ExitCode"),
                        "started": was_started, "daemon_error": bool(state.get("Error")),
                    }
                    if state.get("Error") or not was_started:
                        raise RuntimeError("Docker container failed to start or reported an infrastructure error")
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    result.update(ok=False, success=False, status="infrastructure_error")
                    result["errors"].append(str(exc))
            if process is not None:
                attachment_errors = _disconnect_attachment(process)
                result["attachment_disconnected"] = not attachment_errors
                if attachment_errors:
                    result.update(ok=False, success=False, status="infrastructure_error")
                    result["errors"].extend(attachment_errors)
            if creation_attempted:
                try:
                    cleanup = self._control(["rm", "--force", name])
                    if cleanup.returncode and (created or "no such container" not in cleanup.stderr.lower()):
                        raise RuntimeError("container cleanup failed")
                    result["cleanup_confirmed"] = True
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    result.update(ok=False, success=False, status="infrastructure_error")
                    result["errors"].append(str(exc))
            result["wall_seconds"] = time.monotonic() - started
        return result
