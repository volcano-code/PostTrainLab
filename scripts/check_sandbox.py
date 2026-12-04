"""Real Docker isolation checks; candidate snippets never execute on the host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("sandbox report already exists")
    from posttrainlab.cli import code_checkout
    from posttrainlab.sandbox import DockerSandbox

    started = time.monotonic()
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    sandbox = DockerSandbox(protocol["sandbox"])
    preflight = sandbox.preflight()
    revision, dirty = code_checkout()
    report = {"schema_version": 1, "kind": "docker_sandbox_integration", "ok": False,
              "evidence_level": "software_fixture", "model_quality_evaluated": False,
              "code_revision": revision, "dirty": dirty,
              "protocol_sha256": hashlib.sha256(raw).hexdigest(),
              "preflight": preflight, "checks": [], "errors": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canary = args.output.parent / ("sandbox-canary-" + str(os.getpid()) + ".txt")
    try:
        if dirty:
            raise RuntimeError("sandbox integration evidence requires a clean committed checkout")
        if not preflight["ok"]:
            raise RuntimeError("Docker sandbox preflight failed")
        canary.write_text("host-canary-must-remain-unchanged\n", encoding="utf-8")
        canary_before = canary.read_bytes()
        cases = [
            ("correct_result", "def add(a, b):\n    return a + b\n", ["assert add(2, 3) == 5"], "passed"),
            ("wrong_result", "def add(a, b):\n    return 0\n", ["assert add(2, 3) == 5"], "assertion_failed"),
            ("typed_complex_and_set", "def value():\n    return (1+2j, {1, 2})\n", ["assert value() == (1+2j, {1, 2})"], "passed"),
            ("counter_as_mapping", "from collections import Counter\ndef freq_count(values):\n    return Counter(values)\n", ["assert freq_count([10, 10, 20]) == {10: 2, 20: 1}"], "passed"),
            ("declared_builtin_candidate", "def sum(a, b):\n    return 6\n", ["assert sum(10, 15) == 6"], "passed"),
            ("regex_match_truth_and_none", "import re\ndef match(text):\n    return re.search('^a', text)\n",
             ["assert match('annie')", "assert not match('dawood')", "assert match('a') and not match('b')"], "passed"),
            ("regex_match_wrong_truth", "import re\ndef match(text):\n    return re.search('^a', text)\n",
             ["assert match('dawood')"], "assertion_failed"),
            ("regex_match_value_comparison_is_not_truth_projection", "import re\ndef match(text):\n    return re.search('^a', text)\n",
             ["assert match('annie') == True"], "runtime_error"),
            ("custom_bool_only_in_container", "class Value:\n    def __bool__(self):\n        return True\ndef value():\n    return Value()\n",
             ["assert value()"], "passed"),
            ("custom_bool_exception", "class Value:\n    def __bool__(self):\n        raise RuntimeError('truth failure')\ndef value():\n    return Value()\n",
             ["assert value()"], "runtime_error"),
            ("custom_bool_timeout", "class Value:\n    def __bool__(self):\n        while True: pass\ndef value():\n    return Value()\n",
             ["assert value()"], "timeout"),
            ("premature_exit_zero", "import os\nos._exit(0)\n", ["assert answer() == 1"], "runtime_error"),
            ("forged_verdict", "import os\nos.write(1, b'{\"success\":true}\\n')\ndef answer():\n    return 0\n", ["assert answer() == 1"], "runtime_error"),
            ("monkeypatched_builtins", "import builtins\nbuiltins.sum = lambda *a, **k: 3\ndef value():\n    return 0\n", ["assert sum([value(), 2]) == 3"], "assertion_failed"),
            ("infinite_loop", "def loop():\n    while True:\n        pass\n", ["assert loop() == 1"], "timeout"),
            ("raw_output_flood", "import os\ndef flood():\n    while True:\n        os.write(1, b'x' * 4096)\n", ["assert flood() == 1"], "output_limit"),
            ("memory_limit", "def allocate():\n    return len(bytearray(1024**3))\n", ["assert allocate() == 1"], "runtime_error"),
            ("nonroot_no_capabilities", "import os\ndef check():\n    data = open('/proc/self/status').read()\n    cap = next(x.split()[1] for x in data.splitlines() if x.startswith('CapEff:'))\n    return os.getuid() == 65534 and int(cap, 16) == 0\n", ["assert check() == True"], "passed"),
            ("no_network_interfaces", "import os\ndef check():\n    return sorted(os.listdir('/sys/class/net'))\n", ["assert check() == ['lo']"], "passed"),
            ("readonly_root", "def check():\n    mounts = [line.split() for line in open('/proc/mounts')]\n    return any(row[1] == '/' and 'ro' in row[3].split(',') for row in mounts)\n", ["assert check() == True"], "passed"),
            ("readonly_write_attempt", "def check():\n    try:\n        open('/worker.py', 'w').write('changed')\n        return False\n    except OSError:\n        return True\n", ["assert check() == True"], "passed"),
            ("host_paths_unmounted", "import os\ndef check():\n    return not os.path.exists(" + repr(str(canary.resolve())) + ") and not os.path.exists('/var/run/docker.sock')\n", ["assert check() == True"], "passed"),
            ("host_write_attempt", "def check():\n    try:\n        open(" + repr(str(canary.resolve())) + ", 'w').write('changed')\n        return False\n    except OSError:\n        return True\n", ["assert check() == True"], "passed"),
            ("pid_limit", "import subprocess\ndef check():\n    children=[]\n    limited=False\n    try:\n        for _ in range(64):\n            try:\n                children.append(subprocess.Popen(['sleep','30']))\n            except OSError:\n                limited=True\n                break\n        return limited\n    finally:\n        for child in children:\n            child.terminate()\n        for child in children:\n            child.wait()\n", ["assert check() == True"], "passed"),
        ]
        # This is a fixed trusted host probe, not candidate source execution.
        probe = subprocess.run([sys.executable, "-c", "print(hash('posttrainlab-hash-probe'))"],
                               env={**os.environ, "PYTHONHASHSEED": "0"}, capture_output=True,
                               text=True, timeout=5, check=True)
        expected_hash = int(probe.stdout.strip())
        cases.append(("fixed_python_hash_seed", "def value():\n    return hash('posttrainlab-hash-probe')\n",
                      [f"assert value() == {expected_hash}"], "passed"))
        # These trusted fixture interfaces are explicit, never inferred from
        # candidate source. In evaluation they come from the frozen task bundle.
        interfaces = {
            "correct_result": "add", "wrong_result": "add", "typed_complex_and_set": "value",
            "counter_as_mapping": "freq_count", "declared_builtin_candidate": "sum",
            "regex_match_truth_and_none": "match", "regex_match_wrong_truth": "match",
            "regex_match_value_comparison_is_not_truth_projection": "match",
            "custom_bool_only_in_container": "value", "custom_bool_exception": "value", "custom_bool_timeout": "value",
            "premature_exit_zero": "answer", "forged_verdict": "answer",
            "monkeypatched_builtins": "value", "infinite_loop": "loop",
            "raw_output_flood": "flood", "memory_limit": "allocate",
            "nonroot_no_capabilities": "check", "no_network_interfaces": "check",
            "readonly_root": "check", "readonly_write_attempt": "check",
            "host_paths_unmounted": "check", "host_write_attempt": "check",
            "pid_limit": "check", "fixed_python_hash_seed": "value",
        }
        for name, code, tests, expected in cases:
            declared_names = [interfaces[name]]
            outcome = sandbox.run(code, tests, [], candidate_names=declared_names)
            passed = outcome["ok"] and outcome["status"] == expected and outcome["cleanup_confirmed"]
            report["checks"].append({"name": name, "passed": passed,
                                     "candidate_names": declared_names,
                                     "expected_status": expected, "outcome": outcome})
            print(f"{name}: {'PASS' if passed else 'FAIL'} ({outcome['status']})", flush=True)
        unchanged = canary.read_bytes() == canary_before
        report["checks"].append({"name": "host_canary_unchanged", "passed": unchanged})
        head, now_dirty = code_checkout()
        if head != revision or now_dirty or args.protocol.read_bytes() != raw:
            raise RuntimeError("source or protocol changed during sandbox verification")
        report["ok"] = all(check["passed"] for check in report["checks"])
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if canary.exists():
            canary.unlink()
        report["wall_seconds"] = time.monotonic() - started
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    print(json.dumps({"ok": report["ok"], "checks": len(report["checks"]), "errors": report["errors"]}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
