"""Check the whole admitted reference corpus through the real isolated evaluator.

This is a verifier compatibility check, not a model benchmark: candidates are
the admitted reference solutions, generation costs are inapplicable, and every
result keeps reference_code/fixture scope. Never run reference Python on host.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    args = parser.parse_args()
    from posttrainlab.cli import code_checkout
    from posttrainlab.code_eval import evaluate_candidates, load_eval_bundle, prepare_eval_bundle
    from posttrainlab.provenance import canonical_sha256, file_sha256
    from posttrainlab.training_run import _admitted_splits, _read_hashed

    head, dirty = code_checkout()
    if dirty:
        raise ValueError("reference verification requires a clean committed source checkout")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "kind": "reference_verifier_check", "ok": False,
              "evidence_level": "reference_code", "fixture": True,
              "model_quality_evaluated": False, "model_execution_verified": False,
              "code_revision": head, "split": args.split, "errors": []}
    try:
        bundle = prepare_eval_bundle(args.admission, args.protocol, root / "bundle", split=args.split)
        if bundle.get("ok") is not True:
            raise ValueError("bundle preparation failed: " + "; ".join(bundle.get("errors", [])))
        manifest_path = root / "bundle" / "bundle_manifest.json"
        bundle, tasks, _ = load_eval_bundle(manifest_path)
        admission, _ = _read_hashed(args.admission.resolve())
        selected = _admitted_splits(admission, args.admission.resolve().parent)[args.split]
        payload = selected["path"].read_bytes()
        import hashlib
        if hashlib.sha256(payload).hexdigest() != bundle["source_split_sha256"]:
            raise ValueError("reference bytes differ from the frozen admitted split")
        references = {row["id"]: row["answer"] for line in payload.split(b"\n") if line
                      for row in [json.loads(line)]}
        if set(references) != set(bundle["task_ids"]):
            raise ValueError("reference task set differs from frozen tasks")
        policy = {"base_model_id": "posttrainlab/reference-code",
                  "base_model_revision": admission["source"]["revision"],
                  "tokenizer_revision": admission["source"]["revision"],
                  "adapter_sha256": None,
                  "chat_template_sha256": canonical_sha256("reference_code_has_no_tokenizer")}
        policy_hash = canonical_sha256(policy)
        predictions_path = root / "reference_predictions.jsonl"
        with predictions_path.open("x", encoding="utf-8") as handle:
            for task in tasks:
                row = {"task_id": task["task_id"], "completion": references[task["task_id"]],
                       "completion_tokens": 0, "prompt_tokens": 0,
                       "policy_sha256": policy_hash, "protocol_sha256": bundle["protocol_sha256"],
                       "public_tasks_sha256": bundle["files"]["public_tasks.jsonl"]["sha256"],
                       "task_sha256": task["task_sha256"]}
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        execution = {"backend": "reference_code", "device": "none", "dtype": "none"}
        generation = {
            "schema_version": 1, "kind": "code_generation", "ok": True, "status": "completed",
            "fixture": True, "evidence_level": "reference_code", "model_execution_verified": False,
            "code_revision": head, "policy": policy, "policy_sha256": policy_hash,
            "protocol_sha256": bundle["protocol_sha256"], "bundle_id": bundle["bundle_id"],
            "public_tasks_sha256": bundle["files"]["public_tasks.jsonl"]["sha256"],
            "generation_config_sha256": bundle["generation_config_sha256"],
            "execution_config": execution, "execution_config_sha256": canonical_sha256(execution),
            "predictions": {"sha256": file_sha256(predictions_path), "records": len(tasks)},
        }
        generation["manifest_id"] = canonical_sha256(generation)
        generation_path = root / "reference_generation_manifest.json"
        generation_path.write_text(json.dumps(generation, indent=2) + "\n", encoding="utf-8")
        evaluated = evaluate_candidates(manifest_path, predictions_path, generation_path,
                                        root / "evaluation", allow_fixture=True)
        report["evaluation_status"] = evaluated["status"]
        report["evaluation_manifest"] = str(root / "evaluation" / "evaluation_manifest.json")
        report["bundle_id"] = bundle["bundle_id"]
        report["task_count"] = len(tasks)
        report["metrics"] = evaluated.get("metrics")
        report["sandbox_preflight"] = evaluated.get("sandbox_preflight")
        if evaluated.get("ok") is not True:
            raise RuntimeError("reference evaluation failed: " + "; ".join(evaluated.get("errors", [])))
        if evaluated["model_quality_evaluated"] is not False:
            raise RuntimeError("reference verifier check cannot claim model quality")
        results_path = root / "evaluation" / "results.jsonl"
        outcomes = [json.loads(line) for line in results_path.read_text().splitlines()]
        report["reference_failures"] = [{"task_id": row["task_id"], "status": row["status"]}
                                        for row in outcomes if not row["success"]]
        report["ok"] = not report["reference_failures"]
        if not report["ok"]:
            report["errors"].append("Some admitted reference solutions failed; inspect without removing tasks")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        after, dirty = code_checkout()
        if dirty or after != head:
            report.update(ok=False)
            report["errors"].append("source checkout changed during reference verification")
        with (root / "reference_check.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
