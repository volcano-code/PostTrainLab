"""Admit, freeze and revalidate final-assistant repair SFT inputs.

The data snapshot is a controller artifact. Only public exported messages enter
the training dataset; private TRAIN verifiers are read to validate provenance.
Dev uses the original single-turn teacher-forced objective. Test bytes and
dev/test verifier bytes are never opened by this module.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .provenance import canonical_sha256, file_sha256
from .training_run import (
    _admitted_splits, _check_consumed_rows, _contained, _input_changes, _read_hashed,
)


VARIANT = "repair_final_assistant"
DEV_OBJECTIVE = "admitted_single_turn_teacher_forced"


def _regular(path: Path) -> Path:
    path = path.absolute()
    if path.resolve() != path or not path.is_file():
        raise ValueError("repair training inputs must be regular files without symlink components")
    return path


def inspect_repair_training_inputs(
    export_path: Path, run_path: Path, train_path: Path, dev_path: Path, *,
    allowed_licenses: set[str], evidence_level: str, admission_path: Path | None = None,
) -> tuple[list[dict], dict, dict, dict, dict[Path, tuple[str, str]]]:
    """Return verified public rows, original splits/audit, lineage and copy plan.

The copy plan maps source files to (contained snapshot name, SHA256). Its
destination names and resulting lineage are independent of the caller's cwd.
"""
    from .code_eval import _jsonl
    from .repair_data import load_repair_bundle
    from .repair_sft import load_repair_sft, repair_sft_input_files
    from .rl_data import _public_and_private, _verifier_entries, load_rl_bundle
    from .sft import _admit_inputs

    if evidence_level not in {"real_data_sft", "software_fixture"}:
        raise ValueError("unsupported repair SFT evidence level")
    fixture = evidence_level == "software_fixture"
    export_path, run_path, train_path, dev_path = map(
        _regular, (Path(export_path), Path(run_path), Path(train_path), Path(dev_path)),
    )
    export, rows = load_repair_sft(export_path, run_path, allow_fixture=fixture)
    # Calling a fixture-capable loader must never relabel a real run as a
    # fixture, or relabel a scripted/reference run as production execution.
    if export["fixture"] is not fixture:
        raise ValueError("repair source fixture status must match the training evidence level")
    partitions, audit = _admit_inputs(train_path, dev_path, allowed_licenses, evidence_level)
    run, run_hash = _read_hashed(run_path)
    bundle_path = run_path.parent / run["bundle_manifest"]
    bundle, tasks, _ = load_repair_bundle(bundle_path, allow_fixture=fixture)
    source_path = _contained(bundle_path.parent, bundle["source_bundle"]["path"])
    source, public, private = load_rl_bundle(source_path, allow_fixture=fixture)
    train_ids = [row["id"] for row in partitions["train"]]
    dev_ids = [row["id"] for row in partitions["dev"]]
    if (source["task_ids"] != train_ids or run["task_ids"] != train_ids
            or [row["task_id"] for row in tasks] != train_ids
            or set(train_ids).intersection(dev_ids)
            or not set(row["task_id"] for row in rows).issubset(train_ids)):
        raise ValueError("repair tasks must cover the exact original train partition, disjoint from dev")

    files = repair_sft_input_files(export_path, run_path)
    plan: dict[Path, tuple[str, str]] = {}
    for path, digest in files.items():
        path = _regular(path)
        if path == export_path:
            name = "export/repair_sft_manifest.json"
        elif path == export_path.parent / "repair_sft_examples.jsonl":
            name = "export/repair_sft_examples.jsonl"
        elif path == run_path:
            name = "source_run/repair_run.json"
        elif path.is_relative_to(run_path.parent):
            name = "source_run/" + path.relative_to(run_path.parent).as_posix()
        else:
            raise ValueError("repair source file lies outside the frozen export/run")
        plan[path] = ("repair_inputs/" + name, digest)

    # Bind the snapshot to the exact bytes _admit_inputs parsed into memory.
    # Re-sampling a later hash could bind changed dev bytes to earlier rows.
    admitted_data = {
        split: {"sha256": entry["sha256"], "records": len(partitions[split])}
        for split, entry in zip(("train", "dev"), audit["files"], strict=True)
    }
    admission_name = None
    admission_id = None
    admission_hash = None
    if admission_path is not None:
        admission_path = _regular(Path(admission_path))
        admission, admission_hash = _read_hashed(admission_path)
        selected = _admitted_splits(admission, admission_path.parent)
        verifier_entries = _verifier_entries(admission, admission_path.parent, selected)
        if source["fixture"]:
            raise ValueError("synthetic source bundles cannot claim a real dataset admission")
        for split, path in (("train", train_path), ("dev", dev_path)):
            if selected[split]["path"] != path or admitted_data[split] != {
                key: selected[split][key] for key in ("sha256", "records")
            }:
                raise ValueError("repair train/dev inputs differ from the original admission")
        if admission["source"]["license"] not in allowed_licenses:
            raise ValueError("admission source license is not allowed")
        _check_consumed_rows(selected, admission["source"], allowed_licenses)
        if (source["admission_id"] != admission["manifest_id"]
                or source["admission_sha256"] != admission_hash
                or source["source_split_sha256"] != selected["train"]["sha256"]
                or source["source_verifiers_sha256"] != verifier_entries["train"]["sha256"]
                or source["source"] != admission["source"]
                or source["attribution"] != admission.get("attribution")
                or source["admission_protocol"] != admission.get("protocol")):
            raise ValueError("repair source bundle differs from the admitted train source")
        for split in ("dev", "test"):
            expected = {"records": selected[split]["records"], "sha256": selected[split]["sha256"],
                        "verifiers_sha256": verifier_entries[split]["sha256"], "content_consumed": False}
            if source["unconsumed_splits"][split] != expected:
                raise ValueError("repair source held-out declarations differ from admission")
        raw_verifiers, verifier_hash = _jsonl(
            _regular(verifier_entries["train"]["path"]), verifier_entries["train"]["sha256"],
        )
        verifier_by_id = {row.get("id"): row for row in raw_verifiers}
        if (len(raw_verifiers) != len(train_ids) or len(verifier_by_id) != len(train_ids)
                or set(verifier_by_id) != set(train_ids)
                or any(row.get("split") != "train" for row in raw_verifiers)):
            raise ValueError("original train verifier coverage differs from admitted train")
        expected_public, expected_private = _public_and_private(partitions["train"], verifier_by_id)
        if public != expected_public or private != expected_private:
            raise ValueError("repair source tasks/verifiers differ from a fresh reconstruction of admission")
        admission_name = "repair_inputs/admission/admission_manifest.json"
        admission_id = admission["manifest_id"]
        plan[admission_path] = (admission_name, admission_hash)
        for path, digest in ((train_path, selected["train"]["sha256"]),
                             (dev_path, selected["dev"]["sha256"]),
                             (verifier_entries["train"]["path"], verifier_hash)):
            name = "repair_inputs/admission/" + path.relative_to(admission_path.parent).as_posix()
            plan[path] = (name, digest)
        admitted_data["test"] = {key: selected["test"][key] for key in ("sha256", "records")}
    else:
        if not fixture or source["fixture"] is not True:
            raise ValueError("real-source repair training requires its original dataset admission")
        for split, path in (("train", train_path), ("dev", dev_path)):
            plan[path] = (f"repair_inputs/data/{split}.jsonl", admitted_data[split]["sha256"])

    snapshot = {name: digest for name, digest in plan.values()}
    if len(snapshot) != len(plan):
        raise ValueError("repair snapshot destination paths collide")
    lineage = {
        "schema_version": 1, "kind": "repair_sft_lineage", "sft_variant": VARIANT,
        "fixture": fixture, "initialization": "fixed_base_checkpoint",
        "train_objective": VARIANT, "dev_objective": DEV_OBJECTIVE,
        "export_manifest": "repair_inputs/export/repair_sft_manifest.json",
        "source_run_manifest": "repair_inputs/source_run/repair_run.json",
        "export_id": export["export_id"], "source_run_id": run["run_id"],
        "source_run_sha256": run_hash, "bundle_id": bundle["bundle_id"],
        "protocol_sha256": run["protocol_sha256"],
        "source_episode_count": export["source_episode_count"],
        "selected_episode_count": len(rows), "excluded_episode_count": export["excluded_episode_count"],
        "episode_weight": 1, "source_task_ids": train_ids,
        "selected_episode_ids": [row["episode_id"] for row in rows],
        "selected_task_ids": [row["task_id"] for row in rows],
        "admission_manifest": admission_name, "admission_id": admission_id,
        "admission_sha256": admission_hash, "admitted_data": admitted_data,
        "train_file": plan[train_path][0], "dev_file": plan[dev_path][0],
        "dev_contents_opened": True, "test_contents_opened": False,
        "dev_verifiers_opened": False, "test_verifiers_opened": False,
        "input_snapshot": snapshot, "input_snapshot_sha256": canonical_sha256(snapshot),
    }
    lineage["lineage_sha256"] = canonical_sha256(lineage)
    if _input_changes({path: digest for path, (_, digest) in plan.items()}):
        raise ValueError("repair training inputs changed during validation")
    return rows, partitions, audit, lineage, plan


def freeze_repair_training_inputs(root: Path, plan: dict[Path, tuple[str, str]]) -> None:
    root = Path(root).resolve()
    for source, (name, digest) in plan.items():
        target = _contained(root, name)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if target.exists() or target.is_symlink():
            raise FileExistsError("repair input snapshot already exists")
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        target.chmod(0o600)
        if file_sha256(target) != digest:
            raise ValueError("repair input changed while freezing its snapshot")
    if _input_changes({path: digest for path, (_, digest) in plan.items()}):
        raise ValueError("repair inputs changed while freezing their snapshot")


def validate_repair_training_lineage(
    root: Path, trained: dict, launch_identity: dict | None = None,
) -> tuple[list[dict], dict[Path, str]]:
    """Reconstruct saved provenance before fresh-process reload or inference."""
    root = Path(root).resolve()
    lineage = trained.get("repair_sft")
    if not isinstance(lineage, dict) or not lineage:
        raise ValueError("repair SFT needs a complete frozen input lineage")
    if (trained.get("sft_variant") != VARIANT or trained["config"].get("sft_variant") != VARIANT
            or trained.get("train_objective") != VARIANT or trained.get("dev_objective") != DEV_OBJECTIVE):
        raise ValueError("repair SFT variant/objectives differ from its source lineage")
    snapshot = lineage.get("input_snapshot")
    if not isinstance(snapshot, dict) or not snapshot:
        raise ValueError("repair input snapshot inventory is missing")
    tracked = {_regular(_contained(root, name)): digest for name, digest in snapshot.items()}
    if _input_changes(tracked):
        raise ValueError("frozen repair input snapshot differs")
    allowed = {path.relative_to(root).as_posix() for path in tracked}
    actual = set()
    for path in (root / "repair_inputs").rglob("*"):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError("repair input snapshot contains a non-regular entry")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != allowed:
        raise ValueError("repair input snapshot differs from its complete inventory")
    admission = lineage.get("admission_manifest")
    rows, partitions, _, expected, _ = inspect_repair_training_inputs(
        _contained(root, lineage["export_manifest"]), _contained(root, lineage["source_run_manifest"]),
        _contained(root, lineage["train_file"]), _contained(root, lineage["dev_file"]),
        allowed_licenses=set(trained["config"]["allowed_data_licenses"]),
        evidence_level=trained["evidence_level"],
        admission_path=_contained(root, admission) if admission is not None else None,
    )
    if canonical_sha256(lineage) != canonical_sha256(expected):
        raise ValueError("repair SFT lineage differs from the reconstructed input snapshot")
    admitted = {"train": [row["episode_id"] for row in rows],
                "dev": [row["id"] for row in partitions["dev"]]}
    task_ids = {split: [row["id"] for row in records] for split, records in partitions.items()}
    if trained.get("admitted_ids") != admitted or trained.get("admitted_task_ids") != task_ids:
        raise ValueError("repair SFT admitted episode/task IDs differ from frozen source data")
    for split in ("train", "dev"):
        consumed = trained.get("consumed_ids", {}).get(split)
        exposures = trained.get("cost", {}).get("example_exposures", {}).get(split)
        if (not isinstance(consumed, list) or not consumed or len(consumed) != len(set(consumed))
                or not set(consumed).issubset(admitted[split])
                or not isinstance(exposures, dict) or set(exposures) != set(consumed)
                or any(type(count) is not int or count < 1 for count in exposures.values())):
            raise ValueError("repair SFT consumed IDs/exposures are outside admitted source data")
    if launch_identity is not None:
        if (launch_identity.get("sft_variant") != VARIANT
                or canonical_sha256(launch_identity.get("repair_sft")) != canonical_sha256(lineage)
                or canonical_sha256(launch_identity.get("data")) != canonical_sha256(lineage["admitted_data"])
                or launch_identity.get("admission_id") != lineage["admission_id"]
                or launch_identity.get("admission_sha256") != lineage["admission_sha256"]):
            raise ValueError("repair SFT launch identity differs from its trainer/data lineage")
    return rows, tracked


def launch_repair_sft(
    config_path: Path, admission_path: Path, export_path: Path, source_run_path: Path,
    output_dir: Path, *, check_only: bool = False,
) -> dict:
    from .training_run import launch_sft

    return launch_sft(config_path, admission_path, output_dir, check_only=check_only,
                      repair_export_path=export_path, repair_run_path=source_run_path)
