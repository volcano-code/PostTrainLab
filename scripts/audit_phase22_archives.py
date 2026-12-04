"""Read-only byte identity audit of GitHub ZIPs, extraction index and raw files."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/phase2_2-2026-12-04"
ARCHIVES = ROOT / "outputs/phase22-artifact-zips"
COMMIT = "3b226b822ef657f11abab26b38978685603ca90d"
RUN = 47318847554


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def main():
    metadata_payload = (EVIDENCE / "github_metadata.json").read_bytes()
    index_payload = (ARCHIVES / "archive-index.json").read_bytes()
    metadata, index = json.loads(metadata_payload), json.loads(index_payload)
    require(metadata["repository"] == "volcano-code/PostTrainLab" and metadata["source_commit"] == COMMIT, "metadata source differs")
    run = metadata["workflow_run"]
    require(run["id"] == RUN and run["head_sha"] == COMMIT and run["status"] == "completed" and run["conclusion"] == "success", "workflow identity/conclusion differs")
    require(len(metadata["jobs"]) == 6 and all(job["status"] == "completed" and job["conclusion"] == "success" for job in metadata["jobs"]), "not all six jobs succeeded")
    artifacts = {artifact["name"]: artifact for artifact in metadata["artifacts"]}
    require(set(artifacts) == set(index) and len(artifacts) == 6, "archive inventory differs from GitHub metadata")
    files, outputs = {}, []
    for name, artifact in artifacts.items():
        original = index[name]
        payload = (ARCHIVES / f"{name}.zip").read_bytes()
        require(artifact["id"] == original["id"] and artifact["expired"] is False, "artifact identity/expiry differs")
        require(artifact["workflow_run"]["id"] == RUN and artifact["workflow_run"]["head_sha"] == COMMIT, "artifact belongs to another run/source")
        require(artifact["digest"] == "sha256:" + digest(payload) and original["zip_sha256"] == digest(payload)
                and original["zip_bytes"] == len(payload), "ZIP bytes differ from GitHub digest and extraction index")
        member_bytes = 0
        with zipfile.ZipFile(ARCHIVES / f"{name}.zip") as archive:
            members = [item.filename for item in archive.infolist() if not item.is_dir()]
            require(len(members) == len(set(members)), "duplicate ZIP member names")
            require(set(members) == {item["artifact_member"] for item in original["files"]}, "ZIP member coverage differs")
            for item in original["files"]:
                member = archive.read(item["artifact_member"])
                relative = Path(item["path"])
                require(not relative.is_absolute() and ".." not in relative.parts and relative.parts[0] == "raw", "raw index path escapes evidence directory")
                path = EVIDENCE / relative
                require(not path.is_symlink() and path.read_bytes() == member, "raw downloaded member bytes changed")
                require(item["sha256"] == digest(member) and item["bytes"] == len(member), "raw member hash/size differs")
                require(str(relative) not in files, "duplicate raw artifact path")
                files[str(relative)] = item["sha256"]
                member_bytes += len(member)
        outputs.append({"name": name, "artifact_id": artifact["id"], "zip_sha256": digest(payload),
                        "members": len(original["files"]), "member_bytes": member_bytes})
    actual = {str(path.relative_to(EVIDENCE)) for path in (EVIDENCE / "raw").rglob("*") if path.is_file()}
    require(actual == set(files), "raw artifact directory coverage differs from downloaded archives")
    report = {
        "schema_version": 1, "kind": "independent_github_artifact_byte_audit", "ok": True,
        "source_commit": COMMIT, "workflow_run_id": RUN, "successful_jobs": 6,
        "github_metadata_sha256": digest(metadata_payload), "extraction_index_sha256": digest(index_payload),
        "zip_digests_verified_against_github": len(outputs), "raw_member_byte_comparisons": len(files),
        "total_raw_bytes": sum(item["member_bytes"] for item in outputs), "artifacts": outputs,
        "audit_script_sha256": digest(Path(__file__).read_bytes()),
        "network_metadata_retrieved_by": "parent agent; audit reads the preserved original metadata snapshot",
        "artifact_bytes_mutated": False,
    }
    destination = ROOT / "outputs/phase22-archive-independent-audit.json"
    require(not destination.exists(), "audit output already exists")
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
