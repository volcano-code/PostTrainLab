"""One-use recovery of already verified Phase 3.0 artifacts; no candidate execution."""
import hashlib
import json
import os
import re
import stat
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

REPO = "volcano-code/PostTrainLab"
SOURCE = "0a3a09d320eaf8dfc33c290c4b315e1351289d8f"
EXPECTED_TREE = "6501ce48265209fbf06eafc5013134ce3c74bee6"
ROOT = Path("evidence/phase3_0-2026-12-05")
ARTIFACTS = [
    {"name":"phase30-repair-cpu-evidence","id":15922325577,"size":632905,
     "sha256":"3eba5d806a173f8550ad7c8ce5af1fdd42a6cff8929c955e7972474bc46cf9cc"},
    {"name":"phase0-python-3.11","id":15922290433,"size":13059,
     "sha256":"cac00a41e7b740696d7582e46602c0bf34db04468f11ce53f76b02fa8768d5b5"},
    {"name":"phase0-python-3.12","id":15921514686,"size":13063,
     "sha256":"821b3feb5c7ad53a6300f5f9b65fe3eaf2930127762540edbf751c16d207f39d"},
]

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None

def api_request(url):
    return urllib.request.Request(url, headers={
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })

with urllib.request.urlopen(api_request(f"https://api.github.com/repos/{REPO}/actions/runs/47494832015"), timeout=60) as response:
    live = json.load(response)
if live["head_sha"] != SOURCE or live["conclusion"] != "success":
    raise RuntimeError("source CI identity/conclusion differs")
metadata = json.loads((ROOT / "github_metadata.json").read_text())
assert metadata["source_commit"] == SOURCE
assert len(metadata["jobs"]["jobs"]) == 8
assert all(x["conclusion"] == "success" for x in metadata["jobs"]["jobs"])
index = []
for item in ARTIFACTS:
    url = f"https://api.github.com/repos/{REPO}/actions/artifacts/{item['id']}/zip"
    try:
        with urllib.request.build_opener(NoRedirect()).open(api_request(url), timeout=60) as response:
            payload = response.read(50000001)
    except urllib.error.HTTPError as error:
        if error.code not in (301, 302, 303, 307, 308):
            raise RuntimeError("artifact API download failed") from None
        location = error.headers.get("Location")
        if not location or not location.startswith("https://"):
            raise RuntimeError("invalid artifact redirect")
        # Do not forward the GitHub token to the signed storage URL.
        with urllib.request.urlopen(location, timeout=60) as response:
            payload = response.read(50000001)
    if len(payload) != item["size"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
        raise RuntimeError("artifact ZIP differs from the previously verified identity")
    zip_path = Path(os.environ["RUNNER_TEMP"]) / (item["name"] + ".zip")
    zip_path.write_bytes(payload)
    members, seen, total = [], set(), 0
    with zipfile.ZipFile(zip_path) as archive:
        if len(archive.infolist()) > 3000:
            raise ValueError("too many ZIP members")
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
                    or info.filename in seen or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError("unsafe ZIP path")
            seen.add(info.filename)
            if info.is_dir():
                continue
            total += info.file_size
            if total > 100000000 or info.file_size > 20000000:
                raise ValueError("ZIP expansion limit")
            content = archive.read(info)
            digest = hashlib.sha256(content).hexdigest()
            keep = path.suffix.lower() in {".json", ".jsonl"}
            relative = "raw/" + item["name"] + "/" + str(path) if keep else None
            if keep:
                target = ROOT / relative
                if target.is_symlink() or any(p.is_symlink() for p in target.parents):
                    raise ValueError("archive output symlink")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != content:
                    raise RuntimeError("already uploaded raw evidence differs from the source ZIP")
                target.write_bytes(content)
            members.append({"member": info.filename, "bytes": len(content), "sha256": digest,
                            "archived": keep, "archive_path": relative})
    index.append({"artifact_id": item["id"], "name": item["name"], "zip_bytes": len(payload),
                  "zip_sha256": item["sha256"], "github_digest_verified": True, "members": members})
    print(json.dumps({"artifact": item["name"], "verified": True, "members": len(members)}), flush=True)
(ROOT / "zip_member_index.json").write_text(
    json.dumps({"schema_version": 1, "artifacts": index}, ensure_ascii=False, indent=2) + "\n")

raw = ROOT / "raw/phase30-repair-cpu-evidence"
def read(name):
    return json.loads((raw / name).read_text())
check, supervision = read("repair_check.json"), read("supervision_check.json")
partitions = {s: read(s + "_bundle/repair_manifest.json")["partition"] for s in ("train", "dev", "test")}
contracts = []
for artifact in ("phase0-python-3.11", "phase0-python-3.12"):
    path = next((ROOT / "raw" / artifact).rglob("*.json"))
    result = json.loads(path.read_text())
    contracts.append({"artifact": artifact,
        "tests_collected": int(re.search(r"Ran (\d+) tests", result["checks"][0]["stderr"]).group(1)),
        "dependency_guard_skips": 1, "ok": result["ok"],
        "code_revision": result["commit"], "dirty": result["dirty"]})
summary = {
    "schema_version":1,"phase":"3.0","version":"0.8.0","date":"2026-12-05","time_zone":"Asia/Shanghai",
    "evidence_level":"software_fixture","implementation_commit":metadata["source_commit"],
    "implementation_tree":metadata["source_tree"],"workflow_run_id":metadata["workflow_run"]["id"],
    "workflow_url":metadata["workflow_run"]["html_url"],
    "jobs":[{k:j[k] for k in ("id","name","status","conclusion")} for j in metadata["jobs"]["jobs"]],
    "contract_tests":contracts,"integration_checks":{"total":len(check["checks"]),"passed":sum(x["passed"] for x in check["checks"])},
    "partitions":partitions,"reference_repair":read("train_reference_run/repair_run.json")["summary"],
    "reference_export_examples":read("train_reference_export/repair_sft_manifest.json")["example_count"],
    "tiny_model_execution":check["tiny_model_execution"],"supervision":supervision,
    "archive":{
        "raw_json_jsonl_count":sum(m["archived"] for a in index for m in a["members"]),
        "raw_json_jsonl_bytes":sum(m["bytes"] for a in index for m in a["members"] if m["archived"]),
        "zip_digest_verified_count":sum(a["github_digest_verified"] for a in index),
        "excluded_members":[{"artifact":a["name"],**m} for a in index for m in a["members"] if not m["archived"]]},
    "limitations":[
        "Reference/scripted repair successes are software acceptance, not model scores.",
        "The random tiny model generated invalid Python on both turns; it consumed static controller rejection feedback, not Docker feedback.",
        "SFT export and real-tokenizer label preparation are implemented; no multi-turn SFT optimizer was run.",
        "No online multi-turn GRPO or behavior-logprob rollout adapter is implemented.",
        "No full pretrained Qwen3.5-2B CUDA run or capability improvement is established.",
        "Controller-only final tests were publicly available upstream; this is not an uncontaminated benchmark."],
    "model_quality_evaluated":False,"gpu_compatibility_verified":False,"online_multi_turn_rl_trained":False,
}
original_audit = json.loads((ROOT / "independent_audit.json").read_text())
summary["independent_audit"] = {
    "checks_total":len(original_audit["checks"]),"checks_passed":sum(x["passed"] for x in original_audit["checks"]),
    "production_modules_imported":original_audit["production_modules_imported"],
    "source_files_fingerprint":original_audit["source_files_fingerprint"],
    "model_loss_recomputed_by_this_audit":False}
(ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
report_path = Path(os.environ["RUNNER_TEMP"]) / "phase30-recovery-audit.json"
subprocess.run(["python", "scripts/audit_phase30_artifacts.py", "--artifact-dir", str(raw),
                "--output", str(report_path)], check=True)
recovered_audit = json.loads(report_path.read_text())
for key in ("checks", "metrics", "source_files_fingerprint", "audit_script_sha256", "source_commit"):
    if original_audit.get(key) != recovered_audit.get(key):
        raise RuntimeError("independent recovery audit differs: " + key)
assert recovered_audit["ok"] is True

# Remove only this one-use recovery workflow/script; neither reaches main.
Path(".github/workflows/archive-phase30-evidence.yml").unlink()
Path("scripts/recover_phase30_archive.py").unlink()
subprocess.run(["git", "add", "-A"], check=True)
subprocess.run(["git", "add", "-f", "--", str(ROOT)], check=True)
tree = subprocess.check_output(["git", "write-tree"], text=True).strip()
print(json.dumps({"expected_tree": EXPECTED_TREE, "recovered_tree": tree,
                  "identical": tree == EXPECTED_TREE}), flush=True)
if tree != EXPECTED_TREE:
    subprocess.run(["git", "diff", "--cached", "--stat"], check=True)
    raise RuntimeError("recovered complete tree differs from the pre-offline checkpoint")
env = dict(os.environ, GIT_AUTHOR_NAME="github-actions[bot]",
           GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com",
           GIT_COMMITTER_NAME="github-actions[bot]",
           GIT_COMMITTER_EMAIL="41898282+github-actions[bot]@users.noreply.github.com")
commit = subprocess.check_output(
    ["git", "commit-tree", tree, "-p", SOURCE, "-m",
     "docs: archive verified multi-turn repair evidence and independent reconciliation"],
    text=True, env=env).strip()
# New completion branch only. Root will review and advance main with a lease.
subprocess.run(["git", "push", "origin", commit + ":refs/heads/archive/phase30-evidence-complete"], check=True)
print(json.dumps({"completion_commit": commit, "tree": tree, "main_updated": False}), flush=True)
