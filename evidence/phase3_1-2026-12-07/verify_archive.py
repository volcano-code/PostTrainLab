#!/usr/bin/env python3
"""Verify original CI ZIP/member bytes and readable reports using only stdlib.

This does not execute archived code, load pickle/optimizer files, run a model,
or repeat the numerical reload. Numerical results remain measured CI evidence.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent
    index = json.loads((root / "artifact_index.json").read_text())
    github = json.loads((root / "github_metadata.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    payload = (root / index["archive"]).read_bytes()
    assert len(payload) == index["archive_bytes"]
    assert digest(payload) == index["archive_sha256"]
    assert summary["source_commit"] == github["source_commit"]
    assert len(github["jobs"]) == 8 and all(job["conclusion"] == "success" for job in github["jobs"])
    artifacts = {item["name"] + ".zip": item for item in github["artifacts"]}
    entries = {(item["artifact"], item["path"]): item for item in index["members"]}
    assert len(entries) == len(index["members"])
    checked, copies, size = set(), 0, 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:xz") as archive:
        members = archive.getmembers()
        assert len(members) == len(artifacts) == index["zip_count"]
        assert {item.name for item in members} == set(artifacts)
        for member in members:
            assert member.isfile()
            artifact = artifacts[member.name]
            assert artifact["workflow_run"]["head_sha"] == github["source_commit"]
            original = archive.extractfile(member).read()
            assert len(original) == artifact["size_in_bytes"]
            assert digest(original) == artifact["digest"].removeprefix("sha256:")
            with zipfile.ZipFile(io.BytesIO(original)) as bundle:
                assert bundle.testzip() is None
                assert len(bundle.namelist()) == len(set(bundle.namelist()))
                for item in bundle.infolist():
                    name = PurePosixPath(item.filename)
                    assert not item.is_dir() and not name.is_absolute() and ".." not in name.parts
                    assert "\\" not in item.filename
                    key = (artifact["name"], item.filename)
                    expected = entries[key]
                    content = bundle.read(item)
                    assert len(content) == expected["bytes"] and digest(content) == expected["sha256"]
                    checked.add(key)
                    size += len(content)
                    if "readable_copy" in expected:
                        path = (root / expected["readable_copy"]).resolve()
                        assert path.is_relative_to(root) and path.read_bytes() == content
                        copies += 1
    assert checked == set(entries)
    assert len(checked) == index["member_count"] and size == index["original_member_bytes"]
    assert copies == index["readable_copy_count"]
    print(json.dumps({"ok": True, "source_commit": github["source_commit"],
                      "original_zips_verified": len(artifacts), "original_files_verified": len(checked),
                      "original_bytes_verified": size, "readable_copies_verified": copies,
                      "model_execution_repeated": False}, sort_keys=True))


if __name__ == "__main__":
    main()
