"""Admission regressions use temporary records; they are not model benchmarks."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from posttrainlab.ingestion import _NoRedirects, fetch_mbpp, import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256


class MBPPAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base_config = json.loads(
            (
                Path(__file__).resolve().parents[1] / "configs/datasets/mbpp_sanitized.json"
            ).read_text()
        )

    def row(self, task_id, **updates):
        row = {
            "task_id": task_id,
            "source_file": "fixture.ipynb",
            "prompt": f"Task {task_id} specification.",
            "code": f"def f{task_id}():\n    return {task_id}\n",
            "test_imports": [],
            "test_list": [f"assert f{task_id}() == {task_id}"],
        }
        row.update(updates)
        return row

    def corpus(self, extra=()):
        return [self.row(2), self.row(11), self.row(511), self.row(601), *extra]

    def source(self, rows, name="raw.json"):
        raw = json.dumps(rows, ensure_ascii=False).encode()
        path = self.root / name
        path.write_bytes(raw)
        config = copy.deepcopy(self.base_config)
        counts = dict.fromkeys(("train", "dev", "test", "prompt"), 0)
        for row in rows:
            task_id = row["task_id"]
            split = (
                "prompt"
                if task_id <= 10
                else "test"
                if task_id <= 510
                else "dev"
                if task_id <= 600
                else "train"
            )
            counts[split] += 1
        config.update(
            sha256=hashlib.sha256(raw).hexdigest(),
            expected_records=len(rows),
            expected_split_counts=counts,
        )
        return path, config

    def admit(self, rows, destination="admitted"):
        path, config = self.source(rows)
        output = self.root / destination
        return import_mbpp(path, output, config), output

    def read(self, path):
        return [json.loads(x) for x in path.read_text().splitlines()]

    def test_provenance_hash_checked_before_parsing_and_no_partial_output(self):
        raw, config = self.source(self.corpus())
        raw.write_bytes(b"not JSON and modified bytes")
        result = import_mbpp(raw, self.root / "out", config)
        self.assertFalse(result["ok"])
        self.assertIn("SHA256 mismatch", result["errors"][0])
        self.assertFalse((self.root / "out").exists())

    def test_official_split_reserved_prompt_and_verifier_isolation(self):
        report, output = self.admit(self.corpus())
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["excluded_prompt_ids"], [2])
        self.assertEqual(report["split_counts"], {"train": 1, "dev": 1, "test": 1})
        self.assertEqual([x["upstream_task_id"] for x in self.read(output / "train.jsonl")], [601])
        for split in ("train", "dev", "test"):
            row = self.read(output / f"{split}.jsonl")[0]
            self.assertFalse(row["fixture"])
            self.assertFalse(row["synthetic"])
            self.assertNotIn("test_list", row)
            self.assertNotIn("test_imports", row)
            verifier = self.read(output / "verifiers" / f"{split}.jsonl")[0]
            self.assertEqual(row["id"], verifier["id"])
            self.assertIn("test_list", verifier)
        identity = dict(report)
        digest = identity.pop("manifest_id")
        self.assertEqual(digest, canonical_sha256(identity))
        for relative, metadata in report["output_files"].items():
            self.assertEqual(file_sha256(output / relative), metadata["sha256"])

    def test_prompt_and_ast_cross_split_duplicates_preserve_higher_priority(self):
        rows = self.corpus(
            [
                self.row(512, prompt="  Ｔａｓｋ 11 specification. "),
                self.row(602, code="def f511():\n    # changed comment\n    return 511\n"),
            ]
        )
        report, _ = self.admit(rows)
        self.assertTrue(report["ok"], report)
        self.assertEqual([r["task_id"] for r in report["quarantined"]], [512, 602])
        self.assertEqual(report["quarantined"][0]["retained_reference_ids"], [11])
        self.assertEqual(report["quarantined"][1]["retained_reference_ids"], [511])
        self.assertEqual(report["split_counts"], {"train": 1, "dev": 1, "test": 1})
        self.assertTrue(report["data_audit"]["ok"])

    def test_transitive_duplicate_component_not_order_dependent(self):
        test = self.row(11)
        dev = self.row(512, prompt=test["prompt"])
        train = self.row(602, code=dev["code"])
        other_train = self.row(603, prompt=train["prompt"])
        rows = self.corpus([dev, train, other_train])
        first, _ = self.admit(rows, "first")
        second, _ = self.admit(list(reversed(rows)), "second")
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)
        self.assertEqual(first["quarantined"], second["quarantined"])
        self.assertEqual([q["task_id"] for q in first["quarantined"]], [512, 602, 603])
        self.assertTrue(all(q["retained_reference_ids"] == [11] for q in first["quarantined"]))
        self.assertTrue(
            any("quarantined through cross-split component" in w for w in first["warnings"])
        )

    def test_same_split_duplicates_retained_and_reported(self):
        report, _ = self.admit(self.corpus([self.row(12, prompt=self.row(11)["prompt"])]))
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["split_counts"]["test"], 2)
        self.assertEqual(report["quarantined"], [])
        self.assertTrue(any("same-split" in w for w in report["warnings"]))

    def test_untrusted_code_and_test_strings_are_never_executed(self):
        marker = self.root / "executed"
        payload = f"open({str(marker)!r}, 'w').write('bad')"
        report, _ = self.admit(self.corpus([self.row(602, code=payload, test_list=[payload])]))
        self.assertTrue(report["ok"], report)
        self.assertFalse(marker.exists())

    def test_existing_output_preserved_even_when_empty_or_symlink(self):
        raw, config = self.source(self.corpus())
        out = self.root / "out"
        out.mkdir()
        sentinel = out / "keep"
        sentinel.write_text("user content")
        self.assertFalse(import_mbpp(raw, out, config)["ok"])
        self.assertEqual(sentinel.read_text(), "user content")
        link = self.root / "link"
        link.symlink_to(self.root / "nonexistent")
        self.assertFalse(import_mbpp(raw, link, config)["ok"])
        self.assertTrue(link.is_symlink())

    def test_bad_source_metadata_refused_before_mutation(self):
        raw, original = self.source(self.corpus())
        for updates in (
            {"revision": "master"},
            {"license": "Apache-2.0"},
            {"url": "http://localhost/dataset"},
            {"attribution": {}},
            {"expected_records": True},
        ):
            with self.subTest(updates=updates):
                config = {**original, **updates}
                self.assertFalse(import_mbpp(raw, self.root / "out", config)["ok"])
                self.assertFalse((self.root / "out").exists())

    def test_duplicate_and_bool_ids_bad_schemas_and_count_mismatch_refused(self):
        for mutate in (
            lambda rows: rows.append(copy.deepcopy(rows[-1])),
            lambda rows: rows[0].update(task_id=True),
            lambda rows: rows[0].update(task_id=975),
            lambda rows: rows[0].update(test_list="assert True"),
            lambda rows: rows[0].update(code="def invalid(:"),
        ):
            rows = self.corpus()
            raw, config = self.source(rows)
            mutate(rows)
            raw.write_text(json.dumps(rows))
            config["sha256"] = file_sha256(raw)
            result = import_mbpp(raw, self.root / "out", config)
            self.assertFalse(result["ok"], rows)
            self.assertFalse((self.root / "out").exists())

    def test_duplicate_json_keys_are_rejected_even_with_matching_digest(self):
        raw, config = self.source(self.corpus())
        content = raw.read_text().replace('"task_id": 2', '"task_id": 2, "task_id": 2', 1)
        raw.write_text(content)
        config["sha256"] = file_sha256(raw)
        self.assertFalse(import_mbpp(raw, self.root / "out", config)["ok"])

    def test_empty_partition_after_quarantine_fails_without_files(self):
        rows = self.corpus()
        rows[-1]["code"] = rows[1]["code"]
        report, output = self.admit(rows)
        self.assertFalse(report["ok"])
        self.assertFalse(output.exists())

    def test_independent_audit_failure_cleans_only_new_directory(self):
        raw, config = self.source(self.corpus())
        with patch("posttrainlab.ingestion.audit_dataset", return_value={"ok": False}):
            report = import_mbpp(raw, self.root / "out", config)
        self.assertFalse(report["ok"])
        self.assertFalse((self.root / "out").exists())
        self.assertTrue(raw.exists())

    def test_fetch_preserves_existing_file_and_rejects_redirect(self):
        target = self.root / "download.json"
        target.write_text("keep")
        with patch("posttrainlab.ingestion.urllib.request.build_opener") as opener:
            self.assertFalse(fetch_mbpp(self.base_config, target)["ok"])
            opener.assert_not_called()
        self.assertEqual(target.read_text(), "keep")
        req = urllib.request.Request(self.base_config["url"])
        with self.assertRaises(urllib.error.HTTPError):
            _NoRedirects().redirect_request(req, None, 302, "redirect", {}, "https://example.com/")

    def test_fetch_does_not_publish_a_hash_mismatch(self):
        class Response(io.BytesIO):
            def geturl(inner):
                return self.base_config["url"]

        with patch("posttrainlab.ingestion.urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = Response(b"tampered")
            report = fetch_mbpp(self.base_config, self.root / "download.json")
        self.assertFalse(report["ok"])
        self.assertFalse((self.root / "download.json").exists())
        self.assertFalse(list(self.root.glob(".mbpp-download-*")))


if __name__ == "__main__":
    unittest.main()
