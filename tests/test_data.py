"""Admission tests for leakage, provenance, malformed inputs, and byte identity."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.data import audit_dataset


def record(record_id: str = "sample-1", **changes: object) -> dict:
    result = {
        "id": record_id,
        "task_family": "math",
        "split": "train",
        "prompt": "Calculate two plus two.",
        "answer": "4",
        "source": {
            "uri": "https://example.org/corpus",
            "revision": "2026-11-01-v1",
            "license": "CC-BY-4.0",
        },
        "synthetic": False,
    }
    result.update(changes)
    return result


class DatasetAdmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_records(self, name: str, *records: dict) -> Path:
        path = self.root / name
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        return path

    def test_valid_corpus_counts_and_license_uncertainty(self) -> None:
        path = self.write_records(
            "valid.jsonl",
            record(),
            record("sample-2", split="dev", prompt="Calculate three plus four.", synthetic=True),
        )
        report = audit_dataset([path], {"CC-BY-4.0"})
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["split_counts"], {"train": 1, "dev": 1, "test": 0})
        self.assertEqual(report["synthetic_records"], 1)
        self.assertEqual(report["fixture_records"], 0)
        self.assertTrue(any("not verified" in message for message in report["warnings"]))

    def test_synthetic_data_and_fixture_counts_are_independent(self) -> None:
        path = self.write_records(
            "generated.jsonl",
            record("teacher-data", synthetic=True, fixture=False),
            record("fixture-data", prompt="An explicit fixture", synthetic=True, fixture=True),
            record("real-fixture", prompt="A non-generated fixture", synthetic=False, fixture=True),
        )
        report = audit_dataset([path], {"CC-BY-4.0"})
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["synthetic_records"], 2)
        self.assertEqual(report["fixture_records"], 2)

    def test_fixture_flag_is_optional_but_strictly_boolean(self) -> None:
        path = self.write_records("normal.jsonl", record(synthetic=True))
        report = audit_dataset([path])
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["fixture_records"], 0)
        for value in (1, 0, None, "false", []):
            with self.subTest(value=value):
                path = self.write_records("bad-fixture.jsonl", record(fixture=value))
                report = audit_dataset([path])
                self.assertFalse(report["ok"])
                self.assertTrue(any("fixture must" in item for item in report["errors"]))

    def test_normalized_prompt_leaks_across_files_even_with_different_answers(self) -> None:
        first = self.write_records("train.jsonl", record(prompt="ＳＯＬＶＥ\t x + 1"))
        second = self.write_records(
            "test.jsonl",
            record("sample-2", split="test", prompt="  solve  X + 1\n", answer="different"),
        )
        report = audit_dataset([first, second])
        self.assertFalse(report["ok"])
        self.assertTrue(any("cross-split prompt leakage" in item for item in report["errors"]))

    def test_same_split_duplicate_prompt_is_warning(self) -> None:
        path = self.write_records("same.jsonl", record(), record("sample-2", answer="FOUR"))
        report = audit_dataset([path])
        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(any("duplicate normalized prompt" in item for item in report["warnings"]))

    def test_group_leakage_without_prompt_overlap(self) -> None:
        path = self.write_records(
            "groups.jsonl",
            record(group_id="problem-origin-1"),
            record("sample-2", split="dev", prompt="A distinct paraphrase", group_id="problem-origin-1"),
        )
        report = audit_dataset([path])
        self.assertFalse(report["ok"])
        self.assertTrue(any("cross-split group leakage" in item for item in report["errors"]))
        self.assertFalse(any("prompt leakage" in item for item in report["errors"]))

    def test_duplicate_ids_checked_globally(self) -> None:
        first = self.write_records("a.jsonl", record())
        second = self.write_records("b.jsonl", record(prompt="Unrelated question"))
        report = audit_dataset([first, second])
        self.assertFalse(report["ok"])
        self.assertTrue(any("duplicate id" in item for item in report["errors"]))

    def test_bad_json_blank_lines_nonobjects_and_nonfinite_constants_rejected(self) -> None:
        path = self.root / "bad.jsonl"
        path.write_text("{broken\n\n[]\n{\"value\": NaN}\n", encoding="utf-8")
        report = audit_dataset([path])
        self.assertFalse(report["ok"])
        self.assertEqual(report["record_count"], 0)
        self.assertTrue(any("blank JSONL line" in item for item in report["errors"]))
        self.assertTrue(any("must be a JSON object" in item for item in report["errors"]))
        self.assertTrue(any("no JSON object records" in item for item in report["errors"]))

    def test_empty_and_missing_files_rejected_without_fake_fingerprint(self) -> None:
        empty = self.root / "empty.jsonl"
        empty.write_bytes(b"")
        self.assertFalse(audit_dataset([])["ok"])
        self.assertFalse(audit_dataset([empty])["ok"])
        missing = audit_dataset([self.root / "missing.jsonl"])
        self.assertFalse(missing["ok"])
        self.assertIsNone(missing["files"][0]["sha256"])

    def test_license_missing_or_not_allowlisted_rejected(self) -> None:
        for source in (
            {"uri": "https://example.org", "revision": "v1"},
            {"uri": "https://example.org", "revision": "v1", "license": "UNKNOWN"},
        ):
            with self.subTest(source=source):
                path = self.write_records("license.jsonl", record(source=source))
                report = audit_dataset([path], {"CC-BY-4.0"})
                self.assertFalse(report["ok"])
                self.assertTrue(any("source.license" in item for item in report["errors"]))

    def test_no_allowlist_does_not_claim_license_acceptance(self) -> None:
        path = self.write_records("license.jsonl", record())
        report = audit_dataset([path])
        self.assertTrue(report["ok"])
        self.assertTrue(any("No license allowlist" in item for item in report["warnings"]))
        self.assertTrue(any("no legal-compliance determination" in item for item in report["warnings"]))
        self.assertFalse(audit_dataset([path], set())["ok"])

    def test_non_git_revision_accepted_but_missing_revision_rejected(self) -> None:
        path = self.write_records("revision.jsonl", record())
        self.assertTrue(audit_dataset([path])["ok"])
        item = record()
        item["source"]["revision"] = " "
        path = self.write_records("revision.jsonl", item)
        report = audit_dataset([path])
        self.assertFalse(report["ok"])
        self.assertTrue(any("source.revision" in item for item in report["errors"]))

    def test_strict_required_field_types_and_unknown_split(self) -> None:
        cases = [
            {"id": 7}, {"task_family": " "}, {"split": "validation"},
            {"split": []}, {"prompt": []}, {"answer": None},
            {"synthetic": 1}, {"source": "corpus"}, {"group_id": ""},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                path = self.write_records("types.jsonl", record(**changes))
                self.assertFalse(audit_dataset([path])["ok"])

    def test_fingerprint_is_exact_bytes_deterministic_even_on_invalid_lines(self) -> None:
        path = self.write_records("bytes.jsonl", record(prompt="计算 2 + 2"))
        payload = path.read_bytes() + b"\n"
        path.write_bytes(payload)
        first = audit_dataset([path])
        second = audit_dataset([path])
        self.assertEqual(first, second)
        self.assertEqual(first["files"], [{"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}])
        self.assertFalse(first["ok"])

    def test_invalid_utf8_and_unpaired_unicode_surrogates_do_not_crash(self) -> None:
        path = self.root / "unicode.jsonl"
        path.write_bytes(b"\xff\n" + json.dumps(record(prompt="\ud800")).encode("ascii") + b"\n")
        report = audit_dataset([path])
        self.assertFalse(report["ok"])
        self.assertTrue(any("invalid UTF-8" in item for item in report["errors"]))
        self.assertTrue(any("prompt must be" in item for item in report["errors"]))
        self.assertEqual(report["files"][0]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_duplicate_json_keys_rejected(self) -> None:
        path = self.root / "duplicate-key.jsonl"
        path.write_text('{"id":"first","id":"second"}\n', encoding="utf-8")
        report = audit_dataset([path])
        self.assertFalse(report["ok"])
        self.assertTrue(any("duplicate object key" in item for item in report["errors"]))

    def test_report_does_not_dump_prompt_or_answer(self) -> None:
        secret_prompt = "PRIVATE-PROMPT-MARKER"
        secret_answer = "PRIVATE-ANSWER-MARKER"
        path = self.write_records(
            "privacy.jsonl",
            record(prompt=secret_prompt, answer=secret_answer),
            record("sample-2", prompt=secret_prompt, answer=secret_answer, split="test"),
        )
        encoded = json.dumps(audit_dataset([path]))
        self.assertNotIn(secret_prompt, encoded)
        self.assertNotIn(secret_answer, encoded)


if __name__ == "__main__":
    unittest.main()
