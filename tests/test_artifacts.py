import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import (
    ArtifactError,
    SAMPLE_FIELDS,
    build_matched_pair_records,
    read_json_object,
    read_jsonl,
    samples_from_records,
    write_json,
    write_jsonl,
)
from fairbench.data.generator import GenerationConfig, generate_dataset


class ArtifactTests(unittest.TestCase):
    def test_jsonl_roundtrip_preserves_records_and_extra_fields(self):
        records = [
            {"sample_id": "b", "group": "group_b", "extra": 2},
            {"sample_id": "a", "group": "group_a", "extra": 1},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "records.jsonl"
            write_jsonl(path, records, required_fields={"sample_id", "group"})
            loaded = read_jsonl(path, required_fields={"sample_id", "group"})
        self.assertEqual(
            loaded,
            [
                {"extra": 1, "group": "group_a", "sample_id": "a"},
                {"extra": 2, "group": "group_b", "sample_id": "b"},
            ],
        )

    def test_malformed_records_raise_useful_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.jsonl"
            path.write_text('{"sample_id": "x"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "missing required fields"):
                read_jsonl(path, required_fields={"sample_id", "group"})

    def test_sample_artifact_roundtrip_reconstructs_samples(self):
        bundle = generate_dataset(GenerationConfig(seed=31, samples_per_group=1))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            write_jsonl(path, bundle.all_samples, required_fields=SAMPLE_FIELDS)
            loaded = samples_from_records(read_jsonl(path, required_fields=SAMPLE_FIELDS))
        self.assertEqual(
            sorted(bundle.all_samples, key=lambda sample: sample.sample_id),
            sorted(loaded, key=lambda sample: sample.sample_id),
        )

    def test_matched_pair_records_are_serializable(self):
        bundle = generate_dataset(GenerationConfig(seed=31, samples_per_group=1))
        records = build_matched_pair_records(bundle.members, bundle.non_members)
        self.assertEqual(len(records), len(bundle.members))
        self.assertIn("::", records[0]["pair_id"])

    def test_json_summary_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "summary.json"
            write_json(path, {"pairwise_mia_accuracy": 1.0, "group_count": 4})
            loaded = read_json_object(path, required_fields={"pairwise_mia_accuracy"})
        self.assertEqual(loaded["pairwise_mia_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
