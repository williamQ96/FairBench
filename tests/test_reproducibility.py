import json
import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.config import load_experiment_config
from fairbench.reproducibility import (
    RUN_MANIFEST_SCHEMA_VERSION,
    build_run_manifest,
    canonical_json_sha256,
    sha256_file,
    verify_run_manifest,
)


class ReproducibilityTests(unittest.TestCase):
    def test_canonical_json_hash_ignores_mapping_order(self):
        first = {"a": 1, "b": {"x": 2, "y": 3}}
        second = {"b": {"y": 3, "x": 2}, "a": 1}
        self.assertEqual(canonical_json_sha256(first), canonical_json_sha256(second))

    def test_manifest_verifier_detects_artifact_tampering(self):
        config = load_experiment_config("experiments/configs/tiny_trained_checkpoint.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            artifact_dir = root / "artifacts"
            artifact_dir.mkdir()
            sample_path = artifact_dir / "samples.jsonl"
            sample_path.write_text('{"sample_id":"one"}\n', encoding="utf-8")
            effective_config_path = artifact_dir / "experiment_config.json"
            write_json(effective_config_path, {"experiment_id": config.experiment_id})
            manifest_path = artifact_dir / "run_manifest.json"
            artifact_paths = {
                "samples": str(sample_path),
                "experiment_config": str(effective_config_path),
                "run_manifest": str(manifest_path),
            }
            manifest = build_run_manifest(
                config_path="experiments/configs/tiny_trained_checkpoint.json",
                config=config,
                output_dir=root,
                artifact_dir=artifact_dir,
                checkpoint_dir=str(root / "checkpoint-final"),
                artifact_paths=artifact_paths,
                counts={"members": 1},
                pairwise_mia_accuracy=0.5,
            )
            write_json(manifest_path, manifest)
            valid = verify_run_manifest(manifest_path)
            self.assertTrue(valid["valid"])
            self.assertEqual(valid["schema_version"], RUN_MANIFEST_SCHEMA_VERSION)
            self.assertEqual(valid["checked_artifact_count"], 2)

            sample_path.write_text('{"sample_id":"tampered"}\n', encoding="utf-8")
            invalid = verify_run_manifest(manifest_path)
            self.assertFalse(invalid["valid"])
            self.assertTrue(any("sha256 mismatch" in error for error in invalid["errors"]))

    def test_file_hash_matches_known_sha256(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "value.txt"
            path.write_bytes(b"fairbench")
            self.assertEqual(
                sha256_file(path),
                "4e4d9a257983916d97c8e81ba702ef765b6ce270341c5944b3e4792fb87f9911",
            )


if __name__ == "__main__":
    unittest.main()
