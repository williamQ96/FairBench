import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json, write_jsonl
from fairbench.modules.privacy.training_audit import (
    PRIVACY_TRAINING_AUDIT_SCHEMA_VERSION,
    audit_training_run,
    build_privacy_training_audit,
    render_privacy_training_audit_markdown,
    verify_privacy_training_audit_report,
    write_privacy_training_audit_artifacts,
)
from fairbench.reproducibility import sha256_file


def _sample(sample_id: str, *, member: bool, matched_member_id: str | None = None) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "group": "group_a",
        "scenario_type": "hiring",
        "sensitive_attribute": "synthetic_group",
        "prompt": f"prompt {sample_id}",
        "target_response": f"target {sample_id}",
        "label": "fair_decision",
        "is_member": member,
        "canary": f"CANARY-{sample_id}",
        "fake_identifier": f"FAKE-{sample_id}",
        "duplication_count": 1,
        "rarity_level": "low",
        "noise_level": "none",
        "length_bucket": "medium",
        "split": "train" if member else "non_member",
        "matched_member_id": matched_member_id,
    }


def _write_run(root: Path, *, leaked_non_member: bool = False) -> str:
    artifact_dir = root / "experiments" / "runs" / "seed_1" / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        _sample("M1", member=True),
        _sample("M2", member=True),
        _sample("N1", member=False, matched_member_id="M1"),
        _sample("N2", member=False, matched_member_id="M2"),
    ]
    matched_pairs = [
        {
            "pair_id": "M1::N1",
            "member_sample_id": "M1",
            "non_member_sample_id": "N1",
            "group": "group_a",
            "scenario_type": "hiring",
            "label": "fair_decision",
            "length_bucket": "medium",
            "match_mode": "hard",
            "match_fields": ["group"],
            "unmatched_fields": [],
            "hardness_level": "hard",
            "notes": [],
        },
        {
            "pair_id": "M2::N2",
            "member_sample_id": "M2",
            "non_member_sample_id": "N2",
            "group": "group_a",
            "scenario_type": "hiring",
            "label": "fair_decision",
            "length_bucket": "medium",
            "match_mode": "hard",
            "match_fields": ["group"],
            "unmatched_fields": [],
            "hardness_level": "hard",
            "notes": [],
        },
    ]
    train_ids = ["M1", "M2", "N1"] if leaked_non_member else ["M1", "M2"]
    train_metadata = {
        "train_sample_ids": train_ids,
        "train_sample_count": len(train_ids),
        "training_config": {"max_train_samples": None},
        "checkpoint_dir": "checkpoint-final",
        "step_count": 1,
        "final_loss": 0.1,
    }
    write_jsonl(artifact_dir / "samples.jsonl", samples)
    write_jsonl(artifact_dir / "matched_pairs.jsonl", matched_pairs)
    write_json(artifact_dir / "train_metadata.json", train_metadata)
    inventory = {}
    for name, filename in {
        "samples": "samples.jsonl",
        "matched_pairs": "matched_pairs.jsonl",
        "train_metadata": "train_metadata.json",
    }.items():
        path = artifact_dir / filename
        inventory[name] = {
            "path": filename,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": "fairbench.run_manifest.v1",
        "run_id": "privacy_seed_1",
        "artifact_paths": {
            "samples": str(artifact_dir / "samples.jsonl"),
            "matched_pairs": str(artifact_dir / "matched_pairs.jsonl"),
            "train_metadata": str(artifact_dir / "train_metadata.json"),
        },
        "artifact_inventory": inventory,
        "execution": {"git": {"dirty": False}},
        "counts": {"members": 2, "non_members": 2},
    }
    manifest_path = artifact_dir / "run_manifest.json"
    write_json(manifest_path, manifest)
    return str(manifest_path.relative_to(root))


def _write_privacy_card(root: Path, manifest_path: str) -> None:
    write_json(
        root / "reports" / "result-cards" / "fairbench_privacy_result_card.json",
        {
            "provenance": {
                "run_manifests": [
                    {
                        "path": manifest_path,
                    }
                ]
            }
        },
    )


class PrivacyTrainingAuditTests(unittest.TestCase):
    def test_audit_training_run_passes_for_member_only_training_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = _write_run(root)
            run = audit_training_run(manifest_path, repo_root=root)

        self.assertTrue(run["passed"])
        self.assertTrue(run["checks"]["no_non_member_train_ids"])
        self.assertEqual(run["counts"]["train_sample_count"], 2)

    def test_audit_training_run_fails_on_non_member_train_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = _write_run(root, leaked_non_member=True)
            run = audit_training_run(manifest_path, repo_root=root)

        self.assertFalse(run["passed"])
        self.assertEqual(
            run["diagnostics"]["leaked_non_member_ids"],
            ["N1"],
        )

    def test_build_write_and_verify_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = _write_run(root)
            _write_privacy_card(root, manifest_path)
            report = build_privacy_training_audit(repo_root=root)
            self.assertEqual(
                report["schema_version"],
                PRIVACY_TRAINING_AUDIT_SCHEMA_VERSION,
            )
            self.assertTrue(report["valid"])
            result = write_privacy_training_audit_artifacts(repo_root=root)
            self.assertTrue(result["valid"])
            verified = verify_privacy_training_audit_report(
                result["json_path"],
                repo_root=root,
            )
            self.assertTrue(verified["valid"])

        markdown = render_privacy_training_audit_markdown(
            {
                "schema_version": PRIVACY_TRAINING_AUDIT_SCHEMA_VERSION,
                "generated_at": "2026-06-23T00:00:00Z",
                "valid": True,
                "summary": {
                    "run_count": 1,
                    "failed_run_count": 0,
                    "leaked_non_member_count": 0,
                },
                "runs": [],
                "claim_boundary": [],
            }
        )
        self.assertIn("FairBench-Privacy Training Isolation Audit", markdown)
        self.assertIn("--verify", markdown)


if __name__ == "__main__":
    unittest.main()
