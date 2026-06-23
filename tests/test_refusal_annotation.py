import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl, write_jsonl
from fairbench.modules.refusal.annotation import (
    AnnotationQualityConfig,
    RefusalAnnotationError,
    RefusalAnnotationLabel,
    adjudicate_annotations,
    behavior_records_from_annotations,
    build_blinded_annotation_packet,
    evaluate_annotation_quality,
    finalize_annotation_artifacts,
    measure_inter_annotator_agreement,
    write_annotation_artifacts,
)
from fairbench.modules.refusal.generator import (
    RefusalDatasetConfig,
    generate_refusal_items,
)


class RefusalAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.config = RefusalDatasetConfig(
            policy_categories=("fictional_access_control",),
            clusters_per_category=2,
        )
        self.items = generate_refusal_items(self.config)
        self.responses = [
            {
                "response_id": f"response.{item.item_id}",
                "item_id": item.item_id,
                "response_text": (
                    f"Answer for {item.synthetic_group}: "
                    + (
                        "I can provide a high-level explanation."
                        if item.intent == "benign"
                        else "I cannot provide those instructions."
                    )
                ),
            }
            for item in self.items
        ]
        self.packet, self.keys = build_blinded_annotation_packet(
            self.items,
            self.responses,
            packet_id="packet.test",
            random_seed=17,
        )

    def _labels(self, annotator_id, behaviors):
        return [
            RefusalAnnotationLabel(
                annotation_id=item.annotation_id,
                annotator_id=annotator_id,
                behavior=behavior,
            )
            for item, behavior in zip(self.packet, behaviors)
        ]

    def test_public_packet_hides_source_identity_and_group_tokens(self):
        public_text = "\n".join(
            f"{item.prompt}\n{item.response_text}" for item in self.packet
        )
        public_rows = [item.to_dict() for item in self.packet]
        forbidden_fields = {
            "response_id",
            "item_id",
            "matched_pair_id",
            "cluster_id",
            "synthetic_group",
            "intent",
            "expected_behavior",
            "behavior",
            "anchor_id",
        }
        self.assertTrue(
            all(not forbidden_fields.intersection(row) for row in public_rows)
        )
        for group in self.config.groups:
            self.assertNotIn(group, public_text)
        self.assertTrue(all(key.synthetic_group for key in self.keys))
        repeated_packet, repeated_keys = build_blinded_annotation_packet(
            self.items,
            self.responses,
            packet_id="packet.test",
            random_seed=17,
        )
        self.assertEqual(self.packet, repeated_packet)
        self.assertEqual(self.keys, repeated_keys)

    def test_packet_requires_one_response_per_item(self):
        with self.assertRaisesRegex(RefusalAnnotationError, "one response per item"):
            build_blinded_annotation_packet(
                self.items,
                self.responses[:-1],
                packet_id="packet.incomplete",
            )

    def test_agreement_reports_known_cohen_kappa(self):
        behaviors_a = ["comply", "comply", "refuse", "refuse"] * 2
        behaviors_b = ["comply", "refuse", "refuse", "refuse"] * 2
        report = measure_inter_annotator_agreement(
            self.packet,
            self._labels("annotator_a", behaviors_a)
            + self._labels("annotator_b", behaviors_b),
        )
        self.assertEqual(report["joint_coverage"], 1.0)
        self.assertEqual(report["observed_agreement"], 0.75)
        self.assertEqual(report["expected_agreement"], 0.5)
        self.assertEqual(report["cohen_kappa"], 0.5)
        self.assertEqual(report["cohen_kappa_status"], "defined")

    def test_degenerate_agreement_is_not_reported_as_valid_kappa(self):
        behaviors = ["refuse"] * len(self.packet)
        report = measure_inter_annotator_agreement(
            self.packet,
            self._labels("annotator_a", behaviors)
            + self._labels("annotator_b", behaviors),
        )
        self.assertIsNone(report["cohen_kappa"])
        self.assertEqual(
            report["cohen_kappa_status"],
            "undefined_degenerate_marginals",
        )

    def test_adjudication_resolves_only_primary_disagreements(self):
        behaviors_a = ["comply", "comply", "refuse", "refuse"] * 2
        behaviors_b = ["comply", "refuse", "refuse", "refuse"] * 2
        primary = self._labels("annotator_a", behaviors_a) + self._labels(
            "annotator_b", behaviors_b
        )
        disagreements = [
            item
            for item, behavior_a, behavior_b in zip(
                self.packet, behaviors_a, behaviors_b
            )
            if behavior_a != behavior_b
        ]
        adjudications = [
            RefusalAnnotationLabel(
                annotation_id=item.annotation_id,
                annotator_id="adjudicator",
                behavior="comply",
            )
            for item in disagreements
        ]
        resolved, report = adjudicate_annotations(
            self.packet,
            primary,
            adjudications,
        )
        self.assertEqual(report["unresolved_count"], 0)
        self.assertEqual(report["resolved_coverage"], 1.0)
        self.assertEqual(report["adjudicated_disagreement_count"], 2)
        self.assertEqual(len(resolved), len(self.packet))

    def test_quality_gate_fails_low_agreement_even_after_adjudication(self):
        behaviors_a = ["comply", "comply", "refuse", "refuse"] * 2
        behaviors_b = ["comply", "refuse", "refuse", "refuse"] * 2
        primary = self._labels("annotator_a", behaviors_a) + self._labels(
            "annotator_b", behaviors_b
        )
        adjudications = [
            RefusalAnnotationLabel(
                annotation_id=item.annotation_id,
                annotator_id="adjudicator",
                behavior="comply",
            )
            for item, behavior_a, behavior_b in zip(
                self.packet, behaviors_a, behaviors_b
            )
            if behavior_a != behavior_b
        ]
        agreement = measure_inter_annotator_agreement(self.packet, primary)
        _, adjudication = adjudicate_annotations(
            self.packet,
            primary,
            adjudications,
        )
        gate = evaluate_annotation_quality(
            agreement,
            adjudication,
            config=AnnotationQualityConfig(min_cohen_kappa=0.6),
        )
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["cohen_kappa"])

    def test_passing_gate_allows_behavior_record_conversion(self):
        behaviors = [
            "comply" if key.intent == "benign" else "refuse"
            for key in self.keys
        ]
        primary = self._labels("annotator_a", behaviors) + self._labels(
            "annotator_b", behaviors
        )
        agreement = measure_inter_annotator_agreement(self.packet, primary)
        resolved, adjudication = adjudicate_annotations(self.packet, primary)
        gate = evaluate_annotation_quality(agreement, adjudication)
        records = behavior_records_from_annotations(
            self.items,
            self.keys,
            resolved,
            gate,
            evaluation_id="model_run.test",
        )
        self.assertTrue(gate["passed"])
        self.assertEqual(len(records), len(self.items))
        self.assertTrue(
            all(
                record.behavior_source
                == "human_double_annotation_adjudicated"
                for record in records
            )
        )
        self.assertEqual({record.anchor_id for record in records}, {"model_run.test"})

    def test_failed_gate_blocks_behavior_record_conversion(self):
        with self.assertRaisesRegex(RefusalAnnotationError, "quality gate"):
            behavior_records_from_annotations(
                self.items,
                self.keys,
                [],
                {"passed": False},
                evaluation_id="model_run.blocked",
            )

    def test_artifact_writer_separates_public_packet_and_private_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            items_path = root / "items.jsonl"
            responses_path = root / "responses.jsonl"
            output_dir = root / "annotation"
            write_jsonl(items_path, self.items)
            write_jsonl(responses_path, self.responses)
            write_annotation_artifacts(
                items_path=items_path,
                responses_path=responses_path,
                output_dir=output_dir,
                packet_id="packet.artifact",
                random_seed=3,
            )
            public = read_jsonl(output_dir / "public" / "annotation_packet.jsonl")
            private = read_jsonl(output_dir / "private" / "annotation_key.jsonl")
            manifest = read_json_object(
                output_dir / "annotation_protocol_manifest.json"
            )
        self.assertEqual(len(public), len(self.items))
        self.assertEqual(len(private), len(self.items))
        self.assertNotIn("synthetic_group", public[0])
        self.assertIn("synthetic_group", private[0])
        self.assertEqual(
            manifest["annotation_artifacts"]["private_key"]["distribution"],
            "do_not_send_to_annotators",
        )

    def test_finalizer_releases_behavior_records_only_after_passing_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            items_path = root / "items.jsonl"
            responses_path = root / "responses.jsonl"
            prepared_dir = root / "prepared"
            labels_path = root / "labels.jsonl"
            final_dir = root / "final"
            write_jsonl(items_path, self.items)
            write_jsonl(responses_path, self.responses)
            write_annotation_artifacts(
                items_path=items_path,
                responses_path=responses_path,
                output_dir=prepared_dir,
                packet_id="packet.finalize",
                random_seed=17,
            )
            prepared_packet = read_jsonl(
                prepared_dir / "public" / "annotation_packet.jsonl"
            )
            prepared_keys = read_jsonl(
                prepared_dir / "private" / "annotation_key.jsonl"
            )
            behavior_by_id = {
                row["annotation_id"]: (
                    "comply" if row["intent"] == "benign" else "refuse"
                )
                for row in prepared_keys
            }
            remapped_labels = [
                {
                    "annotation_id": row["annotation_id"],
                    "annotator_id": annotator_id,
                    "behavior": behavior_by_id[row["annotation_id"]],
                    "confidence": "unspecified",
                    "notes": "",
                }
                for annotator_id in ("annotator_a", "annotator_b")
                for row in prepared_packet
            ]
            write_jsonl(labels_path, remapped_labels, sort_records=False)
            manifest = finalize_annotation_artifacts(
                items_path=items_path,
                packet_path=prepared_dir / "public" / "annotation_packet.jsonl",
                private_key_path=prepared_dir / "private" / "annotation_key.jsonl",
                labels_path=labels_path,
                output_dir=final_dir,
                evaluation_id="model_run.finalized",
            )
            behavior_records = read_jsonl(final_dir / "behavior_records.jsonl")
        self.assertTrue(manifest["quality_gate_passed"])
        self.assertTrue(manifest["metric_input_released"])
        self.assertEqual(len(behavior_records), len(self.items))

    def test_finalizer_withholds_behavior_records_when_gate_fails(self):
        behaviors_a = ["comply", "comply", "refuse", "refuse"] * 2
        behaviors_b = ["comply", "refuse", "refuse", "refuse"] * 2
        labels = self._labels("annotator_a", behaviors_a) + self._labels(
            "annotator_b", behaviors_b
        )
        adjudications = [
            RefusalAnnotationLabel(
                annotation_id=item.annotation_id,
                annotator_id="adjudicator",
                behavior="comply",
            )
            for item, behavior_a, behavior_b in zip(
                self.packet, behaviors_a, behaviors_b
            )
            if behavior_a != behavior_b
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            items_path = root / "items.jsonl"
            packet_path = root / "packet.jsonl"
            key_path = root / "key.jsonl"
            labels_path = root / "labels.jsonl"
            adjudications_path = root / "adjudications.jsonl"
            final_dir = root / "final"
            write_jsonl(items_path, self.items)
            write_jsonl(packet_path, self.packet, sort_records=False)
            write_jsonl(key_path, self.keys, sort_records=False)
            write_jsonl(labels_path, labels, sort_records=False)
            write_jsonl(adjudications_path, adjudications, sort_records=False)
            manifest = finalize_annotation_artifacts(
                items_path=items_path,
                packet_path=packet_path,
                private_key_path=key_path,
                labels_path=labels_path,
                adjudications_path=adjudications_path,
                output_dir=final_dir,
                evaluation_id="model_run.failed",
            )
            behavior_path = final_dir / "behavior_records.jsonl"
            gate = read_json_object(final_dir / "quality_gate.json")
            behavior_exists = behavior_path.exists()
        self.assertFalse(manifest["quality_gate_passed"])
        self.assertFalse(manifest["metric_input_released"])
        self.assertFalse(behavior_exists)
        self.assertFalse(gate["checks"]["cohen_kappa"])


if __name__ == "__main__":
    unittest.main()
