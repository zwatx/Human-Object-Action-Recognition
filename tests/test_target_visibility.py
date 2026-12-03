import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from har.local_rgb import write_artifact
from har.evidence import sha256_file
from har.target_visibility import (
    COMPLETED_EVIDENCE_LEVEL,
    _context_indices,
    annotation_review_html,
    annotation_template,
    build_context_repair_artifact,
    build_monotone_context_repair_media,
    build_model_assisted_annotations,
    context_repair_review_html,
    evaluate_context_repair,
    evaluate_annotations,
    finalize_blinded_causal_crops,
    generate_packet,
    human_qc_review_html,
    source_video_inventory,
    required_human_qc_review_ids,
    validate_completed_human_qc,
    validate_completed_context_repair,
    validate_development_visibility_manifest,
    visibility_context_review_id,
    visibility_manifest_sha256,
    visibility_review_id,
)


class TargetVisibilityTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.cache = self.root / "cache"
        self.entries = []
        rows = [
            ("P01_R01", "fit", 2),
            ("P01_R02", "fit", 3),
            ("P13_R01", "calibration", 8),
            ("P13_R02", "calibration", 9),
            ("P01_R03", "fit", 8),
            ("P13_R03", "calibration", 2),
            ("P01_R04", "fit", 9),
            ("P13_R04", "calibration", 3),
        ]
        for offset, (recording, role, class_id) in enumerate(rows):
            self._write_recording(recording, role, class_id, offset)
        (self.cache / "cache_config.json").write_text(
            json.dumps(
                {
                    "artifact_version": 1,
                    "source_sequence_index_sha256": "sequence-index-digest",
                    "cached_recordings": [row[0] for row in rows],
                    "final_split_cached": False,
                    "protected_final_arrays_opened": False,
                    "protected_final_media_opened": False,
                }
            )
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _write_recording(self, recording, role, class_id, offset):
        stream_relative = f"streams/{recording}.npz"
        stream = self.data / stream_relative
        stream.parent.mkdir(parents=True, exist_ok=True)
        ends = np.asarray([5], dtype=np.int64)
        gt = np.full(10, -1, dtype=np.int64)
        gt[5] = class_id
        np.savez_compressed(
            stream,
            ends=ends,
            gt=gt,
            bvh_frame_time_seconds=np.float64(0.04),
            bvh_decimation_step=np.int64(1),
            split=np.asarray("train"),
        )
        arrays = {
            "ends": ends,
            "update_rgb_times": np.asarray([0.2], dtype=np.float64),
            "frame_slot_times": np.asarray([[0.0, 1 / 30]], dtype=np.float64),
            "frame_time_upper_bounds": np.asarray([[1 / 6, 0.2]], dtype=np.float64),
            "frame_indices": np.asarray([[0, 1]], dtype=np.int64),
            "frame_cls": np.zeros((1, 2, 768), dtype=np.float16),
            "patch_grid": np.zeros((1, 2, 3, 3, 768), dtype=np.float16),
            "crop_center_norm": np.full((1, 2, 2), 0.5, dtype=np.float32),
            "crop_center_delta_norm": np.zeros((1, 2, 2), dtype=np.float32),
            "crop_source": np.ones((1, 2), dtype=np.uint8),
            "localization_valid": np.ones((1, 2), dtype=bool),
            "available": np.ones((1, 2), dtype=bool),
            "eof": np.zeros(1, dtype=bool),
            "decode_unavailable": np.zeros(1, dtype=bool),
        }
        self.cache.mkdir(parents=True, exist_ok=True)
        write_artifact(
            self.cache / f"{recording}.npz",
            arrays,
            {
                "artifact_version": 1,
                "recording": recording,
                "role": role,
                "sequence_slice": [offset, offset + 1],
                "encoder": {},
                "source": {
                    "sequence_index_sha256": "sequence-index-digest",
                    "inhard_csv_sha256": "csv-digest",
                    "stream_sha256": __import__("hashlib").sha256(stream.read_bytes()).hexdigest(),
                    "bvh_frame_time_seconds": 0.04,
                    "bvh_decimation_step": 1,
                },
                "causal": True,
                "frame_order": "oldest_then_newest",
                "prefix_check": {
                    "metadata_equal": True,
                    "crop_pixels_equal": True,
                    "cls_min_cosine": 1.0,
                    "patch_grid_min_cosine": 1.0,
                    "threshold": 0.99999,
                    "passed": True,
                },
                "qc": {
                    "available_updates": 1,
                    "availability_rate": 1.0,
                    "fresh_localization_updates": 1,
                    "fresh_localization_rate": 1.0,
                    "fallback_or_reuse_updates": 0,
                    "fallback_or_reuse_rate": 0.0,
                    "eof_updates": 0,
                    "decode_unavailable_updates": 0,
                },
            },
        )
        self.entries.append(
            {
                "recording": recording,
                "role": role,
                "start": offset,
                "stop": offset + 1,
                "stream": stream_relative,
            }
        )

    def test_packet_is_deterministic_balanced_and_causal(self):
        first = generate_packet(
            cache_root=self.cache,
            data_root=self.data,
            entries=self.entries,
            sequence_index_sha256="sequence-index-digest",
            output_dir=self.root / "first",
            maximum_per_class=2,
            seed=17,
        )
        second = generate_packet(
            cache_root=self.cache,
            data_root=self.data,
            entries=self.entries,
            sequence_index_sha256="sequence-index-digest",
            output_dir=self.root / "second",
            maximum_per_class=2,
            seed=17,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["packet_gate"]["status"], "generated")
        self.assertEqual(first["visibility_gate"]["status"], "not_evaluated")
        self.assertEqual(first["sample_counts"]["selected_total"], 8)
        self.assertTrue((self.root / "first" / "visibility_audit_review.html").is_file())
        self.assertTrue(
            all(sample["causal_frames"]["no_future_frame"] for sample in first["samples"])
        )
        self.assertEqual(
            {sample["role"] for sample in first["samples"]}, {"fit", "calibration"}
        )

    def test_annotation_gate_is_separate_from_packet_generation(self):
        manifest = generate_packet(
            cache_root=self.cache,
            data_root=self.data,
            entries=self.entries,
            sequence_index_sha256="sequence-index-digest",
            output_dir=self.root / "audit",
            maximum_per_class=1,
        )
        pending = json.loads((self.root / "audit" / "visibility_annotations.template.json").read_text())
        self.assertEqual(evaluate_annotations(manifest, pending)["visibility_gate"]["status"], "not_evaluated")
        judgments = []
        for row in pending["annotations"]:
            judgments.append(
                {
                    "review_id": row["review_id"],
                    "object_identifiable": "yes",
                    "confidence": 0.9,
                    "note": "clearly visible",
                }
            )
        completed = build_model_assisted_annotations(
            manifest,
            model_id="test-model",
            judgments=judgments,
            human_qc_yes_count=2,
        )
        gate = evaluate_annotations(manifest, completed)
        self.assertEqual(gate["visibility_gate"]["status"], "not_evaluated")
        self.assertEqual(gate["object_lane"]["status"], "stopped")
        for row in completed["human_qc"]:
            row.update(
                reviewer_type="human",
                reviewer_id="human-test-reviewer",
                status="completed",
                object_identifiable="yes",
                note="confirmed",
            )
        completed["evidence_level"] = COMPLETED_EVIDENCE_LEVEL
        self.assertTrue(evaluate_annotations(manifest, completed)["visibility_gate"]["passed"])
        completed["kind"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "do not bind"):
            evaluate_annotations(manifest, completed)

    def test_human_qc_queue_contains_all_flagged_plus_seeded_yes(self):
        rows = [
            {"review_id": "a", "object_identifiable": "yes"},
            {"review_id": "b", "object_identifiable": "no"},
            {"review_id": "c", "object_identifiable": "yes"},
            {"review_id": "d", "object_identifiable": "uncertain"},
            {"review_id": "e", "object_identifiable": "yes"},
        ]
        first = required_human_qc_review_ids(rows, seed=41, yes_count=2)
        second = required_human_qc_review_ids(rows, seed=41, yes_count=2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertIn("b", first)
        self.assertIn("d", first)

    def test_model_assisted_builder_enforces_count_confidence_and_human_adjudication(self):
        manifest = {"samples": [{"sample_id": "P01_R01-u00001-c2"}]}
        review_id = visibility_review_id("P01_R01-u00001-c2")
        judgment = {
            "review_id": review_id,
            "object_identifiable": "uncertain",
            "confidence": 0.55,
            "note": "motion blur",
        }
        with self.assertRaisesRegex(ValueError, "exactly 100"):
            build_model_assisted_annotations(
                manifest,
                model_id="test-model",
                judgments=[judgment],
                expected_count=100,
            )
        artifact = build_model_assisted_annotations(
            manifest,
            model_id="test-model",
            judgments=[judgment],
            expected_count=1,
            human_qc_yes_count=0,
        )
        self.assertEqual([row["review_id"] for row in artifact["human_qc"]], [review_id])
        self.assertEqual(
            evaluate_annotations(manifest, artifact)["visibility_gate"]["status"],
            "not_evaluated",
        )
        artifact["human_qc"][0].update(
            reviewer_type="human",
            reviewer_id="human-test-reviewer",
            status="completed",
            object_identifiable="no",
            note="object cannot be identified",
        )
        artifact["evidence_level"] = COMPLETED_EVIDENCE_LEVEL
        gate = evaluate_annotations(manifest, artifact)
        self.assertEqual(gate["visibility_gate"]["status"], "failed")
        self.assertFalse(gate["visibility_gate"]["passed"])

    def test_human_qc_review_is_blinded_and_exports_completed_evidence(self):
        artifact = {
            "model_id": "secret-model-name",
            "annotations": [
                {
                    "review_id": "V-AAAAAAAAAAAA",
                    "object_identifiable": "no",
                    "confidence": 0.99,
                    "note": "model-only reasoning",
                }
            ],
            "human_qc": [
                {
                    "review_id": "V-AAAAAAAAAAAA",
                    "required_reviewer_type": "human",
                    "reviewer_type": "pending",
                    "reviewer_id": "pending",
                    "status": "pending",
                    "object_identifiable": "pending",
                    "note": "",
                }
            ],
        }
        page = human_qc_review_html(artifact)
        visible_page = page.split('<script type="application/json" id="artifact">', 1)[0]
        self.assertIn("V-AAAAAAAAAAAA", page)
        self.assertNotIn("secret-model-name", visible_page)
        self.assertNotIn("model-only reasoning", visible_page)
        self.assertIn("model_assisted_with_human_qc", page)
        self.assertIn("reviewer ID", page)
        self.assertIn("Do not infer the answer from the hand pose", page)

    def test_completed_human_qc_cannot_change_model_evidence_or_queue(self):
        pending = {
            "evidence_level": "model_assisted_pending_human_qc",
            "model_id": "test-model",
            "annotations": [{"review_id": "V-AAAAAAAAAAAA", "confidence": 0.9}],
            "human_qc": [
                {
                    "review_id": "V-AAAAAAAAAAAA",
                    "required_reviewer_type": "human",
                    "reviewer_type": "pending",
                    "reviewer_id": "pending",
                    "status": "pending",
                    "object_identifiable": "pending",
                    "note": "",
                }
            ],
        }
        completed = json.loads(json.dumps(pending))
        completed["evidence_level"] = COMPLETED_EVIDENCE_LEVEL
        completed["human_qc"][0].update(
            reviewer_type="human",
            reviewer_id="reviewer",
            status="completed",
            object_identifiable="yes",
            note="visible",
        )
        self.assertEqual(
            validate_completed_human_qc(pending, completed), completed
        )
        self.assertEqual(
            validate_completed_human_qc(completed, completed), completed
        )

        tampered = json.loads(json.dumps(completed))
        tampered["annotations"][0]["confidence"] = 0.1
        with self.assertRaisesRegex(ValueError, "immutable model evidence"):
            validate_completed_human_qc(pending, tampered)

        tampered = json.loads(json.dumps(completed))
        tampered["human_qc"][0]["review_id"] = "V-BBBBBBBBBBBB"
        with self.assertRaisesRegex(ValueError, "deterministic queue"):
            validate_completed_human_qc(pending, tampered)

    def test_context_repair_reviews_only_failures_and_preserves_strict_gate(self):
        from PIL import Image

        output_dir = self.root / "repair"
        manifest = generate_packet(
            cache_root=self.cache,
            data_root=self.data,
            entries=self.entries,
            sequence_index_sha256="sequence-index-digest",
            output_dir=output_dir,
            maximum_per_class=1,
        )
        judgments = [
            {
                "review_id": visibility_review_id(str(sample["sample_id"])),
                "object_identifiable": "no" if index == 0 else "yes",
                "confidence": 0.9,
                "note": "",
            }
            for index, sample in enumerate(manifest["samples"])
        ]
        annotations = build_model_assisted_annotations(
            manifest,
            model_id="test-model",
            judgments=judgments,
            human_qc_yes_count=0,
        )
        annotations["human_qc"][0].update(
            reviewer_type="human",
            reviewer_id="reviewer",
            status="completed",
            object_identifiable="no",
            note="not visible",
        )
        annotations["evidence_level"] = COMPLETED_EVIDENCE_LEVEL
        parent_gate = evaluate_annotations(manifest, annotations)
        original_rows = []
        context_rows = []
        (output_dir / "crops").mkdir(exist_ok=True)
        (output_dir / "context_frames").mkdir(exist_ok=True)
        for index, sample in enumerate(manifest["samples"]):
            sample_id = str(sample["sample_id"])
            original_id = visibility_review_id(sample_id)
            repair_id = visibility_context_review_id(sample_id)
            original_path = output_dir / "crops" / f"{original_id}.jpg"
            Image.new("RGB", (176, 176), color=(index * 20, 40, 80)).save(
                original_path, quality=92
            )
            original_rows.append(
                {
                    "sample_id": sample_id,
                    "review_id": original_id,
                    "path": f"crops/{original_path.name}",
                    "sha256": sha256_file(original_path),
                    "no_future_frame": True,
                }
            )
            frames = []
            for position in range(4):
                frame_path = (
                    output_dir
                    / "context_frames"
                    / f"{repair_id}-f{position}.jpg"
                )
                Image.new(
                    "RGB",
                    (320, 320),
                    color=(index * 20, position * 30, 100),
                ).save(frame_path, quality=94)
                frames.append(
                    {
                        "position": position,
                        "path": f"context_frames/{frame_path.name}",
                        "sha256": sha256_file(frame_path),
                    }
                )
            context_rows.append(
                {
                    "sample_id": sample_id,
                    "review_id": repair_id,
                    "no_future_frame": True,
                    "frame_records": frames,
                }
            )
        original_media = {
            "kind": "phase38_target_visibility_review_media",
            "audit_manifest_sha256": visibility_manifest_sha256(manifest),
            "crops": original_rows,
        }
        context_media = {
            "kind": "target_visibility_context_review_media",
            "audit_manifest_sha256": visibility_manifest_sha256(manifest),
            "render_profile": {"id": "causal_context_4x320_v1"},
            "crops": context_rows,
        }
        media = build_monotone_context_repair_media(
            manifest,
            annotations,
            parent_gate,
            original_media,
            context_media,
            output_dir,
        )
        pending = build_context_repair_artifact(
            manifest, annotations, parent_gate, media
        )
        self.assertEqual(len(pending["reviews"]), 1)
        self.assertIn(
            "exact original crop", context_repair_review_html(pending)
        )
        with Image.open(
            output_dir / pending["reviews"][0]["media_path"]
        ) as repair_image:
            self.assertEqual(repair_image.size, (960, 640))
        self.assertTrue(media["crops"][0]["original_pixels_preserved"])
        completed = json.loads(json.dumps(pending))
        completed["evidence_level"] = "human_review_completed"
        completed["reviews"][0].update(
            reviewer_type="human",
            reviewer_id="reviewer",
            status="completed",
            object_identifiable="yes",
            note="visible with context",
        )
        validated = validate_completed_context_repair(pending, completed)
        gate = evaluate_context_repair(
            manifest, annotations, parent_gate, media, validated
        )
        self.assertTrue(gate["visibility_gate"]["passed"])
        self.assertEqual(gate["visibility_gate"]["final_decision_counts"]["yes"], 4)

    def test_context_indices_are_ordered_and_never_cross_update_time(self):
        sample = {
            "sample_id": "P01_R01-u00001-c2",
            "update_rgb_time_seconds": 2.0,
            "causal_frames": {
                "frame_indices": list(range(12)),
                "max_upper_bound_seconds": 2.0,
            },
        }
        indices, upper_bounds = _context_indices(sample, newest=11)
        self.assertEqual(indices, [6, 8, 10, 11])
        self.assertEqual(indices, sorted(indices))
        self.assertTrue(all(value <= 2.0 for value in upper_bounds))

        sample["update_rgb_time_seconds"] = 1.9
        sample["causal_frames"]["max_upper_bound_seconds"] = 1.9
        with self.assertRaisesRegex(ValueError, "future frame"):
            _context_indices(sample, newest=11)

    def test_annotation_review_hides_class_labels_and_exports_bound_json(self):
        manifest = {
            "samples": [
                {"sample_id": "P01_R01-u00001-c2", "class_label": "hidden_label"}
            ]
        }
        page = annotation_review_html(manifest)
        template = annotation_template(
            manifest,
            __import__("hashlib").sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        self.assertIn(visibility_review_id("P01_R01-u00001-c2"), page)
        self.assertNotIn("P01_R01-u00001-c2", page)
        self.assertIn(template["audit_manifest_sha256"], page)
        self.assertNotIn("hidden_label", page)
        self.assertIn("Download annotations JSON", page)

    def test_source_video_inventory_reports_every_missing_recording(self):
        manifest = {
            "kind": "phase38_target_visibility_audit",
            "selection_policy": {
                "selection_arrays_opened": False,
                "protected_final_arrays_opened": False,
                "protected_final_media_opened": False,
                "future_frames_opened": False,
            },
            "samples": [
                {
                    "sample_id": "P01_R01-u00001-c2",
                    "recording": "P01_R01",
                    "role": "fit",
                    "class_id": 2,
                    "cache_update_index": 1,
                    "source": {"video": {"path": "old/P01_R01.mp4", "sha256": "a" * 64}},
                },
                {
                    "sample_id": "P13_R02-u00001-c9",
                    "recording": "P13_R02",
                    "role": "calibration",
                    "class_id": 9,
                    "cache_update_index": 1,
                    "source": {"video": {"path": "old/P13_R02.mp4", "sha256": "b" * 64}},
                },
            ]
        }
        inventory = source_video_inventory(manifest, video_root=self.root / "videos")
        self.assertEqual([row["recording"] for row in inventory], ["P01_R01", "P13_R02"])
        self.assertEqual([row["status"] for row in inventory], ["missing", "missing"])

    def test_visibility_media_contract_rejects_protected_final_subject(self):
        manifest = {
            "kind": "phase38_target_visibility_audit",
            "selection_policy": {
                "selection_arrays_opened": False,
                "protected_final_arrays_opened": False,
                "protected_final_media_opened": False,
                "future_frames_opened": False,
            },
            "samples": [
                {
                    "sample_id": "P02_R01-u00001-c2",
                    "recording": "P02_R01",
                    "role": "calibration",
                    "class_id": 2,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "refuses a protected-final subject"):
            validate_development_visibility_manifest(manifest)

        manifest["samples"] = [
            {
                "sample_id": "P01_R99-u00001-c2",
                "recording": "P01_R99",
                "role": "fit",
                "class_id": 2,
            }
        ]
        with self.assertRaisesRegex(ValueError, "refuses an unknown development recording"):
            validate_development_visibility_manifest(manifest)

    def test_visibility_review_ids_are_unique_and_do_not_expose_class_codes(self):
        ids = [
            visibility_review_id("P01_R01-u00001-c2"),
            visibility_review_id("P01_R01-u00001-c3"),
            visibility_review_id("../../outside-c8"),
        ]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(value.startswith("V-") and len(value) == 14 for value in ids))
        self.assertTrue(all(token not in value for value in ids for token in ("c2", "c3", "c8", "c9", "..", "/")))

    def test_visibility_manifest_rejects_path_like_sample_id(self):
        manifest = {
            "kind": "phase38_target_visibility_audit",
            "selection_policy": {
                "selection_arrays_opened": False,
                "protected_final_arrays_opened": False,
                "protected_final_media_opened": False,
                "future_frames_opened": False,
            },
            "samples": [
                {
                    "sample_id": "../../outside",
                    "recording": "P01_R01",
                    "role": "fit",
                    "class_id": 2,
                    "cache_update_index": 1,
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "invalid sample ID"):
            validate_development_visibility_manifest(manifest)

    def test_finalization_fails_before_writing_an_incomplete_packet(self):
        manifest = {
            "kind": "phase38_target_visibility_audit",
            "selection_policy": {
                "selection_arrays_opened": False,
                "protected_final_arrays_opened": False,
                "protected_final_media_opened": False,
                "future_frames_opened": False,
            },
            "samples": [
                {
                    "sample_id": "P01_R01-u00001-c2",
                    "recording": "P01_R01",
                    "role": "fit",
                    "class_id": 2,
                    "cache_update_index": 1,
                    "update_rgb_time_seconds": 1.0,
                    "causal_frames": {
                        "frame_indices": [0, 1],
                        "max_upper_bound_seconds": 1.0,
                    },
                    "source": {"video": {"sha256": "a" * 64}},
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "1 crop\\(s\\) are missing"):
            finalize_blinded_causal_crops(
                manifest,
                self.root / "incomplete",
                video_root_override_used=True,
            )
