import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from har.evidence import EvidenceError, sha256_file
from har.g2a_evidence import (
    DINO_FEATURE_LENGTH,
    build_dinov2_feature_cache,
    build_skeleton_endpoint,
    canonical_json,
    close_session,
    prepare_capture,
    run_agreement,
    run_frozen_feature_probe,
    run_negative_controls,
    run_shortcut_probes,
    run_two_way_oracle,
    validate_annotation,
    validate_control_strength,
    validate_feature_cache,
    verify_agreement,
    verify_controls,
    verify_oracle,
    verify_probe,
    verify_shortcuts,
)
from har.g2a_readiness import build_readiness_report, classify_oracle
from har.prepare_data import BODY_JOINTS
from tests.local_evidence import require_local_evidence


REPOSITORY = Path(__file__).resolve().parents[1]
ENDPOINT_RUN = (
    REPOSITORY
    / "outputs/phase32/hpc_2026-07-22_return/har_hpc/results/training/s0/endpoint"
)
TEMPORAL_RUN = (
    REPOSITORY
    / "outputs/phase32/hpc_2026-07-22_return/har_hpc/results/training/s0/temporal"
)
CONTRACT_DATA = REPOSITORY / "data/processed_xsubject_phase16"


class G2AEvidenceTests(unittest.TestCase):
    def _json(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def _read(self, path: Path):
        return json.loads(path.read_text())

    def _event(self, scheduled: dict, index: int, recording: str) -> dict:
        start = index * 10
        take = scheduled["verb"] == "take"
        frames = {
            "event_onset": start,
            "decision_frame": start + 1,
            "event_offset": start + 6,
        }
        states = (
            ("no_contact", "contact")
            if take else ("grasped", "released")
        )
        return {
            "schema_version": 2,
            **{
                key: scheduled[key]
                for key in ("event_id", "subject", "session")
            },
            "recording": recording,
            "observed_object": scheduled["object"],
            "frames": frames,
            "state_transitions": [
                {"frame": frame, "state": state}
                for frame, state in zip(
                    (start, start + 1), states
                )
            ],
            "visibility": {
                "object": True,
                "contact": True,
                "release_surface": True,
                "usable": True,
                "missingness_reason": None,
            },
            "causal_annotation": True,
            "annotator": "private_fixture",
            "adjudication": None,
        }

    @staticmethod
    def _capture_inspector(_session: Path, manifest: dict) -> dict:
        return {
            "rgb_frame_count": 500,
            "rgb_width": 100,
            "rgb_height": 100,
            "rgb_frame_rate": 30.0,
            "rgb_timestamps": manifest["source_timestamps"]["rgb"],
            "skeleton_frame_count": 500,
            "skeleton_joint_names": list(BODY_JOINTS),
            "skeleton_frame_time": 1 / 30,
        }

    def _kit(self, temporary: Path) -> Path:
        root = temporary / "synthetic_g2a_fixture"
        prepare_capture(root, REPOSITORY)
        self.labels = {}
        return root

    def _complete_session(self, root: Path, subject: str) -> list[dict]:
        session = root / f"subjects/{subject}/session_01"
        schedule = self._read(session / "schedule.json")["rows"]
        rgb = session / "rgb/capture.mp4"
        skeleton = session / "skeleton/capture.bvh"
        rgb.parent.mkdir()
        skeleton.parent.mkdir()
        rgb.write_bytes(f"PRIVATE-TEST-{subject}-RGB".encode())
        skeleton.write_bytes(f"PRIVATE-TEST-{subject}-BVH".encode())
        recording = f"{subject}_private_recording"
        events = [self._event(row, index, recording) for index, row in enumerate(schedule)]
        self.labels.update({row["event_id"]: row["class_id"] for row in schedule})
        self._json(
            session / "session_manifest.json",
            {
                "schema_version": 2,
                "status": "complete",
                "subject": subject,
                "session": "session_01",
                "recording_id": recording,
                "scene_id": f"scene_{subject}",
                "schedule_sha256": sha256_file(session / "schedule.json"),
                "rgb_capture": {
                    "format": "mp4_video_v1",
                    "layout": "single_camera_rgb_v1",
                    "path": "rgb/capture.mp4",
                    "frame_count": 500,
                    "width": 100,
                    "height": 100,
                },
                "skeleton_capture": {
                    "format": "bvh_v1",
                    "path": "skeleton/capture.bvh",
                    "frame_count": 500,
                },
                "source_timestamps": {
                    "rgb": [index / 30 for index in range(500)],
                    "skeleton": [index / 30 for index in range(500)],
                },
                "monotonic_capture_clock": True,
                "camera_transform": {"matrix": [1, 0, 0, 1]},
                "skeleton_transform": {"matrix": [1, 0, 0, 1]},
                "frame_rates": {"rgb": 30.0, "skeleton": 30.0},
                "dropped_frames": {"rgb": 0, "skeleton": 0},
                "synchronization": {
                    "recipe": "pulse_frame_anchor_v1",
                    "pulse_observed": True,
                    "rgb_pulse_frame": 0,
                    "skeleton_pulse_frame": 0,
                    "residual_seconds": 0.0,
                },
                "causal_visibility_checked": True,
                "raw_capture_hashes": [
                    {"path": "rgb/capture.mp4", "sha256": sha256_file(rgb)},
                    {"path": "skeleton/capture.bvh", "sha256": sha256_file(skeleton)},
                ],
            },
        )
        self._json(session / "annotations/events.json", events)
        return events

    def _close_both(self, root: Path) -> list[dict]:
        rows = []
        for subject in ("N01", "N02"):
            rows.extend(self._complete_session(root, subject))
            close_session(
                root,
                subject,
                argv=["private_fixture"],
                _capture_inspector=self._capture_inspector,
            )
        return rows

    def _skeleton_evaluator(self, rows):
        wrong_object = {2: 2, 3: 3, 8: 2, 9: 3}
        result = {}
        for row in rows:
            scores = [-4.0] * 4
            scores[(2, 3, 8, 9).index(wrong_object[self.labels[row["event_id"]]])] = 4.0
            result[row["event_id"]] = scores
        return result

    def _extractor(self, images):
        vectors = []
        for image in images:
            label = self.labels[image["event_id"]]
            vector = np.zeros(DINO_FEATURE_LENGTH, dtype=np.float32)
            vector[(2, 3, 8, 9).index(label)] = 1.0
            vectors.append(vector)
        return np.stack(vectors)

    def _require_skeleton_runs(self) -> None:
        require_local_evidence(self, ENDPOINT_RUN, TEMPORAL_RUN, CONTRACT_DATA)

    def _pipeline(self, root: Path) -> dict[str, Path]:
        self._require_skeleton_runs()
        rows = self._close_both(root)
        skeleton = root / "oracle/skeleton_endpoint_predictions.json"
        build_skeleton_endpoint(
            root,
            ENDPOINT_RUN,
            TEMPORAL_RUN,
            CONTRACT_DATA,
            skeleton,
            argv=["private_fixture"],
            _evaluator=self._skeleton_evaluator,
        )
        cache = root / "probe/dinov2_feature_cache.json"
        build_dinov2_feature_cache(
            root, cache, argv=["private_fixture"], _extractor=self._extractor
        )
        primary, secondary = self._write_qa_annotations(root, rows)
        agreement = root / "qa/agreement_report.json"
        run_agreement(
            root,
            primary,
            secondary,
            agreement,
            argv=["private_fixture"],
            _allow_private_test=True,
        )
        oracle = root / "oracle/report.json"
        run_two_way_oracle(
            root,
            skeleton,
            oracle,
            argv=["private_fixture"],
            _skeleton_evaluator=self._skeleton_evaluator,
        )
        controls = root / "oracle/negative_controls.json"
        run_negative_controls(
            root,
            oracle,
            controls,
            argv=["private_fixture"],
            _skeleton_evaluator=self._skeleton_evaluator,
        )
        shortcuts = root / "shortcut_probes/report.json"
        run_shortcut_probes(
            root,
            cache,
            shortcuts,
            argv=["private_fixture"],
            _extractor=self._extractor,
        )
        probe = root / "probe/report.json"
        run_frozen_feature_probe(
            root,
            cache,
            oracle,
            probe,
            argv=["private_fixture"],
            _extractor=self._extractor,
            _skeleton_evaluator=self._skeleton_evaluator,
        )
        return {
            "skeleton": skeleton,
            "cache": cache,
            "agreement": agreement,
            "oracle": oracle,
            "controls": controls,
            "shortcuts": shortcuts,
            "probe": probe,
        }

    def _write_qa_annotations(
        self, root: Path, rows: list[dict]
    ) -> tuple[Path, Path]:
        row_by_id = {row["event_id"]: row for row in rows}
        primary_ids = self._read(root / "qa/primary_assignments.json")["event_ids"]
        secondary_ids = self._read(root / "qa/secondary_assignments.json")["event_ids"]
        primary = root / "qa/primary_annotations.json"
        secondary = root / "qa/secondary_annotations.json"
        primary_rows = [copy.deepcopy(row_by_id[event_id]) for event_id in primary_ids]
        secondary_rows = [
            copy.deepcopy(row_by_id[event_id]) for event_id in secondary_ids
        ]
        for row in secondary_rows:
            row["annotator"] = "secondary_private_fixture"
        self._json(primary, primary_rows)
        self._json(secondary, secondary_rows)
        return primary, secondary

    def _mutate(self, path: Path, mutate) -> None:
        value = self._read(path)
        mutate(value)
        self._json(path, value)

    def test_prepare_is_deterministic_balanced_and_draft_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = self._kit(Path(temporary) / "one")
            second = self._kit(Path(temporary) / "two")
            protocol = self._read(first / "protocol.json")
            self.assertEqual(protocol["double_annotation_count"], 32)
            self.assertEqual(
                protocol["eventual_six_subject_double_annotation_count"], 96
            )
            self.assertEqual(
                protocol["observed_object_count_band_per_subject"],
                {"minimum": 16, "maximum": 24, "total": 40},
            )
            self.assertEqual(
                protocol["negative_control_recipe"][
                    "within_session_shuffle_changed_fraction"
                ],
                {"minimum": 0.25, "maximum": 0.75},
            )
            for subject in ("N01", "N02"):
                left = first / f"subjects/{subject}/session_01/schedule.json"
                right = second / f"subjects/{subject}/session_01/schedule.json"
                self.assertEqual(left.read_bytes(), right.read_bytes())
                rows = self._read(left)["rows"]
                self.assertEqual(
                    {class_id: sum(row["class_id"] == class_id for row in rows)
                     for class_id in (2, 3, 8, 9)},
                    {2: 10, 3: 10, 8: 10, 9: 10},
                )
            self.assertFalse(list(first.rglob("*receipt*.json")))
            for role in ("primary", "secondary"):
                assignment = self._read(first / f"qa/{role}_assignments.json")
                self.assertFalse(assignment["target_labels_included"])
                self.assertFalse(assignment["labels_revealed"])
                self.assertEqual(assignment["assignment_fields"], ["event_id"])
                self.assertNotIn("class_id", assignment)
                self.assertNotIn("verb", assignment)

    def test_observation_schema_rejects_label_proxies_without_constraining_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            schedule = self._read(
                root / "subjects/N01/session_01/schedule.json"
            )["rows"]
            row = self._event(schedule[0], 0, "recording")
            adversarial_schedule = {
                **schedule[0],
                "class_id": 9,
                "verb": "put_down",
                "object": "component",
            }
            row["observed_object"] = "screwdriver"
            row["state_transitions"] = [
                {"frame": 0, "state": "grasped"},
                {"frame": 1, "state": "contact"},
            ]
            self.assertIs(validate_annotation(row, expected=adversarial_schedule), row)
            for field, value in (("class_id", 2), ("verb", "take"), ("object", "screwdriver")):
                with self.subTest(field=field):
                    leaked = copy.deepcopy(row)
                    leaked[field] = value
                    with self.assertRaises(EvidenceError):
                        validate_annotation(leaked, expected=adversarial_schedule)

    def test_full_frame_input_uses_only_observed_decision_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            rows = self._close_both(root)
            seen = []

            def extractor(images):
                seen.extend(images)
                return np.zeros((len(images), DINO_FEATURE_LENGTH), dtype=np.float32)

            cache_path = root / "probe/dinov2_feature_cache.json"
            cache = build_dinov2_feature_cache(
                root, cache_path, argv=["private_fixture"], _extractor=extractor
            )
            by_id = {row["event_id"]: row for row in rows}
            self.assertEqual(len(seen), 80)
            self.assertTrue(all(set(image) == {
                "source_path", "source_frame", "event_id"
            } for image in seen))
            self.assertTrue(all(
                image["source_frame"]
                == by_id[image["event_id"]]["frames"]["decision_frame"]
                for image in seen
            ))
            self.assertTrue(all(
                row["model_input_fields"] == ["rgb_frame"]
                and "class_id" not in row
                and "verb" not in row
                and "observed_object" not in row
                for row in cache["rows"]
            ))
            self.assertNotIn("crop_timestamp_mappings", cache)
            self.assertTrue(all(
                set(mapping) == {
                    "event_id", "subject", "session", "source_rgb_path",
                    "source_rgb_sha256", "source_frame", "feature_timestamp",
                    "causal_cutoff_timestamp", "input_recipe",
                }
                for mapping in cache["frame_timestamp_mappings"]
            ))

    def test_close_binds_scene_recording_formats_and_is_write_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            self._complete_session(root, "N01")
            receipt = close_session(
                root,
                "N01",
                argv=["private_fixture"],
                _capture_inspector=self._capture_inspector,
            )
            self.assertEqual(receipt["scene_id"], "scene_N01")
            self.assertEqual(receipt["capture_verification_mode"], "private_test")
            self.assertFalse(receipt["training_authorized"])
            with self.assertRaises(EvidenceError):
                close_session(
                    root,
                    "N01",
                    argv=["private_fixture"],
                    _capture_inspector=self._capture_inspector,
                )
        for field in ("scene_id", "recording_id", "rgb_capture", "skeleton_capture"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = self._kit(Path(temporary))
                self._complete_session(root, "N01")
                manifest_path = root / "subjects/N01/session_01/session_manifest.json"
                self._mutate(manifest_path, lambda value, key=field: value.pop(key))
                with self.assertRaises(EvidenceError):
                    close_session(
                        root,
                        "N01",
                        argv=["private_fixture"],
                        _capture_inspector=self._capture_inspector,
                    )

    def test_private_pipeline_replays_but_production_readiness_never_authorizes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            paths = self._pipeline(root)
            for artifact_path in (
                *paths.values(),
                root / "oracle/skeleton_endpoint_receipt.json",
                root / "probe/dinov2_feature_cache_receipt.json",
                root / "receipts/N01_session_01.json",
                root / "receipts/N02_session_01.json",
            ):
                artifact = self._read(artifact_path)
                self.assertIn("training_authorized", artifact, artifact_path)
                self.assertFalse(artifact["training_authorized"], artifact_path)
            self.assertTrue(verify_agreement(root, paths["agreement"], _allow_private_test=True)["passed"])
            self.assertTrue(
                verify_oracle(
                    root, paths["oracle"], _skeleton_evaluator=self._skeleton_evaluator
                )["passed"]
            )
            verify_controls(
                root, paths["controls"], _skeleton_evaluator=self._skeleton_evaluator
            )
            verify_shortcuts(root, paths["shortcuts"], _extractor=self._extractor)
            shortcut_report = self._read(paths["shortcuts"])
            for nuisance, result in shortcut_report["results"].items():
                if nuisance != "session" and "permutation_count" in result:
                    self.assertEqual(result["permutation_count"], 199)
                    self.assertEqual(len(result["permutation_accuracies"]), 199)
            verify_probe(
                root,
                paths["probe"],
                _extractor=self._extractor,
                _skeleton_evaluator=self._skeleton_evaluator,
            )
            report = build_readiness_report(root, REPOSITORY)
        self.assertFalse(report["g2b_collection_authorized"])
        self.assertFalse(report["training_authorized"])
        self.assertEqual(report["commands_authorized"], {})
        self.assertFalse(report["scientific_gates"]["strict_prediction_cache"]["verified"])
        self.assertFalse(report["scientific_gates"]["strict_prediction_cache"]["passed"])
        self.assertNotIn("strict_prediction_cache", report["g2b_gate_names"])

    def test_controls_are_distinct_and_preserve_non_object_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            paths = self._pipeline(root)
            oracle = self._read(paths["oracle"])
            controls = self._read(paths["controls"])["controls"]
        shuffled = controls["within_session_shuffle"]
        wrong = controls["matched_wrong_object"]
        self.assertGreater(shuffled["changed_fraction"], 0)
        self.assertLess(shuffled["changed_fraction"], 1)
        self.assertEqual(wrong["changed_fraction"], 1)
        self.assertNotEqual(shuffled["source_mappings"], wrong["source_mappings"])
        self.assertNotEqual(shuffled["predictions"], wrong["predictions"])
        source = {row["event_id"]: row for row in oracle["rows"]}
        for mapping in shuffled["source_mappings"] + wrong["source_mappings"]:
            row = source[mapping["event_id"]]
            donor = source[mapping["source_event_id"]]
            if mapping in shuffled["source_mappings"]:
                self.assertEqual(row["subject"], donor["subject"])
                self.assertEqual(row["session"], donor["session"])
                self.assertEqual(
                    row["causal_hand_object_state"],
                    donor["causal_hand_object_state"],
                )

    def test_primary_qa_must_exactly_equal_receipt_bound_main_subset_before_metrics(self):
        mutations = {
            "32 identical but wrong rows": lambda primary, secondary: [
                row.update(
                    observed_object=(
                        "component"
                        if row["observed_object"] == "screwdriver"
                        else "screwdriver"
                    )
                )
                for row in primary + secondary
            ],
            "single primary row drift": lambda primary, secondary: primary[0][
                "frames"
            ].update(decision_frame=primary[0]["frames"]["decision_frame"] + 1),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = self._kit(Path(temporary))
                rows = self._close_both(root)
                primary_path, secondary_path = self._write_qa_annotations(root, rows)
                primary = self._read(primary_path)
                secondary = self._read(secondary_path)
                mutate(primary, secondary)
                self._json(primary_path, primary)
                self._json(secondary_path, secondary)
                with mock.patch(
                    "har.g2a_evidence._kappa",
                    side_effect=AssertionError("agreement metrics ran"),
                ):
                    with self.assertRaisesRegex(EvidenceError, "exactly equal"):
                        run_agreement(
                            root,
                            primary_path,
                            secondary_path,
                            root / "qa/rejected_agreement.json",
                            argv=["adversarial_fixture"],
                            _allow_private_test=True,
                        )

    def test_agreement_artifact_hashes_both_qa_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            rows = self._close_both(root)
            primary, secondary = self._write_qa_annotations(root, rows)
            report = run_agreement(
                root,
                primary,
                secondary,
                root / "qa/agreement_report.json",
                argv=["private_fixture"],
                _allow_private_test=True,
            )
            expected_hashes = {
                "primary": sha256_file(primary),
                "secondary": sha256_file(secondary),
            }
        self.assertEqual(
            report["annotation_input_sha256"],
            expected_hashes,
        )

    def test_observed_object_support_band_is_structural_and_schedule_independent(self):
        cases = {
            "lower boundary": (16, True),
            "balanced": (20, True),
            "upper boundary": (24, True),
            "below band": (15, False),
            "above band": (25, False),
            "all one object": (40, False),
        }
        for label, (screwdriver_count, accepted) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = self._kit(Path(temporary))
                events = self._complete_session(root, "N01")
                for index, row in enumerate(events):
                    row["observed_object"] = (
                        "screwdriver" if index < screwdriver_count else "component"
                    )
                self._json(
                    root / "subjects/N01/session_01/annotations/events.json", events
                )
                call = lambda: close_session(
                    root,
                    "N01",
                    argv=["private_fixture"],
                    _capture_inspector=self._capture_inspector,
                )
                if accepted:
                    self.assertTrue(call()["physical_capture_verified"])
                else:
                    with self.assertRaisesRegex(EvidenceError, "observed-object counts"):
                        call()

    def test_control_strength_rejects_two_of_eighty_and_accepts_registered_boundaries(self):
        with self.assertRaisesRegex(EvidenceError, "changed fraction"):
            validate_control_strength("within_session_shuffle", 2, 80)
        for changed in (20, 40, 60):
            with self.subTest(changed=changed):
                self.assertEqual(
                    validate_control_strength(
                        "within_session_shuffle", changed, 80
                    ),
                    changed / 80,
                )
        self.assertEqual(
            validate_control_strength("matched_wrong_object", 80, 80), 1.0
        )
        with self.assertRaisesRegex(EvidenceError, "exactly every row"):
            validate_control_strength("matched_wrong_object", 79, 80)

    def test_relative_runbook_builder_paths_resolve_inside_exact_pilot_root(self):
        self._require_skeleton_runs()
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            self._close_both(root)
            relative_root = Path(os.path.relpath(root, REPOSITORY))
            cwd = Path.cwd()
            try:
                os.chdir(REPOSITORY)
                skeleton = build_skeleton_endpoint(
                    relative_root,
                    Path(os.path.relpath(ENDPOINT_RUN, REPOSITORY)),
                    Path(os.path.relpath(TEMPORAL_RUN, REPOSITORY)),
                    Path(os.path.relpath(CONTRACT_DATA, REPOSITORY)),
                    relative_root / "oracle/skeleton_endpoint_predictions.json",
                    argv=["literal_runbook_relative_paths"],
                    _evaluator=self._skeleton_evaluator,
                )
                cache = build_dinov2_feature_cache(
                    relative_root,
                    relative_root / "probe/dinov2_feature_cache.json",
                    argv=["literal_runbook_relative_paths"],
                    _extractor=self._extractor,
                )
                self.assertEqual(len(skeleton["rows"]), 80)
                self.assertEqual(len(cache["rows"]), 80)
                with self.assertRaises(EvidenceError):
                    build_dinov2_feature_cache(
                        relative_root,
                        relative_root / "../outside.json",
                        argv=["literal_runbook_relative_paths"],
                        _extractor=self._extractor,
                    )
            finally:
                os.chdir(cwd)

    def test_registration_schedule_and_assignments_must_replay(self):
        schedule_mutations = {
            "block": lambda row: row.update(block=row["block"] + 1),
            "region": lambda row: row.update(
                screwdriver_region=(
                    "north_east"
                    if row["screwdriver_region"] != "north_east"
                    else "north_west"
                )
            ),
        }
        for label, mutate in schedule_mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = self._kit(Path(temporary))
                self._complete_session(root, "N01")
                schedule_path = root / "subjects/N01/session_01/schedule.json"
                self._mutate(schedule_path, lambda value: mutate(value["rows"][0]))
                manifest_path = root / "subjects/N01/session_01/session_manifest.json"
                self._mutate(
                    manifest_path,
                    lambda value: value.update(schedule_sha256=sha256_file(schedule_path)),
                )
                with self.assertRaises(EvidenceError):
                    close_session(
                        root,
                        "N01",
                        argv=["private_fixture"],
                        _capture_inspector=self._capture_inspector,
                    )
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            paths = self._pipeline(root)
            assignments = root / "qa/primary_assignments.json"
            self._mutate(
                assignments,
                lambda value: value["event_ids"].reverse(),
            )
            with self.assertRaises(EvidenceError):
                verify_agreement(root, paths["agreement"], _allow_private_test=True)

    def test_decoded_timing_must_equal_manifest_timing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            self._complete_session(root, "N01")

            def shifted_timing(session: Path, manifest: dict) -> dict:
                facts = self._capture_inspector(session, manifest)
                facts["rgb_timestamps"] = [
                    timestamp + 0.25 for timestamp in facts["rgb_timestamps"]
                ]
                return facts

            with self.assertRaises(EvidenceError):
                close_session(
                    root,
                    "N01",
                    argv=["private_fixture"],
                    _capture_inspector=shifted_timing,
                )
        with tempfile.TemporaryDirectory() as temporary:
            root = self._kit(Path(temporary))
            self._complete_session(root, "N01")
            manifest_path = root / "subjects/N01/session_01/session_manifest.json"
            self._mutate(
                manifest_path,
                lambda value: value["source_timestamps"].update(
                    skeleton=[
                        timestamp + 0.25
                        for timestamp in value["source_timestamps"]["skeleton"]
                    ]
                ),
            )
            with self.assertRaises(EvidenceError):
                close_session(
                    root,
                    "N01",
                    argv=["private_fixture"],
                    _capture_inspector=self._capture_inspector,
                )

    def test_nuisance_and_dino_tampering_fail_independently(self):
        mutations = {
            "balanced_block": lambda value: value["rows"][0].update(
                balanced_block=value["rows"][0]["balanced_block"] + 1
            ),
            "scene": lambda value: value["rows"][0].update(scene="forged_scene"),
            "object_location": lambda value: value["rows"][0].update(
                object_location="north_west"
                if value["rows"][0]["object_location"] != "north_west" else "south_east"
            ),
            "DINO vector": lambda value: value["rows"][0]["features"].__setitem__(0, 9.0),
            "frame mapping": lambda value: value["frame_timestamp_mappings"][0].update(
                source_frame=value["frame_timestamp_mappings"][0]["source_frame"] + 1
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            base = self._kit(Path(temporary) / "base")
            self._pipeline(base)
            for index, (label, mutate) in enumerate(mutations.items()):
                with self.subTest(label=label):
                    root = Path(temporary) / f"case_{index}/synthetic_g2a_fixture"
                    shutil.copytree(base, root)
                    paths = {
                        "cache": root / "probe/dinov2_feature_cache.json",
                    }
                    self._mutate(paths["cache"], mutate)
                    with self.assertRaises(EvidenceError):
                        validate_feature_cache(root, paths["cache"], _extractor=self._extractor)
            root = Path(temporary) / "receipt_case/synthetic_g2a_fixture"
            shutil.copytree(base, root)
            paths = {"cache": root / "probe/dinov2_feature_cache.json"}
            receipt = root / "probe/dinov2_feature_cache_receipt.json"
            self._mutate(receipt, lambda value: value.update(encoder_provenance={"forged": True}))
            with self.assertRaises(EvidenceError):
                validate_feature_cache(root, paths["cache"], _extractor=self._extractor)
            root = Path(temporary) / "builder_case/synthetic_g2a_fixture"
            shutil.copytree(base, root)
            paths = {"oracle": root / "oracle/report.json"}
            receipt = root / "oracle/skeleton_endpoint_receipt.json"
            self._mutate(
                receipt,
                lambda value: value["builder_code_sha256"].update(
                    {"src/har/model.py": "0" * 64}
                ),
            )
            with self.assertRaises(EvidenceError):
                verify_oracle(
                    root, paths["oracle"], _skeleton_evaluator=self._skeleton_evaluator
                )

    def test_scientific_report_tampering_fails_exact_replay(self):
        cases = [
            ("oracle rows", "oracle", lambda value: value["rows"][0].update(true_label=9)),
            (
                "oracle predictions",
                "oracle",
                lambda value: value["predictions"]["combined"][0].update(predicted_label=9),
            ),
            (
                "agreement confusion",
                "agreement",
                lambda value: value["object_identity"]["confusion"]["matrix"][0].__setitem__(0, 0),
            ),
            (
                "agreement frame predictions",
                "agreement",
                lambda value: value["contact_state"]["event_intervals"][0].update(
                    primary_counts={"forged": 1}
                ),
            ),
            (
                "shortcut predictions",
                "shortcuts",
                lambda value: value["results"]["subject"]["predictions"][0].update(
                    predicted_nuisance="forged"
                ),
            ),
            (
                "shortcut permutations",
                "shortcuts",
                lambda value: value["results"]["subject"]["permutation_accuracies"].__setitem__(0, 1.0),
            ),
            (
                "lineage",
                "oracle",
                lambda value: value["closed_session_lineage"]["N01"].update(scene_id="forged"),
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            base = self._kit(Path(temporary) / "base")
            base_paths = self._pipeline(base)
            relatives = {key: path.relative_to(base) for key, path in base_paths.items()}
            for index, (label, key, mutate) in enumerate(cases):
                with self.subTest(label=label):
                    root = Path(temporary) / f"case_{index}/synthetic_g2a_fixture"
                    shutil.copytree(base, root)
                    paths = {name: root / relative for name, relative in relatives.items()}
                    self._mutate(paths[key], mutate)
                    verifier = {
                        "oracle": lambda: verify_oracle(
                            root, paths[key], _skeleton_evaluator=self._skeleton_evaluator
                        ),
                        "agreement": lambda: verify_agreement(
                            root, paths[key], _allow_private_test=True
                        ),
                        "shortcuts": lambda: verify_shortcuts(
                            root, paths[key], _extractor=self._extractor
                        ),
                    }[key]
                    with self.assertRaises(EvidenceError):
                        verifier()

    def test_control_probe_and_model_receipt_tampering_fails(self):
        cases = [
            (
                "control predictions",
                "controls",
                lambda value: value["controls"]["within_session_shuffle"]["predictions"][0].update(
                    predicted_label=9
                ),
            ),
            (
                "control metrics",
                "controls",
                lambda value: value["controls"]["within_session_shuffle"]["metrics"].update(
                    macro_f1=1.0
                ),
            ),
            (
                "probe predictions",
                "probe",
                lambda value: value["predictions"][0].update(predicted_label=9),
            ),
            (
                "probe rows",
                "probe",
                lambda value: value["rows"][0]["probe_features"].__setitem__(0, 7.0),
            ),
            (
                "checkpoint record",
                "skeleton",
                lambda value: value["model_files"]["endpoint_checkpoint"].update(sha256="0" * 64),
            ),
            (
                "config record",
                "skeleton",
                lambda value: value["model_files"]["endpoint_config"].update(sha256="0" * 64),
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            base = self._kit(Path(temporary) / "base")
            base_paths = self._pipeline(base)
            relatives = {key: path.relative_to(base) for key, path in base_paths.items()}
            for index, (label, key, mutate) in enumerate(cases):
                with self.subTest(label=label):
                    root = Path(temporary) / f"case_{index}/synthetic_g2a_fixture"
                    shutil.copytree(base, root)
                    paths = {name: root / relative for name, relative in relatives.items()}
                    self._mutate(paths[key], mutate)
                    if key == "controls":
                        call = lambda: verify_controls(
                            root, paths[key], _skeleton_evaluator=self._skeleton_evaluator
                        )
                    elif key == "probe":
                        call = lambda: verify_probe(
                            root,
                            paths[key],
                            _extractor=self._extractor,
                            _skeleton_evaluator=self._skeleton_evaluator,
                        )
                    else:
                        call = lambda: verify_oracle(
                            root, paths["oracle"], _skeleton_evaluator=self._skeleton_evaluator
                        )
                    with self.assertRaises(EvidenceError):
                        call()

    def test_each_oracle_direction_independently_requires_point_85(self):
        base = {
            "direction_event_accuracies": {"N01_to_N02": 0.85, "N02_to_N01": 0.85},
            "event_macro_f1": 0.80,
            "macro_f1_gain_over_skeleton": 0.10,
            "direction_macro_f1_gains": {"N01_to_N02": 0.01, "N02_to_N01": 0.01},
        }
        self.assertEqual(classify_oracle(base), "pass")
        for direction in base["direction_event_accuracies"]:
            value = copy.deepcopy(base)
            value["direction_event_accuracies"][direction] = 0.849999
            self.assertEqual(classify_oracle(value), "stop")

    def test_deterministic_private_build_and_no_argv_or_environment_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = self._kit(Path(temporary) / "one")
            self._close_both(first)
            cache = first / "probe/dinov2_feature_cache.json"
            build_dinov2_feature_cache(
                first, cache, argv=["synthetic_test", "--production"], _extractor=self._extractor
            )
            first_bytes = cache.read_bytes()
            with self.assertRaises(EvidenceError):
                validate_feature_cache(first, cache)
        self.assertTrue(first_bytes)
        self.assertNotIn("synthetic_contract", first_bytes.decode())

    def test_canonical_json_is_deterministic(self):
        self.assertEqual(canonical_json({"b": 1, "a": 2}), canonical_json({"a": 2, "b": 1}))


if __name__ == "__main__":
    unittest.main()
