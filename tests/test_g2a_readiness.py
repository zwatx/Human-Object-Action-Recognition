import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from har.evidence import sha256_file
from har.g2a_readiness import (
    DERIVED_EVIDENCE,
    SOURCE_PATHS,
    build_readiness_report,
    canonical_json,
    classify_boundary_seconds,
    classify_control,
    classify_kappa,
    classify_oracle,
    classify_probe,
    classify_visibility,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class G2AReadinessTests(unittest.TestCase):
    def _write_json(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def _event(self, subject: str, ordinal: int, class_id: int) -> dict:
        take = class_id in {2, 8}
        start = ordinal * 10
        states = (
            ("no_contact", "contact")
            if take else ("grasped", "released")
        )
        return {
            "schema_version": 2,
            "event_id": f"{subject}_S01_E{ordinal:03d}",
            "subject": subject,
            "session": 1,
            "recording": f"{subject}_session_01",
            "observed_object": "screwdriver" if class_id in {2, 3} else "component",
            "frames": {
                "event_onset": start,
                "decision_frame": start + 2,
                "event_offset": start + 7,
            },
            "state_transitions": [
                {"frame": frame, "state": state}
                for frame, state in zip(
                    (start, start + 2), states
                )
            ],
            "visibility": {
                "object": True, "contact": True, "release_surface": True,
                "usable": True, "missingness_reason": None,
            },
            "causal_annotation": True,
            "annotator": "A",
            "adjudication": None,
        }

    def _fixture(self, root: Path, *, diagnostics: bool = False) -> Path:
        pilot = root / "pilot"
        self._write_json(pilot / "protocol.json", {
            "schema_version": 2, "subjects": ["N01", "N02"],
            "sessions": ["session_01"], "protected_final_excluded": True,
        })
        assignments = []
        for subject in ("N01", "N02"):
            session = pilot / "subjects" / subject / "session_01"
            captures = []
            for stream, name in (("skeleton", "capture.bvh"), ("rgb", "capture.mp4")):
                artifact = session / stream / name
                artifact.parent.mkdir(parents=True)
                artifact.write_bytes(f"{subject}-{stream}".encode())
                captures.append({"path": f"{stream}/{name}", "sha256": sha256_file(artifact)})
            events = []
            ordinal = 1
            schedule_rows = []
            for class_id in (2, 3, 8, 9):
                for repetition in range(10):
                    event = self._event(subject, ordinal, class_id)
                    events.append(event)
                    schedule_rows.append({
                        key: event[key] for key in (
                            "event_id", "subject", "session"
                        )
                    })
                    schedule_rows[-1].update(
                        class_id=class_id,
                        verb="take" if class_id in {2, 8} else "put_down",
                        object="screwdriver" if class_id in {2, 3} else "component",
                    )
                    schedule_rows[-1].update(block=(ordinal - 1) // 4 + 1, block_position=(ordinal - 1) % 4 + 1)
                    schedule_rows[-1].update(
                        screwdriver_region=("north_west", "north_east", "south_west", "south_east")[
                            (ordinal - 1) % 4
                        ],
                        component_region=("south_east", "south_west", "north_east", "north_west")[
                            (ordinal - 1) % 4
                        ],
                    )
                    if repetition < 4:
                        assignments.append(event["event_id"])
                    ordinal += 1
            self._write_json(session / "schedule.json", {
                "schema_version": 2, "status": "frozen", "rows": schedule_rows,
                "protected_final_excluded": True,
            })
            self._write_json(session / "session_manifest.json", {
                "schema_version": 2, "status": "complete",
                "subject": subject, "session": "session_01",
                "recording_id": f"{subject}_session_01",
                "scene_id": f"scene_{subject}",
                "schedule_sha256": sha256_file(session / "schedule.json"),
                "invocation": {"capture_system": "registered_test_fixture"},
                "subject_roles": {subject: "g2a_capture_subject"},
                "protected_final_excluded": True,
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
                "camera_transform": {"matrix": [1, 0, 0, 1]},
                "skeleton_transform": {"matrix": [1, 0, 0, 1]},
                "frame_rates": {"skeleton": 30, "rgb": 30},
                "dropped_frames": {"skeleton": 0, "rgb": 0},
                "synchronization": {"pulse_observed": True, "residual_seconds": 0.001},
                "source_timestamps": {
                    "skeleton": [index / 30 for index in range(500)],
                    "rgb": [index / 30 for index in range(500)],
                },
                "monotonic_capture_clock": True,
                "causal_visibility_checked": True,
                "raw_capture_hashes": captures,
            })
            self._write_json(session / "annotations/events.json", events)
            receipt_artifacts = [
                pilot / "protocol.json",
                session / "schedule.json",
                session / "session_manifest.json",
                session / "annotations/events.json",
                session / "skeleton/capture.bvh",
                session / "rgb/capture.mp4",
            ]
            self._write_json(pilot / f"receipts/{subject}_session_01.json", {
                "schema_version": 2,
                "artifact_type": "g2a_session_receipt",
                "source_hashes": [
                    {
                        "path": path.relative_to(pilot).as_posix(),
                        "sha256": sha256_file(path),
                    }
                    for path in receipt_artifacts
                ],
                "invocation": {"receipt_writer": "registered_test_fixture"},
                "subject_roles": {subject: "g2a_capture_subject"},
                "protected_final_excluded": True,
                "legacy_arrays_excluded": True,
                "training_authorized": False,
                "capture_verification_mode": "production",
                "scene_id": f"scene_{subject}",
                "recording_id": f"{subject}_session_01",
            })
        self._write_json(pilot / "qa/double_annotation_assignments.json", {
            "schema_version": 2, "event_ids": assignments,
        })
        self._write_json(pilot / "qa/agreement_report.json", {
            "object_kappa": 1.0, "contact_kappa": 1.0,
            "median_boundary_disagreement_seconds": 0.0,
            "double_annotated_event_ids": assignments,
        })
        if diagnostics:
            for relative in DERIVED_EVIDENCE:
                path = pilot / relative
                if path.exists():
                    continue
                self._write_json(path, {
                    "schema_version": 2,
                    "median_event_accuracy": 1.0,
                    "event_macro_f1": 1.0,
                    "macro_f1_gain_over_skeleton": 1.0,
                    "direction_macro_f1_gains": {"N01_to_N02": 1.0, "N02_to_N01": 1.0},
                    "mean_per_subject_event_accuracy": 1.0,
                    "oracle_improvement_recovery": 1.0,
                })
        return pilot

    def _report(self, pilot: Path) -> dict:
        return build_readiness_report(pilot, REPOSITORY_ROOT)

    def _events(self, pilot: Path, subject: str = "N01"):
        path = pilot / f"subjects/{subject}/session_01/annotations/events.json"
        return path, json.loads(path.read_text())

    def test_complete_hand_authored_fixture_remains_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._report(self._fixture(Path(tmp), diagnostics=True))
        self.assertFalse(report["structural_readiness"]["passed"])
        self.assertEqual(report["decision"], "stop_invalid_g2a_evidence")
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["g2b_collection_authorized"])
        self.assertEqual(report["commands_authorized"], {})
        self.assertFalse(report["g2b_collection_authorized"])
        self.assertFalse(report["scientific_gates"]["linked_provenance"]["passed"])

    def test_absent_data_separates_exact_physical_and_derived_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._report(Path(tmp) / "absent")
        expected = {"protocol.json"}
        expected.update({"receipts", "receipts/N01_session_01.json", "receipts/N02_session_01.json"})
        expected.update(
            f"subjects/{subject}/session_01/{item}"
            for subject in ("N01", "N02")
            for item in ("session_manifest.json", "skeleton", "rgb", "annotations/events.json")
        )
        self.assertEqual(set(report["missing_physical_inputs"]), expected)
        self.assertEqual(set(report["pending_derived_evidence"]), set(DERIVED_EVIDENCE))
        self.assertEqual(report["decision"], "blocked_missing_physical_inputs")

    def test_annotation_schema_extra_mapping_states_and_adjudication(self):
        mutations = [
            lambda row: row.update(extra=True),
            lambda row: row.update(schema_version=1),
            lambda row: row.update(event_id="N02_S01_E001"),
            lambda row: row.update(class_id=2),
            lambda row: row["frames"].update(decision_frame=-1),
            lambda row: row["state_transitions"].__setitem__(1, {"frame": 999, "state": "contact"}),
            lambda row: row["visibility"].update(missingness_reason="guess"),
            lambda row: row.update(annotator=" "),
            lambda row: row.update(adjudication={"adjudicator": "A", "reason": "x", "extra": 1}),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as tmp:
                pilot = self._fixture(Path(tmp))
                path, events = self._events(pilot)
                mutate(events[0])
                self._write_json(path, events)
                report = self._report(pilot)
                self.assertEqual(report["decision"], "stop_invalid_g2a_evidence")
                self.assertTrue(report["validation_errors"])

    def test_empty_events_fails_exact_event_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            path, _ = self._events(pilot)
            self._write_json(path, [])
            report = self._report(pilot)
        self.assertIn("event count/class-balance/unique-ID drift", report["validation_errors"])
        self.assertFalse(report["structural_readiness"]["passed"])

    def test_visibility_missingness_combinations_are_enforced(self):
        mutations = [
            lambda visibility: visibility.update(usable=False, missingness_reason=None),
            lambda visibility: visibility.update(missingness_reason="blur"),
            lambda visibility: visibility.update(object=False, usable=True, missingness_reason="blur"),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as tmp:
                pilot = self._fixture(Path(tmp))
                path, events = self._events(pilot)
                mutate(events[0]["visibility"])
                self._write_json(path, events)
                report = self._report(pilot)
                self.assertTrue(any("visibility" in error or "missingness" in error
                                    for error in report["validation_errors"]))

    def test_take_visibility_does_not_require_release_surface(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            for subject in ("N01", "N02"):
                path, events = self._events(pilot, subject)
                for row in events:
                    if not any(
                        transition["state"] == "released"
                        for transition in row["state_transitions"]
                    ):
                        row["visibility"]["release_surface"] = False
                self._write_json(path, events)
            report = self._report(pilot)
        self.assertFalse(any(
            "visibility" in error or "missingness" in error
            for error in report["validation_errors"]
        ))
        self.assertEqual(report["structural_readiness"]["visibility_rate"], 1.0)

    def test_visibility_rate_uses_canonical_usable_at_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            changed = 0
            for subject in ("N01", "N02"):
                path, events = self._events(pilot, subject)
                for row in events:
                    release_observed = any(
                        transition["state"] == "released"
                        for transition in row["state_transitions"]
                    )
                    if not release_observed:
                        row["visibility"]["release_surface"] = False
                    elif changed < 4:
                        row["visibility"].update(
                            release_surface=False,
                            usable=False,
                            missingness_reason="object_occlusion",
                        )
                        changed += 1
                self._write_json(path, events)
            report = self._report(pilot)
        self.assertEqual(report["structural_readiness"]["visibility_rate"], 0.95)
        self.assertEqual(report["structural_readiness"]["visibility_diagnostic"], "pass")

    def test_generic_decision_frame_and_causal_cutoff_are_enforced(self):
        mutations = [
            lambda row: row["frames"].update(decision_frame=None),
            lambda row: row["frames"].update(decision_frame=row["frames"]["event_offset"] + 1),
            lambda row: row["state_transitions"][-1].update(
                frame=row["frames"]["decision_frame"] + 1
            ),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as tmp:
                pilot = self._fixture(Path(tmp))
                path, events = self._events(pilot)
                mutate(events[0])
                self._write_json(path, events)
                report = self._report(pilot)
                self.assertTrue(any(
                    "decision" in error or "frame" in error or "cutoff" in error
                    for error in report["validation_errors"]
                ))

    def test_fixture_without_immutable_receipts_stays_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            (pilot / "receipts/N01_session_01.json").unlink()
            report = self._report(pilot)
        self.assertIn("receipts/N01_session_01.json", report["missing_physical_inputs"])
        self.assertFalse(report["structural_readiness"]["passed"])

    def test_receipt_and_manifest_provenance_are_enforced(self):
        mutations = [
            ("receipt", lambda value: value.pop("schema_version")),
            ("receipt", lambda value: value.pop("source_hashes")),
            ("receipt", lambda value: value.pop("invocation")),
            ("receipt", lambda value: value.pop("subject_roles")),
            ("receipt", lambda value: value.pop("protected_final_excluded")),
            ("manifest", lambda value: value.pop("invocation")),
            ("manifest", lambda value: value.pop("subject_roles")),
            ("manifest", lambda value: value.pop("protected_final_excluded")),
        ]
        for target, mutate in mutations:
            with self.subTest(target=target, mutate=mutate), tempfile.TemporaryDirectory() as tmp:
                pilot = self._fixture(Path(tmp))
                relative = (
                    "receipts/N01_session_01.json"
                    if target == "receipt"
                    else "subjects/N01/session_01/session_manifest.json"
                )
                path = pilot / relative
                value = json.loads(path.read_text())
                mutate(value)
                self._write_json(path, value)
                report = self._report(pilot)
                self.assertFalse(report["structural_readiness"]["passed"])
                self.assertTrue(report["validation_errors"])

    def test_capture_hash_coverage_metadata_timestamps_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            session = pilot / "subjects/N01/session_01"
            (session / "rgb/undeclared.bin").write_bytes(b"x")
            report = self._report(pilot)
            self.assertTrue(any("coverage mismatch" in error for error in report["validation_errors"]))
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            manifest_path = pilot / "subjects/N01/session_01/session_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest.pop("camera_transform")
            manifest["source_timestamps"]["rgb"] = [0.1, 0.0]
            manifest["raw_capture_hashes"][0]["path"] = "../../protocol.json"
            self._write_json(manifest_path, manifest)
            report = self._report(pilot)
            errors = "\n".join(report["validation_errors"])
            self.assertIn("camera_transform", errors)
            self.assertIn("non-monotonic", errors)
            self.assertIn("path escape", errors)
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            session = pilot / "subjects/N01/session_01"
            os.symlink(session / "rgb/capture.mp4", session / "skeleton/link.bin")
            report = self._report(pilot)
            self.assertTrue(any("symlink" in error for error in report["validation_errors"]))

    def test_assignments_must_be_real_completed_and_stratified(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp))
            assignment_path = pilot / "qa/double_annotation_assignments.json"
            assignments = json.loads(assignment_path.read_text())
            assignments["event_ids"][0] = assignments["event_ids"][4]
            self._write_json(assignment_path, assignments)
            report = self._report(pilot)
        errors = "\n".join(report["validation_errors"])
        self.assertIn("four per subject/class stratum", errors)
        self.assertIn("exactly match assignments", errors)

    def test_all_scientific_and_provenance_gates_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._report(self._fixture(Path(tmp), diagnostics=True))
        gates = report["scientific_gates"]
        self.assertIn("oracle_component_gains", gates)
        self.assertIn("shortcut_checks", gates)
        self.assertIn("linked_provenance", gates)
        self.assertIn("strict_prediction_cache", gates)
        self.assertFalse(gates["strict_prediction_cache"]["verified"])
        self.assertFalse(gates["strict_prediction_cache"]["passed"])
        self.assertEqual(set(report["g2b_gate_names"]), set(gates) - {"strict_prediction_cache"})
        self.assertIn("subject, session, scene, and object-location", gates["shortcut_checks"]["name"])

    def test_threshold_boundaries(self):
        self.assertEqual(classify_visibility(0.95), "pass")
        self.assertEqual(classify_visibility(0.90), "review")
        self.assertEqual(classify_visibility(0.899999), "stop")
        self.assertEqual(classify_kappa(0.85), "pass")
        self.assertEqual(classify_kappa(0.75), "review")
        self.assertEqual(classify_boundary_seconds(0.20), "pass")
        self.assertEqual(classify_boundary_seconds(0.30), "review")
        oracle = {
            "direction_event_accuracies": {"N01_to_N02": 0.85, "N02_to_N01": 0.85},
            "event_macro_f1": 0.80,
            "macro_f1_gain_over_skeleton": 0.10,
            "direction_macro_f1_gains": {"N01_to_N02": 0.01, "N02_to_N01": 0.01},
        }
        self.assertEqual(classify_oracle(oracle), "pass")
        stopped = copy.deepcopy(oracle)
        stopped["direction_macro_f1_gains"]["N02_to_N01"] = 0
        self.assertEqual(classify_oracle(stopped), "stop")
        self.assertEqual(classify_probe({
            "mean_per_subject_event_accuracy": 0.75,
            "oracle_improvement_recovery": 0.60,
        }), "pass")
        self.assertEqual(classify_control(0.50), "pass")
        self.assertEqual(classify_control(0.35), "review")

    def test_output_is_deterministic_and_has_no_nonexistent_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = self._fixture(Path(tmp), diagnostics=True)
            first = self._report(pilot)
            second = self._report(pilot)
        self.assertEqual(canonical_json(first), canonical_json(second))
        self.assertEqual(first["commands_authorized"], {})
        self.assertEqual(
            [key for key in first if "command" in key.lower()],
            ["commands_authorized"],
        )

    def test_supersedes_binds_rejected_report_paths_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repository = Path(tmp) / "repository"
            for relative in SOURCE_PATHS.values():
                target = repository / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((REPOSITORY_ROOT / relative).read_bytes())
            report = build_readiness_report(Path(tmp) / "absent", repository)
        self.assertEqual(
            report["supersedes"],
            [
                {
                    "path": "outputs/g2a_readiness_20260729/readiness_report.json",
                    "sha256": "61ab65817ad4f42e69d57c842f0e72a2536d2cf700dbc466e95e3b7dead0d213",
                    "status": "rejected",
                    "reason": "V1 trusted self-declared metrics and could authorize training at G2-A.",
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v2/readiness_report.json",
                    "sha256": "92f82690b6263e7ddf6d15d73824f999a95a558f403ab0c6d107bf787d8e005e",
                    "status": "rejected",
                    "reason": "V2 emitted a command and did not enforce immutable receipts or complete annotations.",
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v3/readiness_report.json",
                    "sha256": "97544491bbd36e5181bffcc75b3da1bf544b72578e61279969e5c4e7a0bf5036",
                    "status": "rejected",
                    "reason": "V3 did not bind V1/V2 hashes and required rejected reports after synchronization.",
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v4/readiness_report.json",
                    "sha256": "ba3d7d09d5be814282b5487e99455b3b149b996a6c120e4b21fbb44dfa1bee52",
                    "status": "superseded",
                    "reason": "V4 established fail-closed physical validation but predated the five machine-verifiable runners.",
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v5/readiness_report.json",
                    "sha256": "f38dd972614e3b8b872255f9192fdeb5f03bd9f9b3e893b67449d65b50c33d65",
                    "status": "rejected",
                    "reason": "V5 contained six blocking authorization defects identified by independent review.",
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v6/readiness_report.json",
                    "sha256": "2d484fa248c64fc380bb81803723530a7ceb71b783cd4df30757dbc6ffd7a043",
                    "status": "rejected",
                    "reason": (
                        "V6 trusted self-authorized synthetic inputs and derived report contents "
                        "instead of replaying registered builders from receipt-bound capture."
                    ),
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v7/readiness_report.json",
                    "sha256": "48bbedff5ff32b29eb7567ec6bff6243094bd2de5e8479f738786fdc6bc5cfee",
                    "status": "rejected",
                    "reason": (
                        "V7 coupled observations and DINO crops to schedule labels, "
                        "encoded the oracle target, duplicated both controls, "
                        "miscomputed take visibility, and documented failing relative builder paths."
                    ),
                },
                {
                    "path": "outputs/g2a_readiness_20260729_v8/readiness_report.json",
                    "sha256": "699a9ae3f1ed6544eb4f45f87e62242ec681ece45a3624808d4ac9e548e760a5",
                    "status": "rejected",
                    "reason": (
                        "V8 allowed agreement on QA annotations unrelated to the "
                        "receipt-bound main stream and accepted effectively identity shuffles."
                    ),
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
