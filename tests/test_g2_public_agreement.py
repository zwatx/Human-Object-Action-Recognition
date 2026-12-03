import builtins
import copy
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from har import g2_public
from tests import test_g2_public as g2_public_fixtures


class G2PublicAgreementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        helper = g2_public_fixtures.G2PublicTests()
        self.paths = helper._generate(self.root)
        self.bundle = self.paths["bundle"]
        self.manifest = self.root / "strict" / "expert_predictions.manifest.json"
        self.manifest.parent.mkdir()
        influence = {
            fold: {
                expert: {
                    "gradient_fit_subjects": ["P01"],
                    "checkpoint_selection_subjects": ["P13"],
                    "calibration_subjects": ["P14"],
                }
                for expert in ("skeleton", "object")
            }
            for fold in ("held_P15", "held_P16")
        }
        payload = {
            "schema": "har_expert_prediction_cache",
            "schema_version": 2,
            "rows": 3357,
            "continuous_rows": True,
            "class_names": ["a"],
            "source_hashes": {},
            "checkpoint_hashes": {},
            "checkpoint_config_hashes": {},
            "temperatures": {},
            "timing": {},
            "object_quality": {},
            "endpoint_checkpoint_sha256": "1" * 64,
            "expert_influence_subjects_by_fold": influence,
            "expert_protocol_evidence_by_fold": {
                fold: {
                    expert: {
                        "protected_final_used": False,
                        "selection_used_for_training_or_checkpointing": False,
                    }
                    for expert in ("skeleton", "object")
                }
                for fold in ("held_P15", "held_P16")
            },
            "scientific_provenance_eligible": True,
            "merger_training_justified": False,
            "protected_final_included": False,
            "npz_sha256": "2" * 64,
        }
        payload["manifest_sha256"] = hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        self._write_json(self.manifest, payload)
        self.expected_manifest_file_sha256 = g2_public.sha256_file(self.manifest)
        self.expected_manifest_canonical_sha256 = payload["manifest_sha256"]
        self.expected_npz_sha256 = payload["npz_sha256"]
        self._register("primary", "primary-annotator")
        self.expected_primary_assignment_sha256 = g2_public.sha256_file(
            self.bundle / "public" / "primary_assignment.json"
        )
        self.expected_registered_primary_sha256 = g2_public.sha256_file(
            self.bundle / "private" / "completed_observations" / "primary.json"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_json(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(g2_public.canonical_json(value))

    def _observations(self, role: str, annotator: str) -> dict:
        assignment = json.loads(
            (
                self.bundle
                / "public"
                / (
                    "primary_assignment.json"
                    if role == "primary"
                    else "secondary_qa_assignment.json"
                )
            ).read_text()
        )
        if role == "secondary_qa":
            primary = json.loads(
                (
                    self.bundle
                    / "private"
                    / "completed_observations"
                    / "primary.json"
                ).read_text()
            )["observations"]["annotations"]
            primary_by_id = {row["review_id"]: row for row in primary}
            annotations = [
                {
                    **copy.deepcopy(primary_by_id[row["review_id"]]),
                    "annotator_id": annotator,
                }
                for row in assignment["rows"]
            ]
        else:
            annotations = []
            for index, row in enumerate(assignment["rows"]):
                released = index % 2 == 1
                annotations.append({
                    "review_id": row["review_id"],
                    "annotator_id": annotator,
                    "usable": "usable",
                    "object_alias": "object_b" if released else "object_a",
                    "contact_observation": {
                        "state": "released" if released else "no_contact",
                        "first_contact_time_seconds": 0.5 if released else None,
                        "grasp_boundary_seconds": 1.0 if released else None,
                        "release_boundary_seconds": 1.5 if released else None,
                    },
                    "visibility": {
                        "object": "visible",
                        "contact": "visible",
                        "boundary": "visible",
                        "missingness_reason": "none",
                    },
                })
        return {
            "schema": "har_g2_public_observations",
            "schema_version": 1,
            "assignment_role": role,
            "training_authorized": False,
            "merger_training_justified": False,
            "annotations": annotations,
        }

    def _register(
        self,
        role: str,
        annotator: str,
        mutate=None,
    ) -> None:
        observations = self._observations(role, annotator)
        if mutate is not None:
            mutate(observations)
        source = self.root / f"{role}-{annotator}.json"
        self._write_json(source, observations)
        g2_public.register_completed_observations(self.bundle, source, role)

    def _analyze(self, report: Path | None = None) -> dict:
        return g2_public.analyze_observations(
            self.bundle,
            self.manifest,
            report_path=report,
            _expected_oof_file_sha256=self.expected_manifest_file_sha256,
            _expected_oof_canonical_sha256=self.expected_manifest_canonical_sha256,
            _expected_oof_npz_sha256=self.expected_npz_sha256,
            _expected_primary_assignment_sha256=(
                self.expected_primary_assignment_sha256
            ),
            _expected_registered_primary_sha256=(
                self.expected_registered_primary_sha256
            ),
        )

    def test_primary_only_is_descriptive_pending_and_never_authorizes(self) -> None:
        report = self._analyze()
        self.assertEqual(report["agreement"]["agreement_status"], "pending")
        descriptive = report["primary_descriptive_analysis"]
        self.assertEqual(descriptive["overall"]["count"], 80)
        self.assertEqual(
            descriptive["overall"]["usable"]["usable"],
            {"numerator": 80, "denominator": 80, "proportion": 1.0},
        )
        self.assertEqual(
            set(descriptive["by_private_class_id"]), {"2", "3", "8", "9"}
        )
        self.assertFalse(report["protected_final_accessed"])
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["merger_training_justified"])
        self.assertFalse(report["training_command_emitted"])
        self.assertFalse(
            report["strict_cache_provenance_replay"]["npz_opened"]
        )
        self.assertIn(
            "genuine independence is a procedural requirement",
            report["annotator_independence_statement"],
        )

    def test_production_primary_identities_reject_different_valid_bundle(self) -> None:
        self.assertNotEqual(
            self.expected_primary_assignment_sha256,
            g2_public.G2_PUBLIC_V3_PRIMARY_ASSIGNMENT_SHA256,
        )
        self.assertNotEqual(
            self.expected_registered_primary_sha256,
            g2_public.G2_PUBLIC_V3_REGISTERED_PRIMARY_SHA256,
        )
        with self.assertRaisesRegex(
            g2_public.G2PublicError, "primary evidence identity drifted"
        ):
            g2_public.analyze_observations(
                self.bundle,
                self.manifest,
                _expected_oof_file_sha256=self.expected_manifest_file_sha256,
                _expected_oof_canonical_sha256=(
                    self.expected_manifest_canonical_sha256
                ),
                _expected_oof_npz_sha256=self.expected_npz_sha256,
            )

    def test_preregistered_boundary_decision_boundaries(self) -> None:
        primary = self._observations("primary", "primary")["annotations"][:32]
        for row in primary:
            for field in g2_public.BOUNDARY_FIELDS:
                if row["contact_observation"][field] is not None:
                    row["contact_observation"][field] = 0.0

        for difference, expected in (
            (0.20, "pass"),
            (math.nextafter(0.20, math.inf), "review"),
            (0.30, "review"),
            (math.nextafter(0.30, math.inf), "stop"),
        ):
            with self.subTest(difference=difference):
                secondary = copy.deepcopy(primary)
                for row in secondary:
                    for field in g2_public.BOUNDARY_FIELDS:
                        value = row["contact_observation"][field]
                        if value is not None:
                            row["contact_observation"][field] = difference
                agreement = g2_public._agreement(primary, secondary)
                self.assertEqual(
                    agreement["overall_median_absolute_difference_seconds"],
                    difference,
                )
                self.assertEqual(agreement["agreement_status"], expected)

        without_boundaries = copy.deepcopy(primary)
        for row in without_boundaries:
            for field in g2_public.BOUNDARY_FIELDS:
                row["contact_observation"][field] = None
        agreement = g2_public._agreement(without_boundaries, without_boundaries)
        self.assertEqual(agreement["overall_matched_boundary_count"], 0)
        self.assertIsNone(
            agreement["overall_median_absolute_difference_seconds"]
        )
        self.assertEqual(agreement["agreement_status"], "stop")

    def test_exact_32_row_reconstruction_and_pass(self) -> None:
        self._register("secondary_qa", "secondary-annotator")
        report = self._analyze()
        agreement = report["agreement"]
        self.assertEqual(agreement["agreement_status"], "pass")
        self.assertEqual(agreement["qa_rows"], 32)
        expected = json.loads(
            (self.bundle / "private" / "selection.json").read_text()
        )["secondary_qa_review_ids"]
        actual = [
            row["review_id"]
            for row in report["original_pre_adjudication_annotations"][
                "primary_subset"
            ]
        ]
        self.assertEqual(actual, expected)

    def test_preregistered_review_and_stop_thresholds(self) -> None:
        def review_mutation(observations):
            for row in observations["annotations"][:4]:
                row["object_alias"] = (
                    "object_b" if row["object_alias"] == "object_a" else "object_a"
                )
                released = row["contact_observation"]["state"] != "released"
                row["contact_observation"] = {
                    "state": "released" if released else "no_contact",
                    "first_contact_time_seconds": 0.5 if released else None,
                    "grasp_boundary_seconds": 1.0 if released else None,
                    "release_boundary_seconds": 1.5 if released else None,
                }

        self._register("secondary_qa", "secondary", review_mutation)
        self.assertEqual(self._analyze()["agreement"]["agreement_status"], "review")

        with tempfile.TemporaryDirectory() as temporary:
            other = G2PublicAgreementTests(methodName="runTest")
            other.temporary = tempfile.TemporaryDirectory(dir=temporary)
            other.root = Path(other.temporary.name)
            helper = g2_public_fixtures.G2PublicTests()
            other.paths = helper._generate(other.root)
            other.bundle = other.paths["bundle"]
            other.manifest = other.root / "manifest.json"
            other._write_json(other.manifest, json.loads(self.manifest.read_text()))
            other.expected_manifest_file_sha256 = g2_public.sha256_file(
                other.manifest
            )
            other.expected_manifest_canonical_sha256 = json.loads(
                other.manifest.read_text()
            )["manifest_sha256"]
            other.expected_npz_sha256 = json.loads(
                other.manifest.read_text()
            )["npz_sha256"]
            other._register("primary", "primary")
            other.expected_primary_assignment_sha256 = g2_public.sha256_file(
                other.bundle / "public" / "primary_assignment.json"
            )
            other.expected_registered_primary_sha256 = g2_public.sha256_file(
                other.bundle
                / "private"
                / "completed_observations"
                / "primary.json"
            )

            def stop_mutation(observations):
                for row in observations["annotations"][:8]:
                    row["object_alias"] = (
                        "object_b"
                        if row["object_alias"] == "object_a"
                        else "object_a"
                    )

            other._register("secondary_qa", "secondary", stop_mutation)
            self.assertEqual(
                other._analyze()["agreement"]["agreement_status"], "stop"
            )
            other.temporary.cleanup()

    def test_kappa_degeneracy_stops(self) -> None:
        def constant(observations):
            for row in observations["annotations"]:
                row["object_alias"] = "object_a"

        primary_path = (
            self.bundle / "private" / "completed_observations" / "primary.json"
        )
        registered = json.loads(primary_path.read_text())
        for row in registered["observations"]["annotations"]:
            row["object_alias"] = "object_a"
        observations_bytes = g2_public.canonical_json(
            registered["observations"]
        ).encode()
        registered["receipt"]["observations_sha256"] = hashlib.sha256(
            observations_bytes
        ).hexdigest()
        registered["receipt"]["observations_bytes"] = len(observations_bytes)
        self._write_json(primary_path, registered)
        self.expected_registered_primary_sha256 = g2_public.sha256_file(primary_path)
        self._register("secondary_qa", "secondary", constant)
        agreement = self._analyze()["agreement"]
        self.assertTrue(agreement["kappas"]["object_alias"]["degenerate"])
        self.assertEqual(agreement["agreement_status"], "stop")

    def test_boundary_presence_mismatch_forces_review(self) -> None:
        def mismatch(observations):
            row = observations["annotations"][1]
            row["contact_observation"] = {
                "state": "unclear",
                "first_contact_time_seconds": None,
                "grasp_boundary_seconds": 1.0,
                "release_boundary_seconds": 1.5,
            }

        self._register("secondary_qa", "secondary", mismatch)
        agreement = self._analyze()["agreement"]
        self.assertEqual(
            agreement["overall_boundary_presence_mismatch_count"], 1
        )
        self.assertEqual(agreement["agreement_status"], "review")

    def test_same_annotator_and_assignment_order_are_rejected(self) -> None:
        with self.assertRaisesRegex(g2_public.G2PublicError, "different annotator"):
            self._register("secondary_qa", "primary-annotator")
        assignment = self.bundle / "public" / "secondary_qa_assignment.json"
        value = json.loads(assignment.read_text())
        value["rows"][0], value["rows"][1] = value["rows"][1], value["rows"][0]
        self._write_json(assignment, value)
        with self.assertRaises(g2_public.G2PublicError):
            self._analyze()

    def test_receipt_assignment_and_manifest_drift_are_rejected(self) -> None:
        cases = (
            (self.bundle / "private" / "selection_receipt.json", b" "),
            (self.bundle / "public" / "primary_assignment.json", b" "),
            (self.manifest, b"\n"),
        )
        for path, suffix in cases:
            with self.subTest(path=path.name):
                original = path.read_bytes()
                if path == self.manifest:
                    value = json.loads(original)
                    value["rows"] = 3356
                    path.write_text(g2_public.canonical_json(value))
                else:
                    path.write_bytes(original + suffix)
                with self.assertRaises(g2_public.G2PublicError):
                    self._analyze()
                path.write_bytes(original)

    def test_rejected_cache_flags_and_protected_final_are_rejected(self) -> None:
        original = self.manifest.read_bytes()
        for field, value in (
            ("scientific_provenance_eligible", False),
            ("merger_training_justified", True),
            ("protected_final_included", True),
        ):
            with self.subTest(field=field):
                payload = json.loads(self.manifest.read_text())
                payload[field] = value
                unsigned = dict(payload)
                unsigned.pop("manifest_sha256")
                payload["manifest_sha256"] = hashlib.sha256(
                    json.dumps(
                        unsigned,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode()
                ).hexdigest()
                self._write_json(self.manifest, payload)
                with self.assertRaises(g2_public.G2PublicError):
                    self._analyze()
                self.manifest.write_bytes(original)

    def test_npz_is_never_opened(self) -> None:
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path.suffix == ".npz":
                raise AssertionError("NPZ opened")
            return original_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", guarded_open):
            self._analyze()

    def test_no_report_leaves_bundle_unchanged(self) -> None:
        def snapshot():
            return {
                path.relative_to(self.bundle).as_posix(): (
                    "directory" if path.is_dir() else g2_public.sha256_file(path)
                )
                for path in self.bundle.rglob("*")
                if not path.is_symlink()
            }

        before = snapshot()
        self._analyze()
        self.assertEqual(snapshot(), before)

    def test_no_report_analysis_uses_no_write_capable_boundary(self) -> None:
        original_open = builtins.open
        original_os_open = os.open

        def guarded_open(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in ("w", "a", "x", "+")):
                raise AssertionError(f"write-capable builtins.open: {mode}")
            return original_open(file, mode, *args, **kwargs)

        def guarded_os_open(path, flags, *args, **kwargs):
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT
            if flags & write_flags:
                raise AssertionError(f"write-capable os.open flags: {flags}")
            return original_os_open(path, flags, *args, **kwargs)

        denied = mock.Mock(side_effect=AssertionError("write boundary reached"))
        with (
            mock.patch.object(tempfile, "TemporaryDirectory", denied),
            mock.patch.object(Path, "write_bytes", denied),
            mock.patch.object(Path, "write_text", denied),
            mock.patch.object(builtins, "open", guarded_open),
            mock.patch.object(os, "open", guarded_os_open),
            mock.patch.object(g2_public, "_write_exclusive_file", denied),
            mock.patch.object(g2_public, "_write_staged_file", denied),
            mock.patch.object(g2_public, "write_once_json", denied),
        ):
            report = self._analyze()

        self.assertEqual(report["agreement"]["agreement_status"], "pending")
        self.assertEqual(
            report["primary_descriptive_analysis"]["overall"]["count"], 80
        )
        self.assertFalse(report["protected_final_accessed"])
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["merger_training_justified"])
        self.assertFalse(report["training_command_emitted"])

    def test_private_exclusive_report_write_and_public_rejection(self) -> None:
        public_report = self.bundle / "public" / "evidence.json"
        with self.assertRaisesRegex(g2_public.G2PublicError, "bundle/private"):
            self._analyze(public_report)
        report_path = self.bundle / "private" / "evidence.json"
        report = self._analyze(report_path)
        self.assertEqual(json.loads(report_path.read_text()), report)
        with self.assertRaisesRegex(g2_public.G2PublicError, "already exists"):
            self._analyze(report_path)

    def test_nested_symlink_report_escape_is_rejected(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        link = self.bundle / "private" / "escape"
        link.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(g2_public.G2PublicError, "bundle/private"):
            self._analyze(link / "report.json")
        self.assertFalse((outside / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
