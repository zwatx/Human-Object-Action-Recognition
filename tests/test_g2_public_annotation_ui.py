import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from har import g2_public
from scripts import g2_public_annotation_ui as annotation_ui


class G2PublicAnnotationUITests(unittest.TestCase):
    def _write_json(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(g2_public.canonical_json(value))

    def _assignment(self, role: str, count: int) -> dict:
        rows = []
        offset = 0 if role == "primary" else 40
        for index in range(count):
            review_id = f"{offset + index:016X}"
            rows.append(
                {
                    "review_id": review_id,
                    "media_filename": f"clip_{review_id}.mp4",
                    "subject_alias": "A" if index % 2 == 0 else "B",
                    "clip_timing": {
                        "start_seconds": 0.0,
                        "stop_seconds": 4.0 + index / 100,
                        "duration_seconds": 4.0 + index / 100,
                    },
                }
            )
        return {
            "schema": "har_g2_public_blinded_assignment",
            "schema_version": 1,
            "path_name": "G2-Public",
            "assignment_role": role,
            "instructions": (
                "Complete observations independently."
                if role == "secondary_qa"
                else "Complete observations from visible evidence."
            ),
            "rows": rows,
        }

    def _artifact(self, bundle: Path, relative: str) -> dict:
        path = bundle / relative
        return {
            "path": relative,
            "sha256": g2_public.sha256_file(path),
            "bytes": path.stat().st_size,
        }

    def _refresh_selection_receipt_and_claim(self, bundle: Path) -> None:
        receipt_paths = {
            "private/selection.json",
            "public/primary_assignment.json",
            "public/secondary_qa_assignment.json",
            "public/primary_annotation.html",
            "public/secondary_qa_annotation.html",
        }
        receipt = {
            "schema": "har_g2_public_selection_receipt",
            "schema_version": 1,
            "artifacts": [
                self._artifact(bundle, relative) for relative in sorted(receipt_paths)
            ],
            "training_authorized": False,
            "merger_training_justified": False,
        }
        self._write_json(bundle / "private" / "selection_receipt.json", receipt)
        artifacts = g2_public._selection_artifacts(bundle)
        claim = {
            "schema": "har_g2_public_selection_claim",
            "schema_version": 1,
            "output_path": str(bundle),
            "bundle_sha256": g2_public._selection_bundle_sha256(artifacts),
            "artifacts": artifacts,
            "bindings": {"fixture": "0" * 64},
            "training_authorized": False,
            "merger_training_justified": False,
        }
        claim_path = g2_public._selection_claim_path(bundle)
        self._write_json(claim_path, claim)
        complete = {
            "schema": "har_g2_public_selection_bundle_complete",
            "schema_version": 1,
            "claim_sha256": hashlib.sha256(claim_path.read_bytes()).hexdigest(),
            "bundle_sha256": claim["bundle_sha256"],
            "training_authorized": False,
            "merger_training_justified": False,
        }
        self._write_json(bundle / g2_public.SELECTION_COMPLETE_PATH, complete)

    def _fixture(self, root: Path) -> Path:
        bundle = root / "g2_public_v3"
        (bundle / "public").mkdir(parents=True)
        (bundle / "private" / "receipts").mkdir(parents=True)
        (bundle / "clips").mkdir()
        primary = self._assignment("primary", 80)
        secondary = self._assignment("secondary_qa", 32)
        self._write_json(bundle / "public" / "primary_assignment.json", primary)
        self._write_json(
            bundle / "public" / "secondary_qa_assignment.json", secondary
        )
        (bundle / "public" / "primary_annotation.html").write_text(
            "<!doctype html><title>Primary observation</title>\n"
        )
        (bundle / "public" / "secondary_qa_annotation.html").write_text(
            "<!doctype html><title>Independent observation</title>\n"
        )
        self._write_json(
            bundle / "private" / "selection.json",
            {
                "bindings": {"fixture": "0" * 64},
                "training_authorized": False,
                "merger_training_justified": False,
            },
        )
        for row in primary["rows"]:
            (bundle / "clips" / row["media_filename"]).write_bytes(
                ("fixture-" + row["review_id"]).encode()
            )
        media_manifest = {
            "schema": "har_g2_public_private_media_manifest",
            "schema_version": 1,
            "clip_recipe": {"name": "synthetic"},
            "sources": [{"source": index} for index in range(4)],
            "rows": [{"review_id": row["review_id"]} for row in primary["rows"]],
            "training_authorized": False,
            "merger_training_justified": False,
        }
        self._write_json(bundle / "private" / "media_manifest.json", media_manifest)
        receipt_paths = []
        for recording in g2_public.RECORDINGS:
            relative = f"private/receipts/sources/{recording}.json"
            self._write_json(bundle / relative, {"fixture": recording})
            receipt_paths.append(relative)
        for row in primary["rows"]:
            relative = f"private/receipts/clips/{row['review_id']}.json"
            self._write_json(bundle / relative, {"fixture": row["review_id"]})
            receipt_paths.append(relative)
        media_paths = [
            "private/media_manifest.json",
            *receipt_paths,
            *[f"clips/{row['media_filename']}" for row in primary["rows"]],
        ]
        self._write_json(
            bundle / "private" / "receipts" / "media_bundle.json",
            {
                "schema": "har_g2_public_media_bundle_receipt",
                "schema_version": 1,
                "artifacts": [
                    self._artifact(bundle, relative) for relative in media_paths
                ],
                "training_authorized": False,
                "merger_training_justified": False,
            },
        )
        self._refresh_selection_receipt_and_claim(bundle)
        return bundle

    def _generate(self, root: Path) -> tuple[Path, Path]:
        bundle = self._fixture(root)
        output = root / "g2_public_v3_annotation_ui_v2"
        annotation_ui.generate_annotation_ui(bundle, output)
        return bundle, output

    def test_generates_both_roles_counts_bindings_and_false_flags(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle, output = self._generate(Path(temporary))
            manifest = json.loads(
                (output / "annotation_ui_manifest.json").read_text()
            )
            self.assertEqual(
                set(path.name for path in output.iterdir()),
                set(annotation_ui.OUTPUT_FILES),
            )
            self.assertIn('"assignment_role":"primary"', (output / "primary_annotation.html").read_text())
            self.assertIn(
                '"assignment_role":"secondary_qa"',
                (output / "secondary_qa_annotation.html").read_text(),
            )
            self.assertEqual(
                (output / "primary_annotation.html").read_text().count(
                    '"media_filename":"clip_'
                ),
                80,
            )
            self.assertEqual(
                (output / "secondary_qa_annotation.html").read_text().count(
                    '"media_filename":"clip_'
                ),
                32,
            )
            self.assertEqual(
                manifest["source_bindings"]["selection_receipt"]["sha256"],
                g2_public.sha256_file(
                    bundle / "private" / "selection_receipt.json"
                ),
            )
            self.assertEqual(
                manifest["source_bindings"]["media_manifest"]["sha256"],
                g2_public.sha256_file(bundle / "private" / "media_manifest.json"),
            )
            self.assertIs(manifest["training_authorized"], False)
            self.assertIs(manifest["merger_training_justified"], False)
            self.assertEqual(
                json.loads((output / "complete").read_text())[
                    "training_authorized"
                ],
                False,
            )

    def test_html_interaction_accessibility_and_export_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            _, output = self._generate(Path(temporary))
            for name, expected_filename in (
                ("primary_annotation.html", "primary_observations.json"),
                (
                    "secondary_qa_annotation.html",
                    "secondary_qa_observations.json",
                ),
            ):
                html = (output / name).read_text()
                self.assertNotRegex(html, r"<select(?:\s|>)")
                self.assertEqual(html.count('id="annotatorId"'), 1)
                for phrase in (
                    "Usable means",
                    "Object A:",
                    "Object B:",
                    "No contact:",
                    "Touch only:",
                    "Grasped:",
                    "Released:",
                    "First contact:",
                    "Grasp boundary:",
                    "Release boundary:",
                    "Missingness:",
                    "Everything needed is clear",
                    "Adjust visibility details",
                    "Use current video time",
                    "Next incomplete",
                    "Save stays in this browser",
                    expected_filename,
                    'aria-live="polite"',
                    "<fieldset",
                    "<legend",
                    "localStorage",
                    'getElementById("download").disabled',
                    "validate(currentAnswer())",
                ):
                    self.assertIn(phrase, html)
                self.assertNotIn("\u2013", html)
                self.assertNotIn("\u2014", html)
            secondary = (output / "secondary_qa_annotation.html").read_text()
            self.assertIn("genuinely different person", secondary)
            self.assertIn("Do not consult primary results", secondary)

    def test_generated_javascript_parses_when_node_is_available(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node is not available")
        with tempfile.TemporaryDirectory() as temporary:
            _, output = self._generate(Path(temporary))
            for html_path in output.glob("*_annotation.html"):
                html = html_path.read_text()
                script = html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
                js_path = Path(temporary) / f"{html_path.stem}.js"
                js_path.write_text(script)
                completed = subprocess.run(
                    [node, "--check", str(js_path)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_browser_storage_is_assignment_bound_and_write_failure_is_guarded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle, output = self._generate(Path(temporary))
            html = (output / "primary_annotation.html").read_text()
            assignment_sha256 = g2_public.sha256_file(
                bundle / "public" / "primary_assignment.json"
            )
            self.assertIn(f'const assignmentIdentity="{assignment_sha256}";', html)
            self.assertIn(
                'assignment.assignment_role+"_"+assignmentIdentity', html
            )
            self.assertIn(
                "assignment_identity:assignmentIdentity,annotator_id:persistentId,answers",
                html,
            )
            self.assertIn("try{\n   localStorage.setItem(", html)
            self.assertIn(
                "Your current work remains available for this session and can still be downloaded.",
                html,
            )
            self.assertLess(
                html.index("localStorage.setItem("),
                html.index("updateProgress();", html.index("localStorage.setItem(")),
            )

    def test_restore_rejects_identity_mismatch_and_malformed_answers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            _, output = self._generate(Path(temporary))
            html = (output / "primary_annotation.html").read_text()
            self.assertIn(
                "restored.assignment_identity===assignmentIdentity", html
            )
            self.assertIn(
                "if(!value||typeof value!==\"object\"||Array.isArray(value))return null;",
                html,
            )
            self.assertIn(
                "Object.prototype.hasOwnProperty.call(value,row.review_id)", html
            )
            self.assertIn(
                'typeof value[name]!=="number"||!Number.isFinite(value[name])',
                html,
            )
            self.assertIn(
                'persistentId=typeof restored.annotator_id==="string"?restored.annotator_id:"";',
                html,
            )
            self.assertIn("answers=restoredAnswers(restored.answers);", html)

    def test_tamper_extra_field_and_public_leakage_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self._fixture(root)
            assignment_path = bundle / "public" / "primary_assignment.json"
            assignment = json.loads(assignment_path.read_text())
            assignment["rows"][0]["private_note"] = "hidden"
            self._write_json(assignment_path, assignment)
            self._refresh_selection_receipt_and_claim(bundle)
            with self.assertRaisesRegex(g2_public.G2PublicError, "key drift"):
                annotation_ui.generate_annotation_ui(bundle, root / "out")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self._fixture(root)
            assignment_path = bundle / "public" / "primary_assignment.json"
            assignment = json.loads(assignment_path.read_text())
            assignment["instructions"] = "screwdriver"
            self._write_json(assignment_path, assignment)
            self._refresh_selection_receipt_and_claim(bundle)
            with self.assertRaisesRegex(g2_public.G2PublicError, "leaked"):
                annotation_ui.generate_annotation_ui(bundle, root / "out")

    def test_receipt_or_media_tamper_is_rejected_before_output_claim(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self._fixture(root)
            clip = next((bundle / "clips").iterdir())
            clip.write_bytes(b"tampered")
            output = root / "out"
            with self.assertRaisesRegex(g2_public.G2PublicError, "receipt replay"):
                annotation_ui.generate_annotation_ui(bundle, output)
            self.assertFalse(output.exists())

    def test_absent_output_write_once_and_complete_is_last(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self._fixture(root)
            output = root / "g2_public_v3_annotation_ui_v2"
            calls = []
            original = annotation_ui._write_exclusive

            def recording_write(path, payload):
                calls.append(path.name)
                return original(path, payload)

            with mock.patch.object(
                annotation_ui, "_write_exclusive", side_effect=recording_write
            ):
                annotation_ui.generate_annotation_ui(bundle, output)
            self.assertEqual(calls[-1], "complete")
            with self.assertRaisesRegex(g2_public.G2PublicError, "already exists"):
                annotation_ui.generate_annotation_ui(bundle, output)

    def test_failed_write_remains_inspectable_and_retry_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self._fixture(root)
            output = root / "g2_public_v3_annotation_ui_v2"
            original = annotation_ui._write_exclusive

            def fail_manifest(path, payload):
                if path.name == "annotation_ui_manifest.json":
                    raise OSError("synthetic failure")
                return original(path, payload)

            with mock.patch.object(
                annotation_ui, "_write_exclusive", side_effect=fail_manifest
            ):
                with self.assertRaisesRegex(OSError, "synthetic failure"):
                    annotation_ui.generate_annotation_ui(bundle, output)
            self.assertTrue((output / "primary_annotation.html").is_file())
            self.assertFalse((output / "complete").exists())
            with self.assertRaisesRegex(g2_public.G2PublicError, "already exists"):
                annotation_ui.generate_annotation_ui(bundle, output)

    def test_every_public_output_passes_leakage_guard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            _, output = self._generate(Path(temporary))
            for path in output.iterdir():
                g2_public.assert_no_public_leakage_bytes(path.name, path.read_bytes())
                payload = path.read_bytes().lower()
                for field in (b'"class_id"', b'"recording"', b'"csv_row"'):
                    self.assertNotIn(field, payload)


if __name__ == "__main__":
    unittest.main()
