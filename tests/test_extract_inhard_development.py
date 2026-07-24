import csv
import importlib.util
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zlib


SCRIPT = Path(__file__).parents[1] / "scripts" / "extract_inhard_development.py"
SPEC = importlib.util.spec_from_file_location("extract_inhard_development", SCRIPT)
extract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extract)


def crc(content):
    return f"{zlib.crc32(content) & 0xFFFFFFFF:08X}"


def record(path, content=b"x", attributes="A"):
    return {
        "path": path,
        "size": len(content),
        "crc": crc(content),
        "attributes": attributes,
        "is_dir": False,
        "content": content,
    }


def fixture_records():
    records = [record(extract.SPECS_PATH, b"specs")]
    for subject in extract.ALLOWED_SUBJECTS:
        stem = f"{subject}_R01"
        records.extend(
            [
                record(f"Online/RGB/{stem}.mp4", f"rgb-{stem}".encode()),
                record(f"Online/Skeleton/{stem}.bvh", f"bvh-{stem}".encode()),
                record(f"Online/Labels/{stem}.anvil", f"anvil-{stem}".encode()),
            ]
        )
    return records


def slt(records):
    lines = ["Path = archive.7z", "Type = 7z", "", "----------"]
    for item in records:
        lines.extend(
            [
                f"Path = {item['path']}",
                f"Size = {item['size']}",
                f"CRC = {item['crc']}",
                f"Attributes = {item['attributes']}",
                "",
            ]
        )
    return "\n".join(lines)


def csv_bytes(recordings=None):
    recordings = recordings or {f"{subject}_R01" for subject in extract.ALLOWED_SUBJECTS}
    output = io.StringIO(newline="")
    fields = ["File", "Subject", "Meta_action_class_number", "Meta_action_label"]
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for recording in sorted(recordings):
        writer.writerow(
            {
                "File": recording,
                "Subject": recording[:3],
                "Meta_action_class_number": "4",
                "Meta_action_label": "Take screwdriver",
            }
        )
    writer.writerow(
        {
            "File": "P15_R01",
            "Subject": "P15",
            "Meta_action_class_number": "4",
            "Meta_action_label": "Take screwdriver",
        }
    )
    return output.getvalue().encode()


def try_lock(output, queue):
    try:
        with extract.ProcessLock(Path(output)):
            queue.put("acquired")
    except extract.ExtractionError:
        queue.put("blocked")


class ListingTests(unittest.TestCase):
    def test_exact_selection_and_modality_alignment(self):
        records = fixture_records()
        records.append(record("Online/RGB/P15_R01.mp4"))
        selected, stems = extract.select_files(records)
        self.assertEqual(len(selected), 31)
        self.assertEqual(stems, {f"{subject}_R01" for subject in extract.ALLOWED_SUBJECTS})
        self.assertFalse(any("P15" in item["path"] for item in selected))
        broken = [item for item in records if item["path"] != "Online/Skeleton/P01_R01.bvh"]
        with self.assertRaisesRegex(extract.ExtractionError, "do not align"):
            extract.select_files(broken)

    def test_every_forbidden_subject_is_excluded(self):
        records = fixture_records()
        for subject in extract.FORBIDDEN_SUBJECTS:
            records.extend(
                [
                    record(f"Online/RGB/{subject}_R01.mp4"),
                    record(f"Online/Skeleton/{subject}_R01.bvh"),
                    record(f"Online/Labels/{subject}_R01.anvil"),
                ]
            )
        selected, _ = extract.select_files(records)
        for subject in extract.FORBIDDEN_SUBJECTS:
            self.assertFalse(any(subject in item["path"] for item in selected))

    def test_rejects_unsafe_duplicate_and_malformed_listings(self):
        base = record("Online/RGB/P01_R01.mp4")
        mutations = {
            "traversal": slt([{**base, "path": "../bad"}]),
            "absolute": slt([{**base, "path": "/bad"}]),
            "drive": slt([{**base, "path": "C:/bad"}]),
            "backslash": slt([{**base, "path": r"Online\\bad"}]),
            "duplicate path": slt([base, base]),
            "malformed": slt([base]).replace("Size = ", "Size: "),
            "duplicate field": slt([base]).replace(
                f"CRC = {base['crc']}", f"CRC = {base['crc']}\nCRC = {base['crc']}"
            ),
            "noncanonical size": slt([base]).replace("Size = 1", "Size = +1"),
        }
        for label, text in mutations.items():
            with self.subTest(label=label), self.assertRaises(extract.ExtractionError):
                extract.parse_slt(text)

    def test_rejects_symlink_like_listing_record(self):
        item = record("Online/RGB/P01_R01.mp4")
        listing = slt([item]).replace(
            "Attributes = A", "Symbolic Link = target\nAttributes = A"
        )
        with self.assertRaisesRegex(extract.ExtractionError, "unsupported archive entry"):
            extract.parse_slt(listing)


class CsvTests(unittest.TestCase):
    def test_filters_subjects_and_counts_targets(self):
        recordings = {f"{subject}_R01" for subject in extract.ALLOWED_SUBJECTS}
        text, rows, counts = extract.filter_csv(csv_bytes(recordings), recordings)
        self.assertEqual(rows, 10)
        self.assertNotIn("P15", text)
        self.assertEqual(counts["4"]["total"], 10)
        self.assertEqual(counts["4"]["by_role"], {"fit": 8, "calibration": 2})
        self.assertEqual(counts["4"]["by_subject"]["P01"], 1)
        self.assertEqual(counts["4"]["by_recording"]["P14_R01"], 1)

    def test_rejects_wrong_subject_recording_and_unselected_recording(self):
        recordings = {f"{subject}_R01" for subject in extract.ALLOWED_SUBJECTS}
        data = csv_bytes(recordings).decode()
        with self.assertRaisesRegex(extract.ExtractionError, "prefix"):
            extract.filter_csv(data.replace("P01_R01,P01", "P03_R01,P01").encode(), recordings)
        with self.assertRaisesRegex(extract.ExtractionError, "unselected"):
            extract.filter_csv(data.replace("P01_R01,P01", "P01_R99,P01").encode(), recordings)

    def test_counts_and_validates_all_four_target_actions(self):
        recordings = {f"{subject}_R01" for subject in extract.ALLOWED_SUBJECTS}
        output = io.StringIO(newline="")
        fields = ["File", "Subject", "Meta_action_class_number", "Meta_action_label"]
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        actions = list(extract.TARGET_ACTIONS.items())
        for index, recording in enumerate(sorted(recordings)):
            number, label = actions[index % len(actions)]
            writer.writerow(
                {
                    "File": recording,
                    "Subject": recording[:3],
                    "Meta_action_class_number": number,
                    "Meta_action_label": label,
                }
            )
        _, _, counts = extract.filter_csv(output.getvalue().encode(), recordings)
        self.assertEqual(set(counts), {"4", "5", "10", "11"})
        self.assertEqual(
            {number: counts[number]["total"] for number in counts},
            {"4": 3, "5": 3, "10": 2, "11": 2},
        )
        bad = output.getvalue().replace("Put down screwdriver", "wrong", 1)
        with self.assertRaisesRegex(extract.ExtractionError, "label mismatch"):
            extract.filter_csv(bad.encode(), recordings)


class StagingTests(unittest.TestCase):
    def test_exact_size_and_crc_verification(self):
        item = record("Online/RGB/P01_R01.mp4", b"right")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "file"
            path.write_bytes(b"right")
            extract.verify_regular_file(path, item)
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(extract.ExtractionError, "CRC"):
                extract.verify_regular_file(path, item)
            path.write_bytes(b"x")
            with self.assertRaisesRegex(extract.ExtractionError, "size"):
                extract.verify_regular_file(path, item)

    def test_unexpected_path_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            (stage / extract.MARKER_NAME).write_bytes(extract.MARKER_CONTENT)
            (stage / "surprise").write_text("no")
            with self.assertRaisesRegex(extract.ExtractionError, "unexpected"):
                extract.inspect_staging(stage, fixture_records())

    def test_missing_selected_path_rejected_after_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            (stage / extract.MARKER_NAME).write_bytes(extract.MARKER_CONTENT)
            with self.assertRaisesRegex(extract.ExtractionError, "missing selected"):
                extract.inspect_staging(
                    stage, fixture_records(), require_all_selected=True
                )

    def test_ownership_marker_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary) / "out.partial"
            self.assertFalse(extract.prepare_staging(stage))
            self.assertTrue(extract.prepare_staging(stage))
            (stage / extract.MARKER_NAME).write_text("wrong")
            with self.assertRaisesRegex(extract.ExtractionError, "ownership"):
                extract.prepare_staging(stage)

    def test_rejects_staging_and_marker_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            external = root / "external"
            external.mkdir()
            (external / extract.MARKER_NAME).write_bytes(extract.MARKER_CONTENT)
            stage_link = root / "stage.partial"
            stage_link.symlink_to(external, target_is_directory=True)
            with self.assertRaisesRegex(extract.ExtractionError, "owned directory"):
                extract.prepare_staging(stage_link)
            stage_link.unlink()

            stage_link.mkdir()
            (stage_link / extract.MARKER_NAME).symlink_to(external / extract.MARKER_NAME)
            with self.assertRaisesRegex(extract.ExtractionError, "ownership marker"):
                extract.prepare_staging(stage_link)

    def test_resume_rejects_corrupt_preexisting_archive_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary) / "out.partial"
            extract.prepare_staging(stage)
            item = fixture_records()[1]
            path = stage / item["path"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"corrupt")
            with self.assertRaises(extract.ExtractionError):
                extract.inspect_staging(stage, fixture_records())
            self.assertEqual(path.read_bytes(), b"corrupt")


class LockAndRunTests(unittest.TestCase):
    @staticmethod
    def popen_result(data=None, returncode=0):
        process = mock.Mock()
        process.stdout = io.BytesIO(data if data is not None else csv_bytes())
        process.wait.return_value = returncode
        return process

    def test_existing_final_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "development"
            output.mkdir()
            with self.assertRaisesRegex(extract.ExtractionError, "overwrite"):
                extract.run_extraction(Path("archive"), Path("listing"), Path("7z"), output)

    def test_lock_contention_does_not_modify_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "development"
            sentinel = Path(temporary) / "sentinel"
            sentinel.write_text("unchanged")
            context = multiprocessing.get_context("fork")
            queue = context.Queue()
            with extract.ProcessLock(output):
                process = context.Process(target=try_lock, args=(output, queue))
                process.start()
                process.join(5)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(queue.get(timeout=1), "blocked")
            self.assertEqual(sentinel.read_text(), "unchanged")
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + ".partial").exists())

    def test_atomic_complete_promotion_with_mocked_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "development"
            listing = root / "listing.slt"
            archive = root / "archive.001"
            records = fixture_records()
            listing.write_text(slt(records))
            archive.write_bytes(b"fixture")

            def fake_run(command, **kwargs):
                stage_arg = next(value for value in command if value.startswith("-o"))
                stage = Path(stage_arg[2:])
                for item in records:
                    path = stage / item["path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(item["content"])
                return mock.Mock(returncode=0)

            process = self.popen_result()
            with (
                mock.patch.object(extract.subprocess, "run", side_effect=fake_run) as run,
                mock.patch.object(extract.subprocess, "Popen", return_value=process) as popen,
                mock.patch.object(extract, "utc_now", side_effect=["start", "finish"]),
            ):
                manifest = extract.run_extraction(archive, listing, Path("/fixture/7z"), output)

            run.assert_called_once()
            extraction_command = run.call_args_list[0].args[0]
            self.assertIn("-spd", extraction_command)
            self.assertIn("-aos", extraction_command)
            self.assertTrue(any(value.startswith("-i@") for value in extraction_command))
            popen.assert_called_once()
            self.assertIn("-so", popen.call_args.args[0])
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["created_at"], "start")
            self.assertEqual(manifest["completed_at"], "finish")
            self.assertTrue(output.is_dir())
            self.assertFalse(output.with_name("development.partial").exists())
            saved = json.loads((output / extract.MANIFEST_NAME).read_text())
            self.assertEqual(saved["filtered_csv_row_count"], 10)
            self.assertFalse(any(path.name.endswith(".partial") for path in output.rglob("*")))
            self.assertFalse(
                any(subject in path.name for path in output.rglob("*") for subject in extract.FORBIDDEN_SUBJECTS)
            )

    def test_mocked_resume_promotes_and_corrupt_selected_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "development"
            stage = root / "development.partial"
            listing = root / "listing.slt"
            archive = root / "archive.001"
            records = fixture_records()
            existing = records[1]
            listing.write_text(slt(records))
            archive.write_bytes(b"fixture")
            extract.prepare_staging(stage)
            existing_path = stage / existing["path"]
            existing_path.parent.mkdir(parents=True)
            existing_path.write_bytes(existing["content"])

            def fake_run(command, **kwargs):
                stage_arg = next(value for value in command if value.startswith("-o"))
                extraction_stage = Path(stage_arg[2:])
                self.assertEqual(existing_path.read_bytes(), existing["content"])
                for item in records:
                    path = extraction_stage / item["path"]
                    if not path.exists():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(item["content"])
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(extract.subprocess, "run", side_effect=fake_run) as run,
                mock.patch.object(
                    extract.subprocess, "Popen", return_value=self.popen_result()
                ) as popen,
            ):
                manifest = extract.run_extraction(
                    archive, listing, Path("/fixture/7z"), output
                )

            self.assertTrue(manifest["resumed"])
            run.assert_called_once()
            popen.assert_called_once()
            self.assertTrue(output.is_dir())
            self.assertFalse(stage.exists())

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "development"
            stage = root / "development.partial"
            listing = root / "listing.slt"
            archive = root / "archive.001"
            records = fixture_records()
            listing.write_text(slt(records))
            archive.write_bytes(b"fixture")
            extract.prepare_staging(stage)
            corrupt_path = stage / records[1]["path"]
            corrupt_path.parent.mkdir(parents=True)
            corrupt_path.write_bytes(b"corrupt")

            with mock.patch.object(extract.subprocess, "run") as run:
                with self.assertRaises(extract.ExtractionError):
                    extract.run_extraction(
                        archive, listing, Path("/fixture/7z"), output
                    )

            run.assert_not_called()
            self.assertEqual(corrupt_path.read_bytes(), b"corrupt")
            self.assertFalse(output.exists())

    def test_nonzero_csv_stream_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "InHARD.csv"
            recordings = {f"{subject}_R01" for subject in extract.ALLOWED_SUBJECTS}
            process = self.popen_result(returncode=2)
            with mock.patch.object(extract.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(extract.ExtractionError, "status 2"):
                    extract.stream_filter_csv(["7z", "x", "-so"], destination, recordings)
            process.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
