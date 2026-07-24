import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_inhard_development.py"
SPEC = importlib.util.spec_from_file_location("audit_inhard_development", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


FIELDS = [
    "Action_end_bvh_frame",
    "Action_end_rgb_frame",
    "Action_end_rgb_sec",
    "Action_label",
    "Action_start_bvh_frame",
    "Action_start_rgb_frame",
    "Action_start_rgb_sec",
    "Duration_sec",
    "File",
    "Meta_action_class_number",
    "Meta_action_label",
    "Operation",
    "Recurrence",
    "Subject",
]


def recordings():
    return [f"P01_R{index:02d}" for index in range(1, 24)] + [
        "P13_R01",
        "P13_R02",
    ]


def manifest():
    counts = {}
    recording_counts = {recording: 1 for recording in recordings()}
    for number, label in audit.TARGET_ACTIONS.items():
        counts[str(number)] = {
            "label": label,
            "total": 25,
            "by_role": {"calibration": 2, "fit": 23},
            "by_subject": {"P01": 23, "P13": 2},
            "by_recording": recording_counts,
        }
    return {
        "status": "complete",
        "filtered_csv_row_count": 100,
        "subjects": {
            "fit": list(audit.FIT_SUBJECTS),
            "calibration": list(audit.CALIBRATION_SUBJECTS),
            "sealed_excluded": list(audit.SEALED_SUBJECTS),
            "closed_excluded": list(audit.CLOSED_SUBJECTS),
        },
        "target_action_counts": counts,
    }


def rows_for(recording):
    rows = []
    for index, (number, label) in enumerate(audit.TARGET_ACTIONS.items()):
        start = index * 0.2
        end = start + 0.1
        rows.append(
            {
                "Action_end_bvh_frame": str(round(end * 10)),
                "Action_end_rgb_frame": str(round(end * 30)),
                "Action_end_rgb_sec": str(end),
                "Action_label": f"[OP010] action {number}",
                "Action_start_bvh_frame": str(round(start * 10)),
                "Action_start_rgb_frame": str(round(start * 30)),
                "Action_start_rgb_sec": str(start),
                "Duration_sec": str(end - start),
                "File": recording,
                "Meta_action_class_number": str(number),
                "Meta_action_label": label,
                "Operation": "OP010",
                "Recurrence": "R01",
                "Subject": recording[:3],
            }
        )
    return rows


def bvh_text(rows=10, declared=None, channels=2, value="0"):
    declared = rows if declared is None else declared
    motion = " ".join([value] * channels)
    return (
        "HIERARCHY\nROOT Hips\n{\n"
        f"  CHANNELS {channels} Xposition Yposition\n"
        "}\nMOTION\n"
        f"Frames: {declared}\nFrame Time: 0.1\n"
        + "\n".join([motion] * rows)
        + "\n"
    )


def anvil_bytes(rows, timing_difference=False):
    root = ET.Element("annotation")
    body = ET.SubElement(root, "body")
    for name in ("Action Label", "Meta-Action Label"):
        track = ET.SubElement(body, "track", name=name)
        for index, row in enumerate(rows):
            start = float(row["Action_start_rgb_sec"])
            end = float(row["Action_end_rgb_sec"])
            if timing_difference and name == "Meta-Action Label" and index == 0:
                start += 0.01
            element = ET.SubElement(
                track, "el", index=str(index), start=str(start), end=str(end)
            )
            attribute = ET.SubElement(element, "attribute", name="type")
            if name == "Action Label":
                attribute.text = row["Action_label"]
            else:
                attribute.text = (
                    f"[{row['Meta_action_class_number']}] {row['Meta_action_label']}"
                )
    return ET.tostring(root, encoding="utf-16", xml_declaration=True)


def make_fixture(root, timing_difference=False):
    for directory in ("Online/RGB", "Online/Skeleton", "Online/Labels"):
        (root / directory).mkdir(parents=True)
    (root / "extraction_manifest.json").write_text(
        json.dumps(manifest()), encoding="utf-8"
    )
    all_rows = []
    for recording in recordings():
        rows = rows_for(recording)
        all_rows.extend(rows)
        (root / "Online/RGB" / f"{recording}.mp4").write_bytes(b"not opened")
        (root / "Online/Skeleton" / f"{recording}.bvh").write_text(
            bvh_text(), encoding="utf-8"
        )
        (root / "Online/Labels" / f"{recording}.anvil").write_bytes(
            anvil_bytes(rows, timing_difference=timing_difference)
        )
    with (root / "Online/InHARD.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)


def rewrite_csv(root, mutate):
    path = root / "Online/InHARD.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mutate(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class AuditTests(unittest.TestCase):
    def test_happy_path_two_roles_all_targets_and_timing_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root, timing_difference=True)
            output = root / "analysis" / "readiness.json"
            with mock.patch.object(Path, "open", autospec=True, wraps=Path.open) as opened:
                report = audit.run_audit(root, output)
            self.assertEqual(report["status"], "ready")
            self.assertFalse(report["protected_media"]["opened"])
            self.assertEqual(report["recording_count"], 25)
            self.assertEqual(set(report["target_actions"]), {"4", "5", "10", "11"})
            self.assertEqual(report["target_actions"]["4"]["by_role"], {
                "calibration": 2, "fit": 23
            })
            self.assertEqual(
                len(report["anvil_action_meta_timing_differences"]), 25
            )
            self.assertTrue(output.is_file())
            self.assertFalse(output.with_name(output.name + ".partial").exists())
            mp4_paths = [
                call.args[0] for call in opened.call_args_list
                if isinstance(call.args[0], Path) and call.args[0].suffix == ".mp4"
            ]
            self.assertEqual(mp4_paths, [])

    def test_manifest_and_forbidden_subject_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            data = manifest()
            data["subjects"]["sealed_excluded"] = ["P16", "P15"]
            (root / "extraction_manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(audit.AuditError, "subject lists"):
                audit.build_audit(root)
            data = manifest()
            (root / "extraction_manifest.json").write_text(json.dumps(data))
            for modality, suffix in (
                ("RGB", ".mp4"), ("Skeleton", ".bvh"), ("Labels", ".anvil")
            ):
                old = root / "Online" / modality / f"P01_R01{suffix}"
                old.rename(root / "Online" / modality / f"P15_R01{suffix}")
            with self.assertRaisesRegex(audit.AuditError, "forbidden"):
                audit.build_audit(root)

    def test_modality_misalignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            (root / "Online/Labels/P01_R01.anvil").rename(
                root / "Online/Labels/P01_R99.anvil"
            )
            with self.assertRaisesRegex(audit.AuditError, "do not align"):
                audit.build_audit(root)

    def test_bvh_frame_channel_numeric_and_bounds_failures(self):
        cases = {
            "frame count": (bvh_text(rows=9, declared=10), "declares"),
            "zero frames": (bvh_text(rows=0, declared=0), "at least one frame"),
            "channel count": (bvh_text(channels=2).replace("0 0\n", "0\n", 1), "fields"),
            "nonnumeric": (bvh_text(value="bad"), "not numeric"),
            "nonfinite": (bvh_text(value="nan"), "not finite"),
        }
        for name, (content, message) in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                make_fixture(root)
                (root / "Online/Skeleton/P01_R01.bvh").write_text(content)
                with self.assertRaisesRegex(audit.AuditError, message):
                    audit.build_audit(root)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            rewrite_csv(
                root, lambda rows: rows[0].update(Action_end_bvh_frame="10")
            )
            with self.assertRaisesRegex(audit.AuditError, "BVH frame bounds"):
                audit.build_audit(root)

    def test_bvh_allows_metadata_separators_but_rejects_blank_motion_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "recording.bvh"
            content = bvh_text().replace(
                "MOTION\nFrames: 10\n",
                "MOTION\n \n\t\nFrames: 10\n \n\t\n",
            )
            path.write_text(content)
            self.assertEqual(audit.parse_bvh(path)["declared_frames"], 10)

            path.write_text(content.replace("0 0\n", "0 0\n \n", 1))
            with self.assertRaisesRegex(audit.AuditError, "empty motion row"):
                audit.parse_bvh(path)

    def test_anvil_count_label_index_failures_and_timing_difference(self):
        mutations = {
            "count": lambda root: ET.parse(
                root / "Online/Labels/P01_R01.anvil"
            ).getroot(),
            "label": None,
            "index": None,
        }
        for name in mutations:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                make_fixture(root)
                path = root / "Online/Labels/P01_R01.anvil"
                tree = ET.parse(path)
                xml_root = tree.getroot()
                tracks = xml_root.findall(".//track")
                if name == "count":
                    tracks[0].remove(tracks[0].findall("el")[-1])
                elif name == "label":
                    tracks[1].find("el/attribute").text = "[4] wrong"
                else:
                    tracks[0].findall("el")[1].set("index", "7")
                tree.write(path, encoding="utf-16", xml_declaration=True)
                with self.assertRaises(audit.AuditError):
                    audit.build_audit(root)

    def test_non_utf16_anvil_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            path = root / "Online/Labels/P01_R01.anvil"
            path.write_text("<annotation/>", encoding="utf-8")
            with self.assertRaisesRegex(audit.AuditError, "not UTF-16"):
                audit.build_audit(root)

    def test_manifest_target_breakdown_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            data = manifest()
            data["target_action_counts"]["4"]["by_recording"]["P01_R01"] = 2
            (root / "extraction_manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(audit.AuditError, "target count drift"):
                audit.build_audit(root)

    def test_manifest_filtered_csv_row_count_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            data = manifest()
            data["filtered_csv_row_count"] = 99
            (root / "extraction_manifest.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(audit.AuditError, "CSV row count drift"):
                audit.build_audit(root)

    def test_atomic_output_failure_does_not_promote_or_leave_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            output = root / "readiness.json"
            output.write_text("previous")
            partial = output.with_name(output.name + ".partial")
            with mock.patch.object(os, "replace", side_effect=OSError("failure")):
                with self.assertRaises(OSError):
                    audit.run_audit(root, output)
            self.assertEqual(output.read_text(), "previous")
            self.assertFalse(partial.exists())

    def test_existing_partial_file_and_symlink_fail_closed(self):
        for kind in ("file", "symlink"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                make_fixture(root)
                output = root / "readiness.json"
                output.write_text("previous")
                partial = output.with_name(output.name + ".partial")
                target = root / "partial-target"
                target.write_text("untouched")
                if kind == "file":
                    partial.write_text("existing")
                else:
                    partial.symlink_to(target)
                with self.assertRaises(FileExistsError):
                    audit.run_audit(root, output)
                self.assertEqual(output.read_text(), "previous")
                self.assertEqual(target.read_text(), "untouched")
                if kind == "file":
                    self.assertEqual(partial.read_text(), "existing")
                else:
                    self.assertTrue(partial.is_symlink())
                    self.assertEqual(partial.resolve(), target)

    def test_csv_surplus_fields_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            path = root / "Online/InHARD.csv"
            lines = path.read_text().splitlines()
            lines[1] += ",surplus"
            path.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(audit.AuditError, "missing or surplus"):
                audit.build_audit(root)

    def test_csv_duration_and_frame_agreement_failures(self):
        changes = (
            (0, "Duration_sec", "1", "duration"),
            (1, "Action_start_bvh_frame", "0", "BVH start"),
            (1, "Action_start_rgb_frame", "0", "RGB start"),
        )
        for index, field, value, message in changes:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                make_fixture(root)
                rewrite_csv(
                    root,
                    lambda rows, i=index, f=field, v=value: rows[i].update({f: v}),
                )
                with self.assertRaisesRegex(audit.AuditError, message):
                    audit.build_audit(root)

    def test_csv_duration_tolerance_accepts_float32_tail_but_remains_strict(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "InHARD.csv"
            row = rows_for("P01_R01")[0]

            def write_duration(value):
                row["Duration_sec"] = value
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(
                        handle, fieldnames=FIELDS, lineterminator="\n"
                    )
                    writer.writeheader()
                    writer.writerow(row)

            bvh = {
                "P01_R01": {
                    "declared_frames": 10,
                    "frame_time_seconds": 0.1,
                }
            }
            write_duration("0.10003")
            grouped, row_count = audit.read_csv(path, {"P01_R01"}, bvh)
            self.assertEqual(row_count, 1)
            self.assertEqual(len(grouped["P01_R01"]), 1)

            write_duration("0.100051")
            with self.assertRaisesRegex(audit.AuditError, "duration"):
                audit.read_csv(path, {"P01_R01"}, bvh)

    def test_csv_rgb_frames_use_official_30000_over_1001_fps_cadence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "InHARD.csv"
            seconds = 10_000 / (30_000 / 1_001)
            bvh_frame = round(seconds / 0.1)
            row = rows_for("P01_R01")[0]
            row.update(
                Action_start_bvh_frame=str(bvh_frame),
                Action_end_bvh_frame=str(bvh_frame),
                Action_start_rgb_frame="10000",
                Action_end_rgb_frame="10000",
                Action_start_rgb_sec=str(seconds),
                Action_end_rgb_sec=str(seconds),
                Duration_sec="0",
            )

            def write_row():
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(
                        handle, fieldnames=FIELDS, lineterminator="\n"
                    )
                    writer.writeheader()
                    writer.writerow(row)

            write_row()
            bvh = {
                "P01_R01": {
                    "declared_frames": bvh_frame + 1,
                    "frame_time_seconds": 0.1,
                }
            }
            grouped, row_count = audit.read_csv(path, {"P01_R01"}, bvh)
            self.assertEqual(row_count, 1)
            self.assertEqual(len(grouped["P01_R01"]), 1)

            row["Action_start_rgb_frame"] = "10002"
            row["Action_end_rgb_frame"] = "10002"
            write_row()
            with self.assertRaisesRegex(audit.AuditError, "RGB start"):
                audit.read_csv(path, {"P01_R01"}, bvh)


if __name__ == "__main__":
    unittest.main()
