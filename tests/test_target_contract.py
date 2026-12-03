import csv
import json
import tempfile
import unittest
from pathlib import Path

from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)
from har.target_contract import (
    TARGET_CLASSES,
    build_target_contract,
    canonical_json,
    write_target_contract,
)


class TargetContractTests(unittest.TestCase):
    def _write_fixture(self, root: Path) -> tuple[Path, Path, dict]:
        data = root / "prepared"
        data.mkdir()
        data_root = root / "source"
        online = data_root / "Online"
        online.mkdir(parents=True)
        classes = [
            {"id": class_id, "meta_num": class_id + 2, "label": label}
            for class_id, label in TARGET_CLASSES.items()
        ]
        classes.extend(
            {"id": class_id, "meta_num": class_id + 20, "label": f"other {class_id}"}
            for class_id in range(14)
            if class_id not in TARGET_CLASSES and class_id != 13
        )
        classes.append({"id": 13, "meta_num": -1, "label": "background"})
        (data / "classes.json").write_text(json.dumps(sorted(classes, key=lambda row: row["id"])))
        rows = []
        train = []
        cursor = 0
        targets = {
            "P01": (2, 8),
            "P03": (3, 9),
            "P13": (2, 3, 8, 9),
            "P15": (2, 8),
            "P16": (3, 9),
        }
        for subject in sorted(FIT_SUBJECTS | CALIBRATION_SUBJECTS | SELECTION_SUBJECTS):
            recording = f"{subject}_R01"
            segments = []
            for class_id in targets.get(subject, ()):
                csv_row = len(rows)
                meta_num = class_id + 2
                rows.append(
                    {
                        "File": recording,
                        "Subject": subject,
                        "Action_label": f"[OP010] source {class_id}",
                        "Meta_action_class_number": str(meta_num),
                        "Meta_action_label": TARGET_CLASSES[class_id],
                    }
                )
                segments.append(
                    {"class_id": class_id, "csv_row": csv_row, "label": TARGET_CLASSES[class_id]}
                )
            train.append(
                {"recording": recording, "start": cursor, "stop": cursor + 1, "segments": segments}
            )
            cursor += 1
        val = []
        for subject in sorted(FINAL_SUBJECTS):
            val.append({"recording": f"{subject}_R01", "start": len(val), "stop": len(val) + 1, "segments": []})
        (data / "sequence_index.json").write_text(json.dumps({"splits": {"train": train, "val": val}}))
        with (online / "InHARD.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "File", "Subject", "Action_label", "Meta_action_class_number", "Meta_action_label",
            ])
            writer.writeheader()
            writer.writerows(rows)
        expected = {
            "take": {"fit": 2, "selection": 2},
            "put_down": {"fit": 2, "selection": 2},
        }
        return data, data_root, expected

    def test_builds_a_deterministic_development_only_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, data_root, expected = self._write_fixture(Path(tmp))
            report = build_target_contract(
                data, data_root, expected_pair_segments=expected, command=["test"]
            )
            self.assertTrue(report["gate"]["passed"])
            self.assertEqual(
                report["gate"]["observed_pair_segments"],
                {"take": {"fit": 2, "calibration": 2, "selection": 2}, "put_down": {"fit": 2, "calibration": 2, "selection": 2}},
            )
            self.assertEqual(report["support"]["by_class"]["2"]["by_role"]["fit"]["segments"], 1)
            self.assertEqual(report["support"]["by_subject"]["P15"]["role"], "selection")
            self.assertEqual(report["support"]["by_recording"]["P16_R01"]["classes"], {"3": 1, "9": 1})
            self.assertFalse(report["scope"]["protected_final_arrays_opened"])
            self.assertFalse(report["scope"]["protected_final_media_opened"])
            self.assertFalse(report["scope"]["pickle_opened"])
            self.assertEqual(canonical_json(report), canonical_json(json.loads(canonical_json(report))))
            out = Path(tmp) / "contract.json"
            write_target_contract(report, out)
            self.assertEqual(json.loads(out.read_text())["gate"]["decision"], "pass_freeze_four_coarse_target_classes")

    def test_registered_total_drift_stops_the_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, data_root, _ = self._write_fixture(Path(tmp))
            report = build_target_contract(data, data_root)
        self.assertFalse(report["gate"]["passed"])
        self.assertEqual(report["gate"]["decision"], "stop_do_not_run_target_benchmarks")
        self.assertIn("take", report["gate"]["pair_mismatches"])

    def test_source_label_linkage_drift_stops_the_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, data_root, expected = self._write_fixture(Path(tmp))
            source = data_root / "Online" / "InHARD.csv"
            with source.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["Meta_action_label"] = "wrong label"
            with source.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            report = build_target_contract(
                data, data_root, expected_pair_segments=expected
            )
        self.assertFalse(report["gate"]["passed"])
        self.assertFalse(report["gate"]["checks"]["source_linkage_complete"])
        self.assertEqual(
            report["gate"]["source_linkage_issues"][0]["reason"],
            "source_meta_label_mismatch",
        )


if __name__ == "__main__":
    unittest.main()
