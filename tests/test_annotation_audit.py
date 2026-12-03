import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from har.annotation_audit import (
    EXPECTED,
    build_audit,
    canonical_csv,
    canonical_json,
    parse_anvil,
    timeline_from_sequence,
    validate_segment_source_linkage,
)
from har.causal_seg import endpoint_targets


class AnnotationAuditUnitTests(unittest.TestCase):
    def test_timeline_uses_prepared_inclusive_segments_and_endpoint_grid(self):
        sequence = {
            "recording": "P01_R01",
            "frames": 46,
            "segments": [
                {"class_id": 2, "start": 10, "end": 20},
                {"class_id": 3, "start": 20, "end": 30},
            ],
        }
        timeline = timeline_from_sequence(sequence)
        self.assertEqual(timeline[9], -1)
        self.assertEqual(timeline[10], 2)
        self.assertEqual(timeline[20], 3)
        labels, boundaries = endpoint_targets(timeline, np.array([15, 30, 45]), 13)
        self.assertEqual(labels.tolist(), [2, 3, 13])
        self.assertEqual(boundaries.tolist(), [1.0, 1.0, 1.0])

    def test_anvil_parser_reads_utf16_action_and_meta_tracks(self):
        xml = """<?xml version="1.0" encoding="UTF-16"?>
<annotation><body>
<track name="Action Label"><el index="0" start="1" end="2"><attribute name="type">[OP1] Take</attribute></el></track>
<track name="Meta-Action Label"><el index="0" start="1" end="2.04"><attribute name="type">[2] Take screwdriver</attribute></el></track>
</body></annotation>"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "P01_R01.anvil"
            path.write_bytes(xml.encode("utf-16"))
            tracks = parse_anvil(path)
        self.assertEqual(tracks["Action Label"][0]["label"], "[OP1] Take")
        self.assertEqual(tracks["Meta-Action Label"][0]["end"], 2.04)

    def test_serialization_is_canonical_and_review_rows_never_auto_relabel(self):
        report = {"z": 1, "a": {"b": 2}}
        self.assertEqual(canonical_json(report), canonical_json(json.loads(canonical_json(report))))
        row = {
            "csv_row": 1,
            "recording": "P01_R01",
            "subject": "P01",
            "protocol_role": "fit",
            "prepared_class_id": 2,
            "raw_meta_class_number": 4,
            "meta_action_label": "Take screwdriver",
            "action_label": "[OP] Take screwdriver",
            "operation": "OP",
            "bvh_start": 1,
            "bvh_end": 2,
            "rgb_start_seconds": 0.1,
            "rgb_end_seconds": 0.2,
            "reason_codes": "stride_unobservable",
            "evidence": "{}",
            "disposition": "manual_review",
        }
        first = canonical_csv([row])
        self.assertEqual(first, canonical_csv([row]))
        self.assertIn("manual_review", first)
        self.assertNotIn("auto_relabel", first)

    def test_source_linkage_rejects_wrong_class_and_missing_row(self):
        rows = pd.DataFrame(
            [
                {
                    "File": "P01_R01",
                    "Meta_action_class_number": 4,
                    "Meta_action_label": "Take screwdriver",
                    "Action_start_bvh_frame": 40,
                    "Action_end_bvh_frame": 80,
                }
            ],
            index=[7],
        )
        segment = {
            "class_id": 2,
            "start": 10,
            "end": 19,
            "duration_frames": 10,
            "label": "Take screwdriver",
            "csv_row": 7,
            "bvh_start": 40,
            "bvh_end": 80,
        }
        sequence = {"frames": 100, "segments": [segment]}
        self.assertEqual(
            validate_segment_source_linkage("P01_R01", sequence, rows, {4: 2}, 4),
            [7],
        )
        bad_class = {**segment, "class_id": 3}
        with self.assertRaisesRegex(ValueError, "class linkage drifted"):
            validate_segment_source_linkage(
                "P01_R01", {**sequence, "segments": [bad_class]}, rows, {4: 2}, 4
            )
        missing = {**segment, "csv_row": 8}
        with self.assertRaisesRegex(ValueError, "is absent"):
            validate_segment_source_linkage(
                "P01_R01", {**sequence, "segments": [missing]}, rows, {4: 2}, 4
            )

    def test_registered_repository_audit_matches_gate_and_seals_final_arrays(self):
        root = Path(__file__).resolve().parents[1]
        data = root / "data/processed_xsubject_phase16"
        data_root = root / "data/InHARD"
        if not (data / "train.npz").is_file() or not data_root.is_dir():
            self.skipTest("registered InHARD train archive or annotation root is unavailable")
        loaded_arrays = []
        opened_paths = []
        real_load = np.load
        real_open = Path.open

        def tracked_load(path, *args, **kwargs):
            loaded_arrays.append(Path(path).resolve())
            return real_load(path, *args, **kwargs)

        def tracked_open(path, *args, **kwargs):
            opened_paths.append(path.resolve())
            return real_open(path, *args, **kwargs)

        with patch("har.annotation_audit.np.load", side_effect=tracked_load), patch.object(
            Path, "open", tracked_open
        ):
            report, review_rows = build_audit(data, data_root)
        self.assertTrue(report["gate"]["passed"])
        self.assertEqual(report["gate"]["actual"], EXPECTED)
        self.assertEqual(len(review_rows), EXPECTED["review_rows"])
        self.assertFalse(report["scope"]["protected_final_arrays_opened"])
        self.assertFalse(report["scope"]["protected_final_media_opened"])
        self.assertNotIn("val.npz", report["scope"]["opened_arrays"])
        allowed_arrays = {
            (data / relative).resolve()
            for relative in report["scope"]["opened_arrays"]
        }
        self.assertEqual(set(loaded_arrays), allowed_arrays)
        self.assertFalse(any(path.suffix.lower() == ".mp4" for path in opened_paths))
        self.assertTrue(report["quality"]["prepared_source_rows_unique"])
        self.assertTrue(report["quality"]["prepared_source_rows_complete"])
        self.assertTrue(report["quality"]["prepared_source_count_matches"])
        self.assertEqual(
            [row["class_ids"] for row in report["support_decision"]["frozen_target_families"]],
            [[2, 3], [4, 5], [8, 9]],
        )
        for subject in report["scope"]["excluded_final_subjects"]:
            self.assertFalse(
                any(subject in path for path in report["scope"]["opened_arrays"])
            )
            self.assertFalse(
                any(
                    subject in path.name
                    for path in opened_paths
                    if path.suffix.lower() in {".npz", ".anvil", ".bvh", ".mp4"}
                )
            )


if __name__ == "__main__":
    unittest.main()
