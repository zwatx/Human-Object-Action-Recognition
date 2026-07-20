import unittest

from har.data_scale import (
    data_scale_decision,
    prioritize_capture_classes,
    validate_capture_manifest,
)


class DataScaleTests(unittest.TestCase):
    def test_decision_requires_every_prior_gate(self):
        passed = {"passed": True}
        failed = {"passed": False}
        self.assertEqual(
            data_scale_decision(failed, passed, passed, failed)["decision"],
            "finish_clean_baseline",
        )
        self.assertEqual(
            data_scale_decision(passed, failed, passed, failed)["decision"],
            "stop_dense_skeleton",
        )
        self.assertEqual(
            data_scale_decision(passed, passed, failed, failed)["decision"],
            "improve_video_pretraining_before_capture",
        )
        capture = data_scale_decision(passed, passed, passed, failed)
        self.assertTrue(capture["capture_authorized"])
        final = data_scale_decision(passed, passed, passed, passed)
        self.assertTrue(final["protected_final_authorized"])

    def test_capture_manifest_requires_synchronized_consented_recordings(self):
        recording = {
            "skeleton_path": "skeleton.bvh",
            "rgb_path": "video.mp4",
            "annotation_status": "frame_accurate_complete",
            "consent_status": "approved",
        }
        manifest = {
            "subjects": [
                {
                    "subject_id": f"N{index:02d}",
                    "recordings": [dict(recording), dict(recording)],
                }
                for index in range(30)
            ]
        }
        self.assertEqual(
            validate_capture_manifest(manifest), {"subjects": 30, "recordings": 60}
        )
        manifest["subjects"][0]["recordings"][0]["consent_status"] = "pending"
        with self.assertRaisesRegex(ValueError, "approved consent"):
            validate_capture_manifest(manifest)

    def test_capture_priorities_combine_mixed_and_object_errors(self):
        rows = [
            {"class_id": 2, "mixed_window_errors": 3, "object_confusion_errors": 5},
            {"class_id": 1, "mixed_window_errors": 4, "object_confusion_errors": 0},
            {"class_id": 3, "mixed_window_errors": 0, "object_confusion_errors": 6},
        ]
        self.assertEqual(prioritize_capture_classes(rows, limit=2), [2, 3])


if __name__ == "__main__":
    unittest.main()
