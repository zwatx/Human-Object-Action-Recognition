"""Synthetic checks for the fit-only BVH audit; never open recording data."""

import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import audit_fit_kinematics as audit
from har.bvh import Joint
from tests.local_evidence import require_local_evidence


def chain(names, parents, offsets):
    return [Joint(name, parent, np.array(offset, dtype=float), audit.CHANNELS, i * 6)
            for i, (name, parent, offset) in enumerate(zip(names, parents, offsets, strict=True))]


class FitKinematicsTests(unittest.TestCase):
    def test_rejects_role_spoofing_before_recording_io(self):
        require_local_evidence(self, audit.MANIFEST)
        manifest = json.loads(audit.MANIFEST.read_text())
        fit = audit.fit_rows(manifest)
        self.assertEqual({r["subject"] for r in fit}, audit.FIT_SUBJECTS)
        for name in ("P13_R02", "../P03_R01"):
            with self.subTest(name=name):
                original = fit[0]["recording"]
                fit[0]["recording"] = name
                with self.assertRaises(ValueError):
                    audit.fit_rows(manifest)
                fit[0]["recording"] = original

    def test_stream_grid_rejects_shifted_ends_even_with_expected_count(self):
        source = {"stream_sha256": "pinned", "bvh_frame_time_seconds": 0.0084,
                  "bvh_decimation_step": 4, "updates": 3}
        row = {"recording": "P03_R03", "start": 80, "stop": 83}
        for shift in (0, 1):
            ends = np.array([15, 30, 45]) + shift
            stream = io.BytesIO()
            np.savez(stream, recording=row["recording"], split="train", window=45, stride=15,
                     ends=ends, bvh_frame_time_seconds=0.0084, bvh_decimation_step=4)
            stream.seek(0)
            with patch.object(audit, "sha256", return_value="pinned"):
                if shift:
                    with self.assertRaises(ValueError):
                        audit.stream_grid(stream, row, source)
                else:
                    actual = audit.stream_grid(stream, row, source)
                    np.testing.assert_array_equal(actual * 4, [60, 120, 180])

    def test_length_stays_fixed_while_finger_bends(self):
        joints = chain(["base", "knuckle", "tip"], [-1, 0, 1],
                       [[0, 0, 0], [1, 0, 0], [1, 0, 0]])
        motion = np.zeros((2, 3, 6))
        motion[1, 1, 5] = 90  # local Z rotation at the knuckle
        position, _ = audit.fk(joints, motion)
        bone = np.diff(position, axis=1)
        np.testing.assert_allclose(np.linalg.norm(bone, axis=-1), 1)
        np.testing.assert_allclose(audit.angles(bone[:, 0], bone[:, 1]), [0, 90])

    def test_basis_transforms_as_proper_rotation_and_rejects_collinearity(self):
        points = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 1], [1, 0, -1.]])
        rotation = Rotation.from_euler("y", 0.73).as_matrix()
        moved = points @ rotation.T + [30, -25, 18]
        for side in ("Left", "Right"):
            basis, sine = audit.palm_basis(*(points[1:] - points[0]), side)
            actual, _ = audit.palm_basis(*(moved[1:] - moved[0]), side)
            np.testing.assert_allclose(actual, rotation @ basis, atol=1e-12)
            np.testing.assert_allclose(actual.T @ actual, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(actual), 1)
            self.assertAlmostEqual(sine, 1)
        with self.assertRaises(ValueError):
            audit.palm_basis(points[1], points[1], -points[1], "Right")

    def test_wrist_roll_with_identical_arm_and_wrist_positions(self):
        body = ["RightForeArm", "RightHand"]
        names = [*body, "RightHandMiddle1", "RightHandIndex1", "RightHandPinky1"]
        joints = chain(names, [-1, 0, 1, 1, 1], [[0, 0, 0], [3, 0, 0], [2, 0, 0],
                                                 [2, 0, 1], [2, 0, -1]])
        frame = np.zeros((5, 6))
        frame[1, 3] = 17
        with patch.object(audit, "BODY_JOINTS", body):
            result = audit.roll_intervention(joints, frame, "Right")
        self.assertEqual(result["max_body_position_change"], 0)
        self.assertAlmostEqual(result["basis_change_deg"], 90)

    def test_matching_roll_requires_temporal_separation_and_stable_bend(self):
        arm = np.zeros((3, 3))
        elbow = arm + [1, 0, 0]
        wrist = elbow + [0, 1, 0]
        normal = np.array([[0, 0, 1], [0, 0, 1], [1, 0, 0]])
        raw = np.array([0, 5, 10])
        match = audit.arm_matches(arm, elbow, wrist, normal, raw, 1)
        self.assertEqual(match["pairs"], 1)
        self.assertAlmostEqual(match["max_deg"], 90)
        self.assertEqual(audit.arm_matches(arm, elbow, elbow + [1, 0, 0],
                                           normal, raw, 1)["pairs"], 0)


if __name__ == "__main__":
    unittest.main()
