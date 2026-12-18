"""Calibrated joint limits of the SO-101 follower."""

import math
import unittest
from unittest.mock import patch


from backend.robots.so101.hardware import SO101Hardware
from backend.robots.so101.servo_setup import calibrated_body_limits
from backend.tests.helpers import patch_everywhere

# The follower calibration recorded on the real SO-101 (raw servo steps).
FOLLOWER_CALIBRATION = {
    "shoulder_pan": {"range_min": 1431, "range_max": 3471},
    "shoulder_lift": {"range_min": 1668, "range_max": 3701},
    "elbow_flex": {"range_min": 553, "range_max": 2692},
    "wrist_flex": {"range_min": 486, "range_max": 2657},
    "wrist_roll": {"range_min": 0, "range_max": 4095},
}


class CalibratedLimitTests(unittest.TestCase):
    def test_follower_calibration_narrows_urdf_limits(self):
        limits = calibrated_body_limits(FOLLOWER_CALIBRATION)
        self.assertAlmostEqual(limits[1][0], -86.9, places=1)  # Servo stop -89.4° minus planning margin.
        self.assertAlmostEqual(limits[1][1], 86.9, places=1)
        self.assertAlmostEqual(limits[0][1], 87.2, places=1)
        command = calibrated_body_limits(FOLLOWER_CALIBRATION, margin_deg=0.5)
        self.assertAlmostEqual(command[1][0], -88.9, places=1)  # Offsets may go closer to the stop.
        self.assertEqual(limits[4], (-157.2, 162.8))  # Full-turn roll keeps the URDF range.

    def test_limits_reach_ik_solver(self):
        class Model:
            def __init__(self):
                self.limits = {}

            def set_joint_limits(self, name, lower, upper):
                self.limits[name] = (lower, upper)

        class Kinematics:
            joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
            robot = Model()

        worker = SO101Hardware()
        worker.kinematics = Kinematics()
        with patch_everywhere("record_motion"):
            worker._apply_body_limits(calibrated_body_limits(FOLLOWER_CALIBRATION))
        lower, _upper = worker.kinematics.robot.limits["shoulder_lift"]
        self.assertAlmostEqual(math.degrees(lower), -86.9, places=1)
        self.assertAlmostEqual(worker.joint_limits()[1][0], -86.9, places=1)

    def test_planning_reaches_as_far_as_the_recording_did(self):
        """18.12.: the demo held the shoulder at -97.6°, planning stopped at -95.7°."""
        worker = SO101Hardware()
        with patch_everywhere("record_motion"):
            worker._apply_body_limits(calibrated_body_limits(FOLLOWER_CALIBRATION),
                                      calibrated_body_limits(FOLLOWER_CALIBRATION, margin_deg=0.5))
            planning, command = worker.joint_limits()[1][0], worker.command_limits[1][0]  # -86.9, -88.9
            limits = worker.allow_recorded_pose([0, -88.0, 0, 0, 0])
            self.assertAlmostEqual(limits[1][0], -88.0)
            self.assertAlmostEqual(limits[2][0], worker.calibrated_limits[2][0])  # Others unchanged.
            self.assertAlmostEqual(worker.allow_recorded_pose([0, -95.0, 0, 0, 0])[1][0], command)
            # The next recorded pose starts from the calibrated limits again.
            self.assertAlmostEqual(worker.allow_recorded_pose([0, -10.0, 0, 0, 0])[1][0], planning)

    def test_orientation_tolerance_is_bounded(self):
        worker = SO101Hardware()
        with patch.object(worker, "end_effector_position_m", return_value=[0.2, 0.0, 0.1]):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                worker.move_to_position_m([0.2, 0.0, 0.1], orientation_tolerance_deg=12)


if __name__ == "__main__":
    unittest.main()
