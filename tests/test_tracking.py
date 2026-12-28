import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))
from perception_dino import ConstantVelocityTracker


class TrackerTests(unittest.TestCase):
    def run_track(self, velocity):
        tracker = ConstantVelocityTracker(dt=1 / 15)
        for i in range(300):  # 20 s at 15 FPS: the estimate settles slowly
            observation = ("car", 10.0 + velocity * i / 15, 0.0, 0.0, (0, 0, 10, 10), 0.0)
            result = tracker.step([observation], 0.0, 0.0, 0.0, 0.0)[0]
        return result

    def test_still_car_is_parked(self):
        self.assertEqual(self.run_track(0.0).motion_state, "PARKED")

    def test_moving_car_velocity(self):
        result = self.run_track(5.0)
        self.assertEqual(result.motion_state, "MOVING_AHEAD")
        self.assertAlmostEqual(result.vx, 5.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
