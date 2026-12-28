import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))
from stereo_depth import BinocularStereoDepth


class StereoTests(unittest.TestCase):
    def setUp(self):
        self.stereo = BinocularStereoDepth()

    def test_depth_matches_known_disparity(self):
        disparity = 8
        rng = np.random.default_rng(0)
        left = np.repeat(rng.integers(0, 256, (360, 640, 1), dtype=np.uint8), 3, axis=2)
        right = np.roll(left, -disparity, axis=1)
        result = self.stereo.compute(left, right)
        expected = self.stereo.focal_px * self.stereo.baseline_m / disparity
        measured = np.median(result.depth_meters[200:340, 150:600])
        self.assertAlmostEqual(measured, expected, delta=0.1)

    def test_steering_is_centred_and_symmetric(self):
        steer = self.stereo.compute_calibrated_bicycle_steer
        self.assertAlmostEqual(steer(320, 10), 0.0)
        self.assertGreater(steer(420, 10), 0.0)
        self.assertAlmostEqual(steer(420, 10), -steer(220, 10))

    def test_pixel_projection(self):
        depth = np.full((360, 640), 10.0, dtype=np.float32)
        forward, right, up = self.stereo.pixel_to_camera_xyz(320 + self.stereo.focal_px, 180, depth)
        self.assertAlmostEqual(forward, 10.0)
        self.assertAlmostEqual(right, 10.0, delta=0.1)
        self.assertAlmostEqual(up, 0.0)


if __name__ == "__main__":
    unittest.main()
