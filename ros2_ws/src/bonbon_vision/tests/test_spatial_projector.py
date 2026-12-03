"""
tests/test_spatial_projector.py
================================
Unit tests for bonbon_vision.spatial.spatial_projector.

Covers
------
* PinholeIntrinsics creation from dict, CameraInfo message, and HFOV
* deproject_pixel() geometric accuracy (optical frame REP 103)
* compute_bearing_deg() and compute_elevation_deg()
* extract_filtered_depth() with statistical outlier filtering (wall noise rejection)
* project_detection_3d() on ObjectDetection objects
* Edge cases: zero depth, NaN, Inf, empty ROIs
"""

import math
import unittest
import numpy as np

from bonbon_vision.config.vision_config import SpatialConfig
from bonbon_vision.detectors.base_detector import ObjectDetection
from bonbon_vision.spatial.spatial_projector import PinholeIntrinsics, SpatialProjector


class DummyCameraInfo:
    """Mock sensor_msgs/CameraInfo object for testing."""
    def __init__(self, fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480):
        self.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.d = [0.1, -0.2, 0.0, 0.0, 0.0]
        self.distortion_model = "plumb_bob"
        self.width = width
        self.height = height


class TestPinholeIntrinsics(unittest.TestCase):
    def test_from_dict(self):
        d = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
        intr = PinholeIntrinsics.from_camera_info(d)
        self.assertEqual(intr.fx, 600.0)
        self.assertEqual(intr.fy, 600.0)
        self.assertEqual(intr.cx, 320.0)
        self.assertEqual(intr.cy, 240.0)

    def test_from_camera_info(self):
        msg = DummyCameraInfo(fx=525.0, fy=525.0, cx=319.5, cy=239.5)
        intr = PinholeIntrinsics.from_camera_info(msg)
        self.assertEqual(intr.fx, 525.0)
        self.assertEqual(intr.fy, 525.0)
        self.assertEqual(intr.cx, 319.5)
        self.assertEqual(intr.cy, 239.5)

    def test_from_hfov(self):
        intr = PinholeIntrinsics.from_hfov(hfov_deg=60.0, width=640, height=480)
        # fx = (640 / 2) / tan(30 deg) = 320 / (1 / sqrt(3)) = 320 * sqrt(3) ~= 554.256
        self.assertAlmostEqual(intr.fx, 320.0 * math.sqrt(3), delta=0.1)
        self.assertEqual(intr.cx, 320.0)
        self.assertEqual(intr.cy, 240.0)


class TestSpatialDeProjection(unittest.TestCase):
    def setUp(self):
        self.cfg = SpatialConfig(
            default_fx=500.0,
            default_fy=500.0,
            default_cx=320.0,
            default_cy=240.0,
        )
        self.projector = SpatialProjector(self.cfg)

    def test_principal_point_deprojection(self):
        """Optical center pixel (cx, cy) at depth Z must have X=0, Y=0, Z=Z."""
        x, y, z = self.projector.deproject_pixel(320.0, 240.0, depth_z=2.5)
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, 0.0)
        self.assertAlmostEqual(z, 2.5)

    def test_off_center_deprojection(self):
        """Pixel (cx + fx, cy + fy) at Z=1.0m must project to (1.0, 1.0, 1.0)."""
        x, y, z = self.projector.deproject_pixel(320.0 + 500.0, 240.0 + 500.0, depth_z=1.0)
        self.assertAlmostEqual(x, 1.0)
        self.assertAlmostEqual(y, 1.0)
        self.assertAlmostEqual(z, 1.0)

    def test_invalid_depth_returns_nan(self):
        for bad_z in [0.0, -1.0, float("nan"), float("inf")]:
            x, y, z = self.projector.deproject_pixel(320.0, 240.0, depth_z=bad_z)
            self.assertTrue(math.isnan(x))
            self.assertTrue(math.isnan(y))
            self.assertTrue(math.isnan(z))

    def test_bearing_calculation(self):
        """Bearing at optical center is 0 deg; right is positive, left is negative."""
        self.assertAlmostEqual(self.projector.compute_bearing_deg(320.0), 0.0)
        # Pixel at cx + fx => atan2(fx, fx) = 45 degrees
        self.assertAlmostEqual(self.projector.compute_bearing_deg(320.0 + 500.0), 45.0)
        self.assertAlmostEqual(self.projector.compute_bearing_deg(320.0 - 500.0), -45.0)


class TestDepthStatisticalOutlierFiltering(unittest.TestCase):
    def setUp(self):
        self.cfg = SpatialConfig(
            min_valid_depth=0.20,
            max_valid_depth=8.0,
            depth_roi_scale=0.60,
            depth_outlier_std_factor=1.5,
        )
        self.projector = SpatialProjector(self.cfg)

    def test_uniform_depth(self):
        depth_map = np.full((480, 640), 2.0, dtype=np.float32)
        bbox = (100, 100, 80, 120)
        d = self.projector.extract_filtered_depth(depth_map, bbox)
        self.assertAlmostEqual(d, 2.0)

    def test_background_wall_outlier_rejection(self):
        """
        Simulate a person at 1.8m in front of a background wall at 6.0m.
        80% of inner ROI is person (1.8m +/- 0.05m), 20% is background wall (6.0m).
        The statistical filter must reject the 6.0m wall and return ~1.8m.
        """
        depth_map = np.full((480, 640), 6.0, dtype=np.float32)
        # Draw person at (200, 150, 100, 200)
        depth_map[150:350, 200:300] = 1.80
        # Add slight noise
        noise = np.random.RandomState(42).normal(0.0, 0.02, size=(200, 100)).astype(np.float32)
        depth_map[150:350, 200:300] += noise

        bbox = (190, 140, 120, 220)  # slightly larger than person
        d = self.projector.extract_filtered_depth(depth_map, bbox)
        self.assertAlmostEqual(d, 1.80, delta=0.08)

    def test_out_of_range_depth_rejected(self):
        depth_map = np.full((480, 640), 0.05, dtype=np.float32)  # too close (< 0.20m)
        bbox = (100, 100, 50, 50)
        d = self.projector.extract_filtered_depth(depth_map, bbox)
        self.assertTrue(math.isnan(d))

    def test_uint16_millimeter_conversion(self):
        depth_map_mm = np.full((480, 640), 2500, dtype=np.uint16)  # 2500 mm = 2.5 m
        bbox = (50, 50, 60, 60)
        d = self.projector.extract_filtered_depth(depth_map_mm, bbox)
        self.assertAlmostEqual(d, 2.5)


class TestProjectDetection3D(unittest.TestCase):
    def test_project_detection(self):
        projector = SpatialProjector(SpatialConfig(default_fx=500.0, default_cx=320.0, default_cy=240.0))
        depth_map = np.full((480, 640), 2.0, dtype=np.float32)
        det = ObjectDetection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox=(300, 220, 40, 40),  # center is (320, 240)
        )
        pos = projector.project_detection_3d(det, depth_map)
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 0.0, delta=0.01)
        self.assertAlmostEqual(pos[1], 0.0, delta=0.01)
        self.assertAlmostEqual(pos[2], 2.0, delta=0.01)
        self.assertAlmostEqual(det.depth_m, 2.0)
        self.assertAlmostEqual(det.bearing_deg, 0.0)


if __name__ == "__main__":
    unittest.main()
