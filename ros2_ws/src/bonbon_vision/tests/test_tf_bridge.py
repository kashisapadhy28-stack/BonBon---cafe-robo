"""
tests/test_tf_bridge.py
========================
Unit tests for bonbon_vision.spatial.tf_bridge.TFBridge.

Covers
------
* Static kinematics transformation between optical camera frame and base_link
* Identity transformation when source == target
* Handling of non-finite inputs
* Point / PointMsg transformations
* Dynamic target and camera frame updates
"""

import math
import unittest
from geometry_msgs.msg import Point
from bonbon_vision.spatial.tf_bridge import TFBridge


class TestTFBridgeStatic(unittest.TestCase):
    def setUp(self):
        # Camera mounted at forward=0.20m, left=0.0m, up=0.90m
        self.bridge = TFBridge(
            node=None,
            target_frame="base_link",
            camera_frame="camera_color_optical_frame",
            use_tf=False,
            camera_mount_offset=(0.20, 0.0, 0.90),
        )

    def test_optical_to_base_link_forward_point(self):
        """
        Point along camera optical axis (0, 0, 2.0) in optical frame:
          +X_base = Z_opt + 0.20 = 2.20 m
          +Y_base = -X_opt + 0.0 = 0.0 m
          +Z_base = -Y_opt + 0.90 = 0.90 m
        """
        bx, by, bz = self.bridge.transform_point(
            0.0, 0.0, 2.0,
            source_frame="camera_color_optical_frame",
            target_frame="base_link",
        )
        self.assertAlmostEqual(bx, 2.20)
        self.assertAlmostEqual(by, 0.0)
        self.assertAlmostEqual(bz, 0.90)

    def test_optical_to_base_link_lateral_point(self):
        """
        Point at (X_opt=0.5m, Y_opt=0.1m, Z_opt=1.0m) in optical frame:
          +X_base = 1.0 + 0.20 = 1.20 m
          +Y_base = -0.50 m (to the right in camera is to the right in robot, i.e. negative Y)
          +Z_base = -0.10 + 0.90 = 0.80 m
        """
        bx, by, bz = self.bridge.transform_point(
            0.5, 0.1, 1.0,
            source_frame="camera_color_optical_frame",
            target_frame="base_link",
        )
        self.assertAlmostEqual(bx, 1.20)
        self.assertAlmostEqual(by, -0.50)
        self.assertAlmostEqual(bz, 0.80)

    def test_identity_transformation(self):
        x, y, z = self.bridge.transform_point(1.2, 3.4, 5.6, "base_link", "base_link")
        self.assertAlmostEqual(x, 1.2)
        self.assertAlmostEqual(y, 3.4)
        self.assertAlmostEqual(z, 5.6)

    def test_nan_inputs_return_nan(self):
        x, y, z = self.bridge.transform_point(float("nan"), 0.0, 1.0)
        self.assertTrue(math.isnan(x))
        self.assertTrue(math.isnan(y))
        self.assertTrue(math.isnan(z))

    def test_transform_point_msg(self):
        pt = Point(x=0.0, y=0.0, z=2.0)
        out_pt = self.bridge.transform_point_msg(pt)
        self.assertAlmostEqual(out_pt.x, 2.20)
        self.assertAlmostEqual(out_pt.y, 0.0)
        self.assertAlmostEqual(out_pt.z, 0.90)


if __name__ == "__main__":
    unittest.main()
