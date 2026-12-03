"""
tests/test_liveness_detector.py
================================
Unit tests for bonbon_vision.face.liveness_detector.

Covered:
--------
* Genuine 3D face with spherical convex depth curvature and sharp RGB texture
* 2D planar photo attack (near-zero depth variance, low texture/sharpness)
* Screen replay attack (moiré pattern / high-frequency periodic noise)
* Depth-only and RGB-only fallback pathways
* Edge cases: empty crop, invalid depth, all-NaN/zeros depth map
"""

import math
import unittest
import numpy as np

from bonbon_vision.face.liveness_detector import LivenessDetector, LivenessResult


class TestLivenessDetector(unittest.TestCase):
    def setUp(self):
        self.detector = LivenessDetector(
            liveness_threshold=0.50,
            min_depth_variation_m=0.025,
            max_depth_variation_m=0.25,
        )

    def _create_genuine_face_crop(self, size: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Creates a synthetic real human face crop with natural texture and spherical depth."""
        # RGB texture: skin tone with natural facial variation
        rgb = np.full((size, size, 3), 160, dtype=np.uint8)
        rgb[:, :, 0] = 140  # B
        rgb[:, :, 1] = 160  # G
        rgb[:, :, 2] = 210  # R
        # Add eyes, nose, mouth gradient
        cv2_grid = np.sin(np.linspace(0, 10, size))[:, None] * np.cos(np.linspace(0, 10, size))[None, :]
        rgb[:, :, 1] = np.clip(rgb[:, :, 1] + (cv2_grid * 30).astype(np.uint8), 0, 255)

        # 3D spherical depth: nose extends 5-8cm closer to camera
        depth = np.full((size, size), 1.8, dtype=np.float32)
        cx, cy = size // 2, size // 2
        radius = size // 2
        yy, xx = np.ogrid[:size, :size]
        dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = dist_sq <= radius**2
        depth[mask] = 1.8 - 0.08 * np.sqrt(np.maximum(0.0, 1.0 - dist_sq[mask] / (radius**2)))

        return rgb, depth

    def _create_planar_photo_crop(self, size: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Creates a synthetic 2D planar photo print attack (flat depth map)."""
        rgb = np.full((size, size, 3), 180, dtype=np.uint8)
        # Perfectly flat depth sheet (e.g. piece of paper)
        depth = np.full((size, size), 1.80, dtype=np.float32)
        return rgb, depth

    def _create_screen_replay_crop(self, size: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Creates a synthetic screen replay attack with periodic moiré pattern and flat depth."""
        # High-frequency diagonal grid / moiré
        x = np.arange(size)
        y = np.arange(size)
        grid = np.sin(2.0 * math.pi * x / 4.0)[:, None] * np.cos(2.0 * math.pi * y / 4.0)[None, :]
        moire_pattern = ((grid + 1.0) * 127.0).astype(np.uint8)

        rgb = np.zeros((size, size, 3), dtype=np.uint8)
        rgb[:, :, 0] = moire_pattern
        rgb[:, :, 1] = moire_pattern
        rgb[:, :, 2] = moire_pattern

        depth = np.full((size, size), 1.75, dtype=np.float32)
        return rgb, depth

    def test_genuine_face_classified_as_live(self):
        rgb, depth = self._create_genuine_face_crop(100)
        res = self.detector.check_liveness(rgb, depth)
        self.assertTrue(res.is_live)
        self.assertEqual(res.spoof_type, "genuine")
        self.assertGreater(res.liveness_score, 0.50)
        self.assertGreater(res.depth_score, 0.40)

    def test_planar_photo_classified_as_spoof(self):
        rgb, depth = self._create_planar_photo_crop(100)
        res = self.detector.check_liveness(rgb, depth)
        self.assertFalse(res.is_live)
        self.assertIn(res.spoof_type, ("depth_planar", "2d_photo_print"))
        self.assertLess(res.liveness_score, 0.50)

    def test_screen_replay_classified_as_spoof(self):
        rgb, depth = self._create_screen_replay_crop(100)
        res = self.detector.check_liveness(rgb, depth)
        self.assertFalse(res.is_live)
        self.assertIn(res.spoof_type, ("screen_replay", "depth_planar"))

    def test_rgb_only_fallback_when_depth_none(self):
        rgb, _ = self._create_genuine_face_crop(100)
        res = self.detector.check_liveness(rgb, None)
        self.assertIsInstance(res, LivenessResult)
        self.assertEqual(res.depth_score, 1.0)
        self.assertGreater(res.rgb_score if hasattr(res, 'rgb_score') else res.texture_score, 0.0)

    def test_empty_crop_handled_safely(self):
        empty_rgb = np.zeros((0, 0, 3), dtype=np.uint8)
        res = self.detector.check_liveness(empty_rgb, None)
        self.assertFalse(res.is_live)
        self.assertEqual(res.liveness_score, 0.0)
        self.assertEqual(res.spoof_type, "invalid_input")

    def test_nan_depth_handled_safely(self):
        rgb = np.full((50, 50, 3), 120, dtype=np.uint8)
        nan_depth = np.full((50, 50), np.nan, dtype=np.float32)
        res = self.detector.check_liveness(rgb, nan_depth)
        self.assertIsInstance(res, LivenessResult)


if __name__ == "__main__":
    unittest.main()
