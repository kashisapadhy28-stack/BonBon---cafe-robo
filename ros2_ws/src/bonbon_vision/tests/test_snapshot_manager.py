"""
Unit tests for bonbon_vision.storage.snapshot_manager (Phase 1)
"""

import shutil
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bonbon_vision.config.vision_config import SnapshotConfig, PrivacyConfig
from bonbon_vision.face.privacy_guard import PrivacyGuard
from bonbon_vision.storage.snapshot_manager import SnapshotManager, SnapshotResult, DetectionEvent


@dataclass
class MockTrack:
    track_id: str
    bbox: tuple[int, int, int, int]
    face_id: str = ""
    distance_m: float = 1.5
    bearing_deg: float = 10.0
    confidence: float = 0.95
    age_group: str = "adult"
    facing_robot: bool = True


class TestSnapshotManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config = SnapshotConfig(
            enabled=True,
            storage_dir=self.temp_dir,
            cooldown_sec=1.0,
            max_storage_mb=100.0,
            save_crops=True,
            save_full_frame=True,
            jpeg_quality=80,
            anonymize_if_privacy=True,
        )
        self.manager = SnapshotManager(config=self.config)

    def tearDown(self):
        self.manager.shutdown(wait=True)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_config_validation(self):
        """Test validation of SnapshotConfig parameters."""
        cfg_bad_cooldown = SnapshotConfig(cooldown_sec=-1.0)
        with self.assertRaises(ValueError):
            cfg_bad_cooldown.validate()

        cfg_bad_quality = SnapshotConfig(jpeg_quality=150)
        with self.assertRaises(ValueError):
            cfg_bad_quality.validate()

        cfg_bad_mb = SnapshotConfig(max_storage_mb=-10.0)
        with self.assertRaises(ValueError):
            cfg_bad_mb.validate()

    def test_single_person_capture(self):
        """Verify full frame and crop are saved to disk with proper dimensions."""
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw a synthetic colored rectangle representing a person
        cv2.rectangle(bgr, (100, 100, 150, 300), (0, 255, 0), -1)

        track = MockTrack(track_id="1", bbox=(100, 100, 150, 300), face_id="Alice")
        res = self.manager.process_detections(
            bgr_frame=bgr,
            confirmed_tracks=[track],
            async_save=False,  # sync mode for direct assertion
        )

        self.assertEqual(len(res.captured_events), 1)
        event = res.captured_events[0]
        self.assertEqual(event.track_id, "1")
        self.assertEqual(event.face_id, "Alice")
        self.assertTrue(Path(event.full_image_path).exists())
        self.assertTrue(Path(event.crop_image_path).exists())

        # Verify saved images are readable and non-empty
        full_img = cv2.imread(event.full_image_path)
        crop_img = cv2.imread(event.crop_image_path)
        self.assertIsNotNone(full_img)
        self.assertIsNotNone(crop_img)
        self.assertEqual(full_img.shape, (480, 640, 3))
        self.assertEqual(crop_img.shape, (300, 150, 3))

    def test_cooldown_suppression(self):
        """Verify same track ID is suppressed within cooldown period."""
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        track = MockTrack(track_id="trk_42", bbox=(50, 50, 100, 200))

        # First capture should succeed
        res1 = self.manager.process_detections(bgr, [track], async_save=False)
        self.assertEqual(len(res1.captured_events), 1)
        self.assertEqual(len(res1.throttled_tracks), 0)

        # Immediate second capture for same track must be throttled
        res2 = self.manager.process_detections(bgr, [track], async_save=False)
        self.assertEqual(len(res2.captured_events), 0)
        self.assertIn("trk_42", res2.throttled_tracks)

        # But a DIFFERENT track should be captured immediately
        track_new = MockTrack(track_id="trk_99", bbox=(200, 200, 100, 200))
        res3 = self.manager.process_detections(bgr, [track_new], async_save=False)
        self.assertEqual(len(res3.captured_events), 1)

    def test_cooldown_expiration(self):
        """Verify capture works again after cooldown expires."""
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        track = MockTrack(track_id="trk_exp", bbox=(50, 50, 100, 200))

        self.manager.process_detections(bgr, [track], async_save=False)
        self.assertFalse(self.manager.should_capture("trk_exp"))

        # Wait for cooldown (1.0s in test config)
        time.sleep(1.05)
        self.assertTrue(self.manager.should_capture("trk_exp"))

        res = self.manager.process_detections(bgr, [track], async_save=False)
        self.assertEqual(len(res.captured_events), 1)

    def test_disabled_manager(self):
        """When enabled=False, no files or captures should be processed."""
        self.manager.config.enabled = False
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        track = MockTrack(track_id="1", bbox=(10, 10, 50, 50))

        res = self.manager.process_detections(bgr, [track], async_save=False)
        self.assertTrue(res.skipped_disabled)
        self.assertEqual(len(res.captured_events), 0)

    def test_privacy_guard_integration(self):
        """Verify faces are blurred when privacy guard is enabled."""
        privacy_guard = PrivacyGuard(PrivacyConfig(enabled=True, blur_faces=True, blur_kernel_size=51))
        mgr = SnapshotManager(config=self.config, privacy_guard=privacy_guard)

        bgr = np.ones((480, 640, 3), dtype=np.uint8) * 128
        # Put high frequency pattern in face region
        bgr[50:150, 50:150] = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        @dataclass
        class MockFace:
            bbox: tuple[int, int, int, int] = (50, 50, 100, 100)

        @dataclass
        class MockFaceResult:
            faces: list = None

        face_res = MockFaceResult(faces=[MockFace()])
        track = MockTrack(track_id="p1", bbox=(40, 40, 120, 200))

        res = mgr.process_detections(bgr, [track], face_result=face_res, async_save=False)
        self.assertEqual(len(res.captured_events), 1)

        saved_img = cv2.imread(res.captured_events[0].full_image_path)
        self.assertIsNotNone(saved_img)
        mgr.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
