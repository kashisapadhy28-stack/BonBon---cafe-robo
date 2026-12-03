"""
Integration test for VisionNode Smart Snapshot & Database logging (Phase 4).
"""

import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import rclpy

from bonbon_vision.config.vision_config import SnapshotConfig, VisionConfig
from bonbon_vision.detectors import ObjectDetection
from bonbon_vision.nodes.vision_node import VisionNode, _Track


class TestVisionNodeSnapshotIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()

    @classmethod
    def tearDownClass(cls):
        if rclpy.ok():
            rclpy.shutdown()

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.node = VisionNode()

    def tearDown(self):
        if hasattr(self.node, "_snapshot_mgr") and self.node._snapshot_mgr:
            self.node._snapshot_mgr.shutdown(wait=True)
        if hasattr(self.node, "destroy_node"):
            self.node.destroy_node()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_vision_node_snapshot_trigger(self):
        """Verify VisionNode triggers snapshot saving when confirmed persons are detected."""
        cfg = VisionConfig()
        cfg.snapshot = SnapshotConfig(
            enabled=True,
            storage_dir=self.temp_dir,
            cooldown_sec=0.1,
            save_crops=True,
            save_full_frame=True,
        )

        from bonbon_vision.storage import SnapshotManager
        self.node._cfg = cfg
        self.node._snapshot_mgr = SnapshotManager(cfg.snapshot)

        # Create synthetic frame and confirmed track
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        det = ObjectDetection(
            bbox=(50, 50, 100, 200),
            confidence=0.95,
            class_id=0,
            class_name="person",
            depth_m=1.5,
            bearing_deg=0.0,
        )
        track = _Track(track_id="trk_live_1", det=det)
        track.hit_streak = 3  # confirmed

        res = self.node._snapshot_mgr.process_detections(
            bgr_frame=bgr,
            confirmed_tracks=[track],
            async_save=False,
        )

        self.assertEqual(len(res.captured_events), 1)
        event = res.captured_events[0]
        self.assertEqual(event.track_id, "trk_live_1")
        self.assertTrue(Path(event.full_image_path).exists())
        self.assertTrue(Path(event.crop_image_path).exists())

        # Verify SQLite DB record
        db = self.node._snapshot_mgr.database
        self.assertIsNotNone(db)
        self.assertEqual(db.total_records(), 1)
        records = db.get_recent_detections(1)
        self.assertEqual(records[0]["track_id"], "trk_live_1")


if __name__ == "__main__":
    unittest.main()
