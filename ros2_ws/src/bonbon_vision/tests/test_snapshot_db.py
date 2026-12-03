"""
Unit tests for bonbon_vision.storage.snapshot_db (Phase 2)
"""

import shutil
import tempfile
import time
import unittest
from pathlib import Path

from bonbon_vision.storage.snapshot_db import SnapshotDatabase
from bonbon_vision.storage.snapshot_manager import DetectionEvent, SnapshotConfig, SnapshotManager


class TestSnapshotDatabase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = f"{self.temp_dir}/test_detections.db"
        self.db = SnapshotDatabase(self.db_path)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_database_creation(self):
        """Test database and schema creation."""
        self.assertTrue(self.db.is_open)
        self.assertTrue(Path(self.db_path).exists())
        self.assertEqual(self.db.total_records(), 0)

    def test_insert_and_query_single_event(self):
        """Test inserting and retrieving a detection event."""
        now = time.time()
        event = DetectionEvent(
            event_id="evt_001",
            timestamp=now,
            track_id="trk_1",
            face_id="Bob",
            confidence=0.92,
            distance_m=2.3,
            bearing_deg=-15.0,
            bbox=(10, 20, 100, 200),
            full_image_path=f"{self.temp_dir}/evt_001_full.jpg",
            crop_image_path=f"{self.temp_dir}/evt_001_crop.jpg",
            metadata={"age_group": "adult", "facing_robot": True},
        )

        ok = self.db.insert_event(event)
        self.assertTrue(ok)
        self.assertEqual(self.db.total_records(), 1)

        # Query recent
        recent = self.db.get_recent_detections(limit=10)
        self.assertEqual(len(recent), 1)
        r = recent[0]
        self.assertEqual(r["id"], "evt_001")
        self.assertEqual(r["track_id"], "trk_1")
        self.assertEqual(r["face_id"], "Bob")
        self.assertAlmostEqual(r["distance_m"], 2.3, places=2)
        self.assertEqual(r["bbox"], [10, 20, 100, 200])
        self.assertEqual(r["metadata"]["age_group"], "adult")

    def test_bulk_insert_and_queries(self):
        """Test querying by track, face, and time range."""
        t0 = time.time()
        events = [
            DetectionEvent(
                event_id=f"evt_{i}",
                timestamp=t0 + i,
                track_id=f"trk_{i % 3}",
                face_id="Alice" if i % 2 == 0 else "Bob",
                confidence=0.9,
                distance_m=1.0 + i * 0.1,
                bbox=(0, 0, 50, 50),
                full_image_path=f"/tmp/evt_{i}_full.jpg",
            )
            for i in range(10)
        ]

        inserted = self.db.insert_events(events)
        self.assertEqual(inserted, 10)
        self.assertEqual(self.db.total_records(), 10)

        # Query by face
        alice_events = self.db.get_detections_by_face("Alice")
        self.assertEqual(len(alice_events), 5)

        bob_events = self.db.get_detections_by_face("Bob")
        self.assertEqual(len(bob_events), 5)

        # Query by track
        trk0_events = self.db.get_detections_by_track("trk_0")
        self.assertEqual(len(trk0_events), 4)

        # Query by time range
        range_events = self.db.get_detections_in_time_range(t0 + 2, t0 + 6)
        self.assertEqual(len(range_events), 5)

    def test_delete_older_than(self):
        """Test TTL deletion and file path collection."""
        t0 = time.time()
        events = [
            DetectionEvent(
                event_id=f"evt_{i}",
                timestamp=t0 - 100 + i * 10,  # t0-100, t0-90, t0-80...
                track_id=f"trk_{i}",
                full_image_path=f"/tmp/full_{i}.jpg",
                crop_image_path=f"/tmp/crop_{i}.jpg",
            )
            for i in range(6)
        ]
        self.db.insert_events(events)
        self.assertEqual(self.db.total_records(), 6)

        # Delete older than t0 - 65 (should delete first 4 records: -100, -90, -80, -70)
        deleted_files = self.db.delete_older_than(t0 - 65)
        self.assertEqual(len(deleted_files), 8)  # 4 full + 4 crops
        self.assertEqual(self.db.total_records(), 2)

    def test_delete_oldest_n(self):
        """Test FIFO circular deletion."""
        t0 = time.time()
        events = [
            DetectionEvent(
                event_id=f"evt_{i}",
                timestamp=t0 + i,
                track_id="trk_1",
                full_image_path=f"/tmp/full_{i}.jpg",
            )
            for i in range(5)
        ]
        self.db.insert_events(events)

        # Delete 2 oldest
        deleted_files = self.db.delete_oldest_n(2)
        self.assertEqual(len(deleted_files), 2)
        self.assertIn("/tmp/full_0.jpg", deleted_files)
        self.assertIn("/tmp/full_1.jpg", deleted_files)
        self.assertEqual(self.db.total_records(), 3)


class TestSnapshotManagerWithDatabase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config = SnapshotConfig(
            enabled=True,
            storage_dir=self.temp_dir,
            cooldown_sec=0.1,
            save_crops=True,
            save_full_frame=True,
        )
        self.manager = SnapshotManager(config=self.config)

    def tearDown(self):
        self.manager.shutdown(wait=True)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_auto_db_logging_from_manager(self):
        """Verify SnapshotManager automatically logs into SQLite."""
        import numpy as np

        class MockTrack:
            track_id = "trk_auto"
            bbox = (20, 20, 80, 150)
            face_id = "Charlie"
            distance_m = 1.8
            bearing_deg = 5.0
            confidence = 0.98

        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self.manager.process_detections(bgr, [MockTrack()], async_save=False)

        self.assertEqual(len(res.captured_events), 1)
        self.assertIsNotNone(self.manager.database)
        self.assertEqual(self.manager.database.total_records(), 1)

        records = self.manager.database.get_recent_detections(1)
        self.assertEqual(records[0]["track_id"], "trk_auto")
        self.assertEqual(records[0]["face_id"], "Charlie")


if __name__ == "__main__":
    unittest.main()
