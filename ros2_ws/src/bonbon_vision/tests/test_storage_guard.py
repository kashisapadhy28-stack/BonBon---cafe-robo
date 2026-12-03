"""
Unit tests for bonbon_vision.storage.storage_guard (Phase 3)
"""

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from bonbon_vision.storage.snapshot_db import SnapshotDatabase
from bonbon_vision.storage.snapshot_manager import DetectionEvent, SnapshotConfig, SnapshotManager
from bonbon_vision.storage.storage_guard import StorageGuard


class TestStorageGuard(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = f"{self.temp_dir}/detections.db"
        self.db = SnapshotDatabase(self.db_path)
        self.guard = StorageGuard(
            storage_dir=self.temp_dir,
            max_storage_mb=0.01,  # 10 KB quota for easy unit testing
            ttl_days=1.0,
            database=self.db,
        )

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_dummy_image(self, path: str, size_bytes: int = 5000, mtime: float | None = None):
        """Create a synthetic file of given size and optional mtime."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"X" * size_bytes)
        if mtime is not None:
            os.utime(p, (mtime, mtime))

    def test_disk_safety_check(self):
        """Test is_disk_safe() returns True for normal disks and False if threshold is impossible."""
        self.assertTrue(self.guard.is_disk_safe())

        # Test with impossible threshold (101% free required)
        strict_guard = StorageGuard(storage_dir=self.temp_dir, min_free_disk_pct=101.0)
        self.assertFalse(strict_guard.is_disk_safe())

    def test_storage_calculation(self):
        """Test calculating directory storage in bytes and MB."""
        self.assertEqual(self.guard.calculate_image_bytes(), 0)

        f1 = f"{self.temp_dir}/img1.jpg"
        self._create_dummy_image(f1, size_bytes=10240)  # 10 KB

        self.assertEqual(self.guard.calculate_image_bytes(), 10240)
        self.assertAlmostEqual(self.guard.current_image_mb, 10240 / (1024 * 1024), places=4)

    def test_ttl_auto_purge(self):
        """Test purging files and database entries older than TTL."""
        now = time.time()
        old_time = now - (2.0 * 86400.0)  # 2 days old (TTL is 1 day)

        f_old = f"{self.temp_dir}/old_person.jpg"
        f_new = f"{self.temp_dir}/new_person.jpg"
        self._create_dummy_image(f_old, size_bytes=2000, mtime=old_time)
        self._create_dummy_image(f_new, size_bytes=2000, mtime=now)

        # Insert DB records
        self.db.insert_event(
            DetectionEvent(
                event_id="evt_old",
                timestamp=old_time,
                track_id="trk_old",
                full_image_path=f_old,
            )
        )
        self.db.insert_event(
            DetectionEvent(
                event_id="evt_new",
                timestamp=now,
                track_id="trk_new",
                full_image_path=f_new,
            )
        )

        self.assertEqual(self.db.total_records(), 2)
        self.assertTrue(Path(f_old).exists())
        self.assertTrue(Path(f_new).exists())

        # Run TTL Purge
        purged = self.guard.purge_ttl()
        self.assertGreaterEqual(purged, 1)

        # Old file & DB record should be gone, new file should remain
        self.assertFalse(Path(f_old).exists())
        self.assertTrue(Path(f_new).exists())
        self.assertEqual(self.db.total_records(), 1)
        self.assertEqual(self.db.get_recent_detections(1)[0]["id"], "evt_new")

    def test_fifo_circular_quota_enforcement(self):
        """Test oldest images are deleted when storage quota is exceeded."""
        t0 = time.time()

        # Create 5 images of 5KB each (Total = 25KB, quota is 10KB = 0.01MB)
        for i in range(5):
            fpath = f"{self.temp_dir}/frame_{i}.jpg"
            self._create_dummy_image(fpath, size_bytes=5120, mtime=t0 + i)
            self.db.insert_event(
                DetectionEvent(
                    event_id=f"evt_{i}",
                    timestamp=t0 + i,
                    track_id=f"trk_{i}",
                    full_image_path=fpath,
                )
            )

        self.assertEqual(self.db.total_records(), 5)
        # 25 KB > 10 KB quota
        self.assertGreater(self.guard.calculate_image_bytes(), 10240)

        # Enforce quota
        purged = self.guard.enforce_quota(target_ratio=0.8)
        self.assertGreater(purged, 0)

        # Image storage should now be within quota
        self.assertLessEqual(self.guard.calculate_image_bytes(), 10240 * 0.85)

        # Oldest records (frame_0, frame_1, etc.) should have been removed first
        self.assertFalse(Path(f"{self.temp_dir}/frame_0.jpg").exists())
        # Most recent record (frame_4) should still exist
        self.assertTrue(Path(f"{self.temp_dir}/frame_4.jpg").exists())

    def test_maintain_routine(self):
        """Test routine maintain() call."""
        res = self.guard.maintain(force=True)
        self.assertTrue(res["ran"])
        self.assertTrue(res["disk_safe"])


if __name__ == "__main__":
    unittest.main()
