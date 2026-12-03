"""
Unit tests for export_detections_cli.py (Phase 5).
"""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from bonbon_vision.storage.snapshot_db import SnapshotDatabase
from bonbon_vision.storage.snapshot_manager import DetectionEvent


class TestExportDetectionsCLI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = f"{self.temp_dir}/test_cli.db"
        self.cli_path = Path(__file__).resolve().parent.parent / "scripts" / "export_detections_cli.py"

        # Populate with test events
        self.db = SnapshotDatabase(self.db_path)
        t0 = time.time()
        for i in range(5):
            self.db.insert_event(
                DetectionEvent(
                    event_id=f"evt_{i}",
                    timestamp=t0 + i,
                    track_id=f"person_{i}",
                    face_id="Alice" if i % 2 == 0 else "Bob",
                    confidence=0.95,
                    distance_m=1.2 + i * 0.3,
                    bearing_deg=5.0,
                    bbox=(10, 20, 100, 200),
                    full_image_path=f"{self.temp_dir}/full_{i}.jpg",
                    crop_image_path=f"{self.temp_dir}/crop_{i}.jpg",
                )
            )

    def tearDown(self):
        self.db.close()
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _run_cli(self, *args):
        cmd = [
            sys.executable,
            str(self.cli_path),
            "--db", self.db_path,
            "--storage-dir", self.temp_dir,
            *args,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res.stdout

    def test_cli_stats(self):
        """Test 'stats' command."""
        output = self._run_cli("stats")
        self.assertIn("Total Saved Records: 5", output)
        self.assertIn("Disk Status Safe:    True", output)

    def test_cli_list(self):
        """Test 'list' command."""
        output = self._run_cli("list", "--limit", "10")
        self.assertIn("person_0", output)
        self.assertIn("Alice", output)
        self.assertIn("Bob", output)

    def test_cli_search_face(self):
        """Test 'search --face Alice'."""
        output = self._run_cli("search", "--face", "Alice")
        self.assertIn("Alice", output)
        self.assertNotIn("Bob", output)

    def test_cli_search_track(self):
        """Test 'search --track person_1'."""
        output = self._run_cli("search", "--track", "person_1")
        self.assertIn("Track=person_1", output)

    def test_cli_export_csv(self):
        """Test 'export --format csv'."""
        csv_out = f"{self.temp_dir}/exported.csv"
        output = self._run_cli("export", "--format", "csv", "--out", csv_out)
        self.assertIn("Exported 5 records to CSV", output)
        self.assertTrue(Path(csv_out).exists())

    def test_cli_export_json(self):
        """Test 'export --format json'."""
        json_out = f"{self.temp_dir}/exported.json"
        output = self._run_cli("export", "--format", "json", "--out", json_out)
        self.assertIn("Exported 5 records to JSON", output)
        self.assertTrue(Path(json_out).exists())


if __name__ == "__main__":
    unittest.main()
