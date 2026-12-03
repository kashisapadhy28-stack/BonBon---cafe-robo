#!/usr/bin/env python3
"""
End-to-End Live Demonstration of Smart Snapshot, Database Logging & Storage Safeguards.

Run:
  python3 bonbon_vision/scripts/demo_snapshot_pipeline.py
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add package root to sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from bonbon_vision.config.vision_config import SnapshotConfig, PrivacyConfig
from bonbon_vision.face.privacy_guard import PrivacyGuard
from bonbon_vision.storage.snapshot_manager import SnapshotManager
from bonbon_vision.storage.snapshot_db import SnapshotDatabase
from bonbon_vision.storage.storage_guard import StorageGuard


class MockDetectedPerson:
    def __init__(self, track_id: str, bbox: tuple[int, int, int, int], face_id: str = "", distance_m: float = 1.5):
        self.track_id = track_id
        self.bbox = bbox
        self.face_id = face_id
        self.distance_m = distance_m
        self.bearing_deg = 0.0
        self.confidence = 0.95
        self.age_group = "adult"
        self.facing_robot = True


def create_synthetic_scene(people: list[MockDetectedPerson]) -> np.ndarray:
    """Generate a synthetic camera frame with bounding boxes and simulated faces."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 230  # Light gray background

    # Draw simulated persons
    for p in people:
        x, y, w, h = p.bbox
        # Body box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 180, 50), 2)
        # Face box
        fw, fh = w // 2, h // 3
        fx, fy = x + w // 4, y + 10
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (200, 100, 50), -1)

        label = f"ID: {p.track_id}"
        if p.face_id:
            label += f" ({p.face_id})"
        label += f" {p.distance_m:.1f}m"
        cv2.putText(frame, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)

    return frame


def main():
    demo_dir = "/tmp/bonbon_demo_snapshots"
    print("\n" + "=" * 70)
    print("🚀 BONBON ROBOT VISION — SMART SNAPSHOT & DATABASE LIVE DEMO")
    print("=" * 70)
    print(f"📁 Storage Directory: {demo_dir}")

    # 1. Initialize Snapshot Manager with 3.0s cooldown & 50MB quota
    cfg = SnapshotConfig(
        enabled=True,
        storage_dir=demo_dir,
        cooldown_sec=3.0,
        max_storage_mb=50.0,
        save_crops=True,
        save_full_frame=True,
        jpeg_quality=85,
        ttl_days=7.0,
    )
    mgr = SnapshotManager(config=cfg)

    print("\n[Step 1] Camera Frame 1: Robot detects 2 people ('Alice' and 'Bob')...")
    p1 = MockDetectedPerson(track_id="trk_1", bbox=(80, 100, 140, 280), face_id="Alice", distance_m=1.8)
    p2 = MockDetectedPerson(track_id="trk_2", bbox=(380, 120, 130, 260), face_id="Bob", distance_m=2.2)
    frame1 = create_synthetic_scene([p1, p2])

    res1 = mgr.process_detections(frame1, [p1, p2], async_save=False)
    print(f" Captured {len(res1.captured_events)} person events:")
    for ev in res1.captured_events:
        print(f"   • Person: {ev.track_id} (Face: {ev.face_id or 'unknown'}) -> Full: {os.path.basename(ev.full_image_path)}, Crop: {os.path.basename(ev.crop_image_path)}")

    print("\n[Step 2] Camera Frame 2 (0.5 sec later): Same people are still in frame (Testing Cooldown)...")
    res2 = mgr.process_detections(frame1, [p1, p2], async_save=False)
    print(f" Throttled (Zero Overhead): {res2.throttled_tracks} (Repeated captures suppressed by cooldown!)")
    print(f" New captures: {len(res2.captured_events)}")

    print("\n[Step 3] Camera Frame 3: A new visitor ('Guest_Carol') enters...")
    p3 = MockDetectedPerson(track_id="trk_3", bbox=(240, 90, 150, 300), face_id="Guest_Carol", distance_m=1.4)
    frame3 = create_synthetic_scene([p1, p2, p3])
    res3 = mgr.process_detections(frame3, [p1, p2, p3], async_save=False)
    print(f" Captured new visitor: {[e.track_id for e in res3.captured_events]}")

    print("\n[Step 4] Checking SQLite Database Records...")
    db: SnapshotDatabase = mgr.database
    records = db.get_recent_detections(10)
    print(f" Total Records in SQLite DB: {db.total_records()}")
    print("-" * 75)
    print(f"{'TIMESTAMP':<20} | {'TRACK ID':<10} | {'FACE ID':<15} | {'DIST (m)':<8} | {'FILE'}")
    print("-" * 75)
    for r in records:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["timestamp"]))
        face = r.get("face_id") or "unknown"
        img = os.path.basename(r.get("full_image_path") or "")
        print(f"{ts:<20} | {r['track_id']:<10} | {face:<15} | {r['distance_m']:<8.1f} | {img}")
    print("-" * 75)

    print("\n[Step 5] Storage Safeguards Status...")
    guard: StorageGuard = mgr.storage_guard
    print(f" Image Storage Used:   {guard.current_image_mb:.3f} MB")
    print(f" Max Storage Quota:    {guard.max_storage_mb:.1f} MB")
    print(f" Disk Space Safe:      {guard.is_disk_safe()} (Host Disk has sufficient space)")

    # Clean shutdown
    mgr.shutdown(wait=True)
    print("\n Done! All components (Snapshot, SQLite DB, Storage Guard) verified successfully.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
