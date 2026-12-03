#!/usr/bin/env python3
"""
Simulate Person Detection and Snapshot Saving.

Usage:
  python3 /home/arc/bon_bon_2/bonbon_vision/scripts/simulate_detection.py
"""

import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

# Ensure bonbon_vision is on python path
SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from bonbon_vision.storage import SnapshotManager


@dataclass
class MockPerson:
    track_id: str
    bbox: tuple[int, int, int, int]
    face_id: str = ""
    distance_m: float = 1.5
    bearing_deg: float = 0.0
    confidence: float = 0.95
    age_group: str = "adult"
    facing_robot: bool = True


def main():
    print("🚀 Simulating Person Detections in /home/arc/bon_bon_2/saved_detections...")
    mgr = SnapshotManager()

    # Synthetic frame (480x640)
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 210

    # Simulate 2 people (Alice and Bob)
    p1 = MockPerson(
        track_id="trk_live_1",
        bbox=(80, 80, 140, 260),
        face_id="Alice",
        distance_m=1.6,
    )
    p2 = MockPerson(
        track_id="trk_live_2",
        bbox=(320, 100, 130, 240),
        face_id="Bob",
        distance_m=2.4,
    )

    res = mgr.process_detections(frame, [p1, p2], async_save=False)
    print(f"✅ Successfully captured {len(res.captured_events)} detections!")
    for ev in res.captured_events:
        print(f"   • {ev.track_id} ({ev.face_id}) -> Image: {ev.full_image_path}")

    mgr.shutdown(wait=True)
    print("\n👉 Ab aap CLI commands chala kar records dekh sakte hain:")
    print("   python3 /home/arc/bon_bon_2/bonbon_vision/scripts/export_detections_cli.py list")
    print("   python3 /home/arc/bon_bon_2/bonbon_vision/scripts/export_detections_cli.py stats")


if __name__ == "__main__":
    main()
