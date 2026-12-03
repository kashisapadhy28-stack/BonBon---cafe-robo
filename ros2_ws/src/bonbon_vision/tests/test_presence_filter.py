"""
tests/test_presence_filter.py
==============================
Unit & Functional Test Suite for 5-Second Sustained Presence (Dwell-Time) Filtering.

Covers:
  1. Transient passerby (< 5.0s) rejection in Track3D and MultiObjectTracker3D.
  2. Sustained presence (>= 5.0s) graduation to CONFIRMED.
  3. Facial recognition identity gating on dwell threshold.
  4. Transient track clean pruning without false triggers.
  5. Multi-person independent dwell time estimation.
  6. Zero-delay backwards compatibility mode (min_presence_sec = 0.0).
  7. VisionNode dynamic parameter reconfigure for tracking_min_presence_sec.
"""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock

from bonbon_vision.config.vision_config import TrackingConfig, VisionConfig
from bonbon_vision.detectors.base_detector import ObjectDetection
from bonbon_vision.face.face_pipeline import FaceDetection, FaceResult
from bonbon_vision.nodes.vision_node import VisionNode, _SimpleTracker, _Track
from bonbon_vision.tracking.tracker_3d import MultiObjectTracker3D, Track3D, TrackState


def _make_det(
    bbox=(100, 100, 80, 160),
    confidence=0.92,
    depth_m=2.0,
    bearing_deg=0.0,
    class_id=0,
    class_name="person",
) -> ObjectDetection:
    od = ObjectDetection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        bbox=bbox,
        depth_m=depth_m,
        bearing_deg=bearing_deg,
    )
    od.position_3d = (0.0, 0.0, 2.0)
    return od


class TestTrack3DDwellFiltering(unittest.TestCase):
    """Direct lifecycle tests for Track3D dwell time gate."""

    def test_transient_person_stays_tentative(self):
        det = _make_det()
        track = Track3D(
            track_id="person_0",
            detection=det,
            min_hits_to_confirm=2,
            min_presence_sec=5.0,
        )
        self.assertFalse(track.confirmed)
        self.assertEqual(track.state, TrackState.TENTATIVE)

        # 10 updates within 1 second -> hit streak is 10, but dwell < 5.0s
        for _ in range(10):
            track.update(det, dt=0.1)
            self.assertFalse(track.confirmed)
            self.assertEqual(track.state, TrackState.TENTATIVE)

    def test_sustained_person_graduates_to_confirmed(self):
        det = _make_det()
        track = Track3D(
            track_id="person_0",
            detection=det,
            min_hits_to_confirm=2,
            min_presence_sec=5.0,
        )

        # Initial frame
        self.assertFalse(track.confirmed)

        # Simulate 5.1 seconds elapsed
        track.first_seen_time -= 5.1
        self.assertGreaterEqual(track.dwell_time_sec, 5.0)

        # Next detection update graduates the track
        track.update(det, dt=0.1)
        self.assertTrue(track.confirmed)
        self.assertEqual(track.state, TrackState.CONFIRMED)


class TestMultiObjectTracker3DDwell(unittest.TestCase):
    """Multi-target 3D tracker integration tests for dwell time filtering."""

    def test_passerby_not_published_and_pruned_cleanly(self):
        cfg = TrackingConfig(
            min_hits_to_confirm=2,
            min_presence_sec=5.0,
            max_lost_frames=3,
        )
        tracker = MultiObjectTracker3D(cfg)
        det = _make_det()

        # Passerby is visible for 2 frames
        res1 = tracker.update([det])
        res2 = tracker.update([det])
        self.assertEqual(len(res1), 0)
        self.assertEqual(len(res2), 0)
        self.assertEqual(len(tracker.active_tracks), 0)
        self.assertEqual(tracker.stats()["tentative_tracks"], 1)

        # Passerby walks away (missing for 4 frames -> exceeds max_lost_frames)
        for _ in range(4):
            tracker.update([])

        # Track should be cleanly deleted without ever confirming
        self.assertEqual(tracker.stats()["total_tracks"], 0)
        self.assertEqual(len(tracker.active_tracks), 0)

    def test_independent_multi_person_dwell(self):
        cfg = TrackingConfig(
            min_hits_to_confirm=2,
            min_presence_sec=5.0,
        )
        tracker = MultiObjectTracker3D(cfg)

        det_a = _make_det(bbox=(50, 100, 60, 150))
        det_b = _make_det(bbox=(400, 100, 60, 150))

        # Person A enters
        tracker.update([det_a])
        track_a = list(tracker._tracks.values())[0]

        # Person A has been here for 5.2 seconds
        track_a.first_seen_time -= 5.2

        # Person B enters just now (dwell = 0s)
        confirmed = tracker.update([det_a, det_b])

        # Person A should be confirmed; Person B should be tentative
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0].track_id, track_a.track_id)
        self.assertEqual(tracker.stats()["confirmed_tracks"], 1)
        self.assertEqual(tracker.stats()["tentative_tracks"], 1)

    def test_zero_presence_backwards_compatibility(self):
        # When min_presence_sec = 0.0, 2-hit confirmation is immediate
        cfg = TrackingConfig(min_hits_to_confirm=2, min_presence_sec=0.0)
        tracker = MultiObjectTracker3D(cfg)
        det = _make_det()

        # Frame 1: Tentative
        self.assertEqual(len(tracker.update([det])), 0)

        # Frame 2: Immediately confirmed
        res2 = tracker.update([det])
        self.assertEqual(len(res2), 1)
        self.assertTrue(res2[0].confirmed)


class TestSimpleTrackerDwell(unittest.TestCase):
    """Tests for the lightweight embedded tracker in vision_node.py."""

    def test_simple_tracker_dwell_gate(self):
        tracker = _SimpleTracker(min_hits=2, min_presence_sec=5.0)
        det = _make_det()

        # 5 rapid frames
        for _ in range(5):
            res = tracker.update([det])
            self.assertEqual(len(res), 0)

        # Fast forward time for the track
        t = list(tracker._tracks.values())[0]
        t.first_seen_time -= 5.1

        res = tracker.update([det])
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0].confirmed)


class TestVisionNodeFaceGatingAndConfig(unittest.TestCase):
    """Tests for face identity fusion and dynamic parameter reconfiguration."""

    @classmethod
    def setUpClass(cls):
        try:
            import rclpy
            if not rclpy.ok():
                rclpy.init()
        except Exception:
            pass

    @classmethod
    def tearDownClass(cls):
        try:
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

    def test_face_identity_only_assigned_to_confirmed_tracks(self):
        node = VisionNode()
        track = _Track("person_0", _make_det(bbox=(300, 100, 80, 160)), min_hits=2, min_presence_sec=5.0)
        face = FaceDetection(bbox=(310, 105, 50, 50), confidence=0.95, face_id="Alice")
        fr = FaceResult(faces=[face])

        # If track is not confirmed, it is not in the confirmed list passed to _fuse_face_ids
        # Only confirmed tracks get fused
        self.assertFalse(track.confirmed)
        node._fuse_face_ids([], fr)
        self.assertEqual(track.face_id, "")

        # When track receives 2nd hit and reaches 5.0s dwell time:
        det = _make_det(bbox=(300, 100, 80, 160))
        track.update(det)
        track.first_seen_time -= 5.1
        self.assertTrue(track.confirmed)
        node._fuse_face_ids([track], fr)
        self.assertEqual(track.face_id, "Alice")

    def test_dynamic_parameter_reconfigure(self):
        node = VisionNode()
        node._cfg = VisionConfig()
        node._cfg.tracking.min_presence_sec = 5.0
        node._tracker = _SimpleTracker(min_presence_sec=5.0)

        # Reconfigure to 0.0s at runtime
        param_mock = MagicMock()
        param_mock.name = "tracking_min_presence_sec"
        param_mock.value = 0.0

        res = node._on_parameters_changed([param_mock])
        self.assertTrue(res.successful)
        self.assertEqual(node._cfg.tracking.min_presence_sec, 0.0)
        self.assertEqual(node._tracker._min_presence_sec, 0.0)


if __name__ == "__main__":
    unittest.main()
