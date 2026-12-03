"""
Unit tests for MultiObjectTracker3D and Track3D (Phase 3).
"""

import math
import numpy as np
import pytest

from bonbon_vision.config.vision_config import TrackingConfig
from bonbon_vision.detectors.base_detector import ObjectDetection
from bonbon_vision.tracking.tracker_3d import MultiObjectTracker3D, Track3D, TrackState, compute_iou


def _make_det(
    bbox=(100, 100, 80, 160),
    confidence=0.90,
    depth_m=2.0,
    bearing_deg=5.0,
    position_3d=(0.17, 0.0, 1.99),
    class_id=0,
) -> ObjectDetection:
    od = ObjectDetection(
        class_id=class_id,
        class_name="person",
        confidence=confidence,
        bbox=bbox,
        depth_m=depth_m,
        bearing_deg=bearing_deg,
    )
    od.position_3d = position_3d
    return od


class TestTrack3D:
    def test_initialization(self):
        det = _make_det()
        track = Track3D(track_id="person_0", detection=det, min_hits_to_confirm=2)
        assert track.track_id == "person_0"
        assert track.state == TrackState.TENTATIVE
        assert not track.confirmed
        assert track.hit_streak == 1
        assert track.lost_count == 0

    def test_confirmation_graduation(self):
        det = _make_det()
        track = Track3D(track_id="person_0", detection=det, min_hits_to_confirm=2)
        assert not track.confirmed

        # Second observation promotes track to CONFIRMED
        track.predict(dt=0.1)
        track.update(det, dt=0.1)
        assert track.confirmed
        assert track.state == TrackState.CONFIRMED

    def test_facing_and_velocity_direction(self):
        det1 = _make_det(position_3d=(0.0, 0.0, 3.0))
        track = Track3D(track_id="person_0", detection=det1, min_hits_to_confirm=1)

        # Person walks toward robot: z decreases from 3.0 to 2.5
        det2 = _make_det(position_3d=(0.0, 0.0, 2.5))
        track.predict(dt=0.5)
        track.update(det2, dt=0.5)

        assert track.velocity_mps > 0.2
        assert track.velocity_3d[2] < 0.0  # vz < 0 (approaching)
        assert track.facing_robot  # facing robot is True when moving towards it


class TestMultiObjectTracker3D:
    def test_empty_update(self):
        tracker = MultiObjectTracker3D()
        tracks = tracker.update([])
        assert tracks == []
        assert tracker.stats()["total_tracks"] == 0

    def test_single_track_lifecycle(self):
        tracker = MultiObjectTracker3D(TrackingConfig(min_hits_to_confirm=2))

        # Frame 1: Tentative (not yet published in confirmed active_tracks)
        det1 = _make_det(bbox=(100, 100, 50, 100), confidence=0.90)
        tracks1 = tracker.update([det1])
        assert len(tracks1) == 0
        assert tracker.stats()["tentative_tracks"] == 1

        # Frame 2: Confirmed
        det2 = _make_det(bbox=(102, 100, 50, 100), confidence=0.92)
        tracks2 = tracker.update([det2])
        assert len(tracks2) == 1
        assert tracks2[0].confirmed
        assert tracks2[0].track_id == "person_0"

    def test_bytetrack_low_confidence_association(self):
        cfg = TrackingConfig(
            min_hits_to_confirm=1,
            high_score_thresh=0.60,
            low_score_thresh=0.20,
        )
        tracker = MultiObjectTracker3D(cfg)

        # Frame 1: High confidence detection -> Confirmed
        det1 = _make_det(bbox=(100, 100, 50, 100), confidence=0.85)
        tracks1 = tracker.update([det1])
        assert len(tracks1) == 1

        # Frame 2: Detection drops in confidence (0.45) due to partial occlusion
        det2_low = _make_det(bbox=(105, 100, 50, 100), confidence=0.45)
        tracks2 = tracker.update([det2_low])
        assert len(tracks2) == 1
        assert tracks2[0].track_id == "person_0"
        assert tracks2[0].hit_streak == 2

    def test_occlusion_and_recovery(self):
        cfg = TrackingConfig(min_hits_to_confirm=1, max_lost_frames=5)
        tracker = MultiObjectTracker3D(cfg)

        det1 = _make_det(bbox=(100, 100, 50, 100), confidence=0.90)
        tracker.update([det1])
        assert len(tracker.active_tracks) == 1

        # 2 frames missing (occluded behind column)
        tracker.update([])
        tracker.update([])
        assert len(tracker.active_tracks) == 0
        assert tracker.stats()["lost_tracks"] == 1

        # Emerges: recovered by track ID
        det_emerge = _make_det(bbox=(110, 100, 50, 100), confidence=0.90)
        tracks_recovered = tracker.update([det_emerge])
        assert len(tracks_recovered) == 1
        assert tracks_recovered[0].track_id == "person_0"
        assert tracks_recovered[0].confirmed

    def test_stale_track_pruning(self):
        cfg = TrackingConfig(min_hits_to_confirm=1, max_lost_frames=2)
        tracker = MultiObjectTracker3D(cfg)

        det = _make_det(bbox=(100, 100, 50, 100))
        tracker.update([det])
        assert tracker.stats()["total_tracks"] == 1

        # Exceed max_lost_frames
        tracker.update([])
        tracker.update([])
        tracker.update([])
        assert tracker.stats()["total_tracks"] == 0

    def test_multi_target_separation(self):
        tracker = MultiObjectTracker3D(TrackingConfig(min_hits_to_confirm=1))

        det_a = _make_det(bbox=(50, 100, 40, 80), position_3d=(-1.0, 0.0, 2.0))
        det_b = _make_det(bbox=(300, 100, 40, 80), position_3d=(1.5, 0.0, 3.0))

        tracks = tracker.update([det_a, det_b])
        assert len(tracks) == 2
        assert tracks[0].track_id != tracks[1].track_id

    def test_reset(self):
        tracker = MultiObjectTracker3D(TrackingConfig(min_hits_to_confirm=1))
        tracker.update([_make_det()])
        assert tracker.stats()["total_tracks"] == 1
        tracker.reset()
        assert tracker.stats()["total_tracks"] == 0

    def test_dwell_time_gate_holds_tentative(self):
        cfg = TrackingConfig(min_hits_to_confirm=2, min_presence_sec=5.0)
        tracker = MultiObjectTracker3D(cfg)

        det = _make_det()
        # Frame 1: Tentative
        tracker.update([det])
        assert len(tracker.active_tracks) == 0
        assert tracker.stats()["tentative_tracks"] == 1

        # Frame 2: Hit streak reached (2 hits), but dwell time < 5.0s -> still tentative
        tracker.update([det])
        assert len(tracker.active_tracks) == 0
        assert tracker.stats()["tentative_tracks"] == 1

    def test_dwell_time_graduation(self):
        cfg = TrackingConfig(min_hits_to_confirm=2, min_presence_sec=5.0)
        tracker = MultiObjectTracker3D(cfg)

        det = _make_det()
        tracker.update([det])
        track = list(tracker._tracks.values())[0]

        # Simulate 5.2 seconds elapsed since first sight
        track.first_seen_time = track.first_seen_time - 5.2
        assert track.dwell_time_sec >= 5.0

        # Next detection update promotes track to CONFIRMED
        confirmed = tracker.update([det])
        assert len(confirmed) == 1
        assert confirmed[0].confirmed
        assert confirmed[0].state == TrackState.CONFIRMED
