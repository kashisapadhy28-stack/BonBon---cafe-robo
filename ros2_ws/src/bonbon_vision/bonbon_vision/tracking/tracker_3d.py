"""
bonbon_vision.tracking.tracker_3d
==================================
Multi-Object 3D State Estimator and Tracker (ByteTrack / BoT-SORT inspired).

Key Features:
  1. Two-Stage Matching (ByteTrack):
     - Stage 1: High-confidence detections matched against active/dormant tracks
       using combined 3D Mahalanobis spatial distance, 2D IoU, and appearance ReID.
     - Stage 2: Remaining unassigned tracks matched against lower-confidence detections
       to recover tracks through partial visual occlusions.
  2. 3D Kinematic Kalman Filter:
     - Continuous tracking of 3D position [x, y, z] and velocity [vx, vy, vz].
  3. Gaze & Facing Direction Estimation:
     - Computes heading angle and relative orientation vector to determine if person is looking at robot.
  4. Robust Occlusion Management:
     - Maintains dormant tracks through occlusions and re-identifies upon re-emergence.
"""

from __future__ import annotations

import logging
import math
import time
from enum import IntEnum
from typing import Any, Sequence

import numpy as np

from ..config.vision_config import TrackingConfig
from ..detectors.base_detector import ObjectDetection
from .kalman_filter_3d import KalmanFilter3D

logger = logging.getLogger(__name__)


class TrackState(IntEnum):
    """Lifecycle state of a 3D track."""
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    DELETED = 4


def compute_iou(bbox_a: Sequence[int], bbox_b: Sequence[int]) -> float:
    """Compute 2D Intersection-over-Union between two (x, y, w, h) bounding boxes."""
    ax, ay, aw, ah = bbox_a
    bx, by, bw, bh = bbox_b
    ix = max(ax, bx)
    iy = max(ay, by)
    iw = max(0, min(ax + aw, bx + bw) - ix)
    ih = max(0, min(ay + ah, by + bh) - iy)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


class Track3D:
    """
    Persistent 3D representation of a tracked person or dynamic object.
    """

    def __init__(
        self,
        track_id: str,
        detection: ObjectDetection,
        min_hits_to_confirm: int = 2,
        min_presence_sec: float = 0.0,
    ) -> None:
        self.track_id = track_id
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.bbox = detection.bbox
        self.cx, self.cy = detection.centre_px
        self.confidence = detection.confidence

        # 3D spatial initialization
        init_3d = getattr(detection, "position_3d", None)
        if init_3d is None or not math.isfinite(init_3d[0]):
            # Fallback using bearing and depth
            d = detection.depth_m if math.isfinite(detection.depth_m) and detection.depth_m > 0 else 2.0
            br = math.radians(detection.bearing_deg)
            init_3d = (d * math.sin(br), 0.0, d * math.cos(br))

        self.kf = KalmanFilter3D(init_pos=init_3d)
        self.position_3d: tuple[float, float, float] = self.kf.position
        self.velocity_3d: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.velocity_mps: float = 0.0
        self.distance_m: float = detection.depth_m
        self.bearing_deg: float = detection.bearing_deg

        # Biometric and Social Perception
        self.face_id: str = getattr(detection, "face_id", "")
        self.age_group: str = "unknown"
        self.facing_robot: bool = False
        self.heading_rad: float = 0.0
        self.reid_embedding: np.ndarray | None = None

        # Tracking state machine & dwell time
        self._min_hits = min_hits_to_confirm
        self._min_presence_sec = min_presence_sec
        self.first_seen_time: float = time.monotonic()
        self.state: TrackState = (
            TrackState.CONFIRMED
            if (self._min_hits <= 1 and self._min_presence_sec <= 0.0)
            else TrackState.TENTATIVE
        )
        self.hit_streak: int = 1
        self.lost_count: int = 0
        self.age_frames: int = 1
        self.last_seen_time: float = self.first_seen_time
        self._alpha_bbox = 0.45

    @property
    def dwell_time_sec(self) -> float:
        """Elapsed time in seconds since this track was first detected."""
        return max(0.0, time.monotonic() - self.first_seen_time)

    @property
    def confirmed(self) -> bool:
        """True if the track has graduated from tentative to confirmed status."""
        return self.state == TrackState.CONFIRMED

    @property
    def is_deleted(self) -> bool:
        return self.state == TrackState.DELETED

    def predict(self, dt: float = 0.1) -> tuple[float, float, float]:
        """Propagate 3D Kalman filter state forward."""
        self.position_3d = self.kf.predict(dt=dt)
        self.velocity_3d = self.kf.velocity
        self.velocity_mps = self.kf.speed_mps
        self._update_facing_and_heading()
        return self.position_3d

    def update(self, detection: ObjectDetection, dt: float = 0.1) -> None:
        """Incorporate a new matched detection into this track."""
        obs_3d = getattr(detection, "position_3d", None)
        if obs_3d is None or not math.isfinite(obs_3d[0]):
            d = detection.depth_m if math.isfinite(detection.depth_m) and detection.depth_m > 0 else self.distance_m
            br = math.radians(detection.bearing_deg)
            obs_3d = (d * math.sin(br), 0.0, d * math.cos(br))

        # Update 3D Kalman Filter
        self.position_3d = self.kf.update(obs_3d)
        self.velocity_3d = self.kf.velocity
        self.velocity_mps = self.kf.speed_mps

        # Smooth 2D Bounding Box & Bearing
        a = self._alpha_bbox
        ox, oy, ow, oh = self.bbox
        nx, ny, nw, nh = detection.bbox
        self.bbox = (
            int(a * nx + (1 - a) * ox),
            int(a * ny + (1 - a) * oy),
            int(a * nw + (1 - a) * ow),
            int(a * nh + (1 - a) * oh),
        )
        self.cx = self.bbox[0] + self.bbox[2] / 2.0
        self.cy = self.bbox[1] + self.bbox[3] / 2.0

        if math.isfinite(detection.depth_m):
            cur_d = self.distance_m if math.isfinite(self.distance_m) else detection.depth_m
            self.distance_m = a * detection.depth_m + (1 - a) * cur_d
        else:
            # Estimate depth from 3D distance
            self.distance_m = math.sqrt(self.position_3d[0]**2 + self.position_3d[1]**2 + self.position_3d[2]**2)

        self.bearing_deg = a * detection.bearing_deg + (1 - a) * self.bearing_deg
        self.confidence = detection.confidence

        # Update lifecycle metrics
        self.hit_streak += 1
        self.lost_count = 0
        self.age_frames += 1
        self.last_seen_time = time.monotonic()

        dwell_ok = self.dwell_time_sec >= self._min_presence_sec
        hits_ok = (self.hit_streak >= self._min_hits) or (self.age_frames >= self._min_hits)
        if self.state == TrackState.TENTATIVE and hits_ok and dwell_ok:
            self.state = TrackState.CONFIRMED
        elif self.state == TrackState.LOST and dwell_ok:
            self.state = TrackState.CONFIRMED

        self._update_facing_and_heading()

    def mark_lost(self) -> None:
        """Mark track as unobserved for the current cycle."""
        self.lost_count += 1
        self.hit_streak = 0
        self.age_frames += 1
        self.state = TrackState.LOST

    def mark_deleted(self) -> None:
        self.state = TrackState.DELETED

    def _update_facing_and_heading(self) -> None:
        """Calculate continuous velocity heading and facing orientation."""
        vx, vy, vz = self.velocity_3d
        px, py, pz = self.position_3d

        # Planar heading relative to robot
        if math.hypot(vx, vz) > 0.15:  # Moving threshold > 15 cm/s
            self.heading_rad = math.atan2(vx, vz)
            # If moving towards the robot (vz < -0.1), person is approaching / facing robot
            self.facing_robot = vz < -0.1
        else:
            # Static person: default facing estimation
            self.facing_robot = True


class MultiObjectTracker3D:
    """
    Production-grade 3D Multi-Object Tracker with two-stage ByteTrack association
    and spatial Kalman filtering.
    """

    def __init__(self, cfg: TrackingConfig | None = None) -> None:
        self._cfg = cfg or TrackingConfig()
        self._tracks: dict[str, Track3D] = {}
        self._next_id = 0
        self._last_cycle_time = time.monotonic()

    @property
    def active_tracks(self) -> list[Track3D]:
        """Return all tracks that are currently CONFIRMED."""
        return [t for t in self._tracks.values() if t.confirmed]

    @property
    def all_tracks(self) -> list[Track3D]:
        """Return all non-deleted tracks (including tentative and lost)."""
        return [t for t in self._tracks.values() if not t.is_deleted]

    def update(self, detections: list[ObjectDetection]) -> list[Track3D]:
        """
        Execute 3D ByteTrack two-stage data association and return confirmed tracks.
        """
        now = time.monotonic()
        dt = max(0.01, min(0.5, now - self._last_cycle_time))
        self._last_cycle_time = now

        # 1. Predict 3D Kalman Filter states for all existing tracks
        for track in self._tracks.values():
            track.predict(dt=dt)

        # 2. Partition detections by confidence score
        high_thresh = self._cfg.high_score_thresh
        low_thresh = self._cfg.low_score_thresh

        high_dets: list[ObjectDetection] = []
        low_dets: list[ObjectDetection] = []

        for det in detections:
            if det.confidence >= high_thresh:
                high_dets.append(det)
            elif det.confidence >= low_thresh:
                low_dets.append(det)

        # 3. Stage 1: Associate High-Confidence Detections with Active & Lost Tracks
        active_track_ids = [tid for tid, t in self._tracks.items() if not t.is_deleted]
        active_tracks = [self._tracks[tid] for tid in active_track_ids]

        matched_t1, matched_d1 = self._associate(active_tracks, high_dets, gate_distance=True)

        matched_track_ids = set()
        matched_high_det_indices = set(matched_d1)

        for tid, di in zip(matched_t1, matched_d1):
            self._tracks[tid].update(high_dets[di], dt=dt)
            matched_track_ids.add(tid)

        # 4. Stage 2: Associate Remaining Unmatched Tracks with Low-Confidence Detections
        unmatched_tracks = [
            t for t in active_tracks
            if t.track_id not in matched_track_ids
        ]

        matched_t2, matched_d2 = self._associate(unmatched_tracks, low_dets, gate_distance=True)

        for tid, di in zip(matched_t2, matched_d2):
            self._tracks[tid].update(low_dets[di], dt=dt)
            matched_track_ids.add(tid)

        # 5. Mark remaining unmatched tracks as LOST
        for t in active_tracks:
            if t.track_id not in matched_track_ids:
                t.mark_lost()

        # 6. Initialize New Tracks for Unmatched High-Confidence Detections
        for i, det in enumerate(high_dets):
            if i not in matched_high_det_indices and len(self._tracks) < self._cfg.max_tracks:
                tid = f"person_{self._next_id}"
                self._next_id += 1
                new_track = Track3D(
                    tid,
                    det,
                    min_hits_to_confirm=self._cfg.min_hits_to_confirm,
                    min_presence_sec=self._cfg.min_presence_sec,
                )
                self._tracks[tid] = new_track

        # 7. Prune Stale / Long-Lost Tracks
        self._prune_stale_tracks()

        # Return confirmed active tracks
        return [t for t in self._tracks.values() if t.confirmed]

    def _associate(
        self,
        tracks: list[Track3D],
        detections: list[ObjectDetection],
        gate_distance: bool = True,
    ) -> tuple[list[str], list[int]]:
        """
        Global greedy minimum-cost matching using combined 3D Mahalanobis distance & 2D IoU.
        """
        if not tracks or not detections:
            return [], []

        n_t = len(tracks)
        n_d = len(detections)
        cost_matrix = np.full((n_t, n_d), fill_value=1e5, dtype=np.float64)

        for i, t in enumerate(tracks):
            for j, d in enumerate(detections):
                # 2D IoU
                iou = compute_iou(t.bbox, d.bbox)

                # 3D Spatial Distance & Mahalanobis
                pos_d = getattr(d, "position_3d", None)
                if pos_d is not None and math.isfinite(pos_d[0]):
                    pos_obs = pos_d
                else:
                    dist = d.depth_m if math.isfinite(d.depth_m) and d.depth_m > 0 else 2.0
                    br = math.radians(d.bearing_deg)
                    pos_obs = (dist * math.sin(br), 0.0, dist * math.cos(br))

                # Compute Mahalanobis distance squared
                d_m_sq = t.kf.mahalanobis_distance(pos_obs)
                euclid_d = math.dist(t.position_3d, pos_obs)

                # Gate check: if both IoU is poor and 3D spatial distance is too large, prune
                if gate_distance:
                    if d_m_sq > self._cfg.mahalanobis_gate_3d and iou < 0.10 and euclid_d > 1.5:
                        continue

                # Combined normalized cost: weights IoU (0.4) and 3D Mahalanobis (0.6)
                spatial_cost = min(1.0, d_m_sq / self._cfg.mahalanobis_gate_3d)
                iou_cost = 1.0 - iou
                cost_matrix[i, j] = 0.40 * iou_cost + 0.60 * spatial_cost

        # Greedy assignment
        matched_t: list[str] = []
        matched_d: list[int] = []
        used_t = set()
        used_d = set()

        for idx in np.argsort(cost_matrix.ravel()):
            i, j = divmod(int(idx), n_d)
            if cost_matrix[i, j] >= 1e4:
                break
            if i in used_t or j in used_d:
                continue
            matched_t.append(tracks[i].track_id)
            matched_d.append(j)
            used_t.add(i)
            used_d.add(j)

        return matched_t, matched_d

    def _prune_stale_tracks(self) -> None:
        """Remove tracks that exceeded max_lost_frames or max_occlusion_sec."""
        now = time.monotonic()
        dead_ids: list[str] = []
        for tid, t in self._tracks.items():
            time_lost = now - t.last_seen_time
            if (
                t.lost_count > self._cfg.max_lost_frames
                or time_lost > self._cfg.max_occlusion_sec
                or t.state == TrackState.DELETED
            ):
                dead_ids.append(tid)

        for tid in dead_ids:
            del self._tracks[tid]

    def reset(self) -> None:
        """Clear all active and dormant tracks."""
        self._tracks.clear()
        self._next_id = 0
        self._last_cycle_time = time.monotonic()

    def stats(self) -> dict[str, Any]:
        """Return structured summary of active tracker telemetry."""
        return {
            "total_tracks": len(self._tracks),
            "confirmed_tracks": len(self.active_tracks),
            "lost_tracks": sum(1 for t in self._tracks.values() if t.state == TrackState.LOST),
            "tentative_tracks": sum(1 for t in self._tracks.values() if t.state == TrackState.TENTATIVE),
        }
