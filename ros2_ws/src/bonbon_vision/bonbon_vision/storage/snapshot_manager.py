"""
bonbon_vision.storage.snapshot_manager
======================================
Smart Snapshot Engine with Per-Person Cooldown, Async Compression & Zero Vision Latency.

Features:
  1. Per-Person Cooldown Tracker:
     - Suppresses duplicate bursts for the same track ID within cooldown_sec (e.g., 5.0s).
  2. Non-blocking Asynchronous I/O:
     - Worker ThreadPoolExecutor processes JPEG compression and disk writes without blocking 
       the real-time vision node detection loop.
  3. High-Efficiency Compression:
     - Configurable JPEG quality (default 85%, ~50-80 KB per image).
  4. Dual-Save Support:
     - Full scene frame + cropped person/face ROI.
  5. Privacy-Aware:
     - Integrates PrivacyGuard to blur/anonymize faces if privacy mode is active.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SnapshotConfig:
    """Configuration for smart snapshot capturing."""

    enabled: bool = True
    storage_dir: str = "/home/arc/bon_bon_2/saved_detections"
    cooldown_sec: float = 5.0
    max_storage_mb: float = 300.0
    save_crops: bool = True
    save_full_frame: bool = True
    jpeg_quality: int = 85
    ttl_days: float = 7.0
    anonymize_if_privacy: bool = True

    def validate(self) -> None:
        if self.cooldown_sec < 0:
            raise ValueError(f"cooldown_sec must be non-negative, got {self.cooldown_sec}")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {self.jpeg_quality}")
        if self.max_storage_mb <= 0:
            raise ValueError(f"max_storage_mb must be > 0, got {self.max_storage_mb}")


@dataclass
class DetectionEvent:
    """Metadata representing a single captured detection event."""

    event_id: str
    timestamp: float
    track_id: str
    face_id: str = ""
    confidence: float = 1.0
    distance_m: float = 0.0
    bearing_deg: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    full_image_path: str = ""
    crop_image_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SnapshotResult:
    """Summary output of a snapshot processing cycle."""

    captured_events: list[DetectionEvent] = field(default_factory=list)
    throttled_tracks: list[str] = field(default_factory=list)
    processing_ms: float = 0.0
    skipped_disabled: bool = False


class SnapshotManager:
    """
    Thread-safe Smart Snapshot Engine with per-person cooldown and async I/O.
    """

    def __init__(
        self,
        config: SnapshotConfig | None = None,
        privacy_guard: Any | None = None,
        database: Any | None = None,
    ) -> None:
        self.config = config or SnapshotConfig()
        self.config.validate()
        self._privacy_guard = privacy_guard
        self._database = database

        # Cooldown state: track_id -> last_capture_monotonic_timestamp
        self._last_capture_times: dict[str, float] = {}

        # Worker thread for non-blocking I/O
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot_io_worker")

        # Telemetry metrics
        self._total_saved: int = 0
        self._total_throttled: int = 0
        self._is_active: bool = True

        # Storage safeguard and self-cleaning monitor
        self._storage_guard = None
        if self.config.enabled:
            self._init_dirs()
            if self._database is None:
                from .snapshot_db import SnapshotDatabase
                db_file = os.path.join(self.config.storage_dir, "detections.db")
                try:
                    self._database = SnapshotDatabase(db_file)
                except Exception as exc:
                    logger.warning("stage=snapshot_init event=db_init_failed error=%r", str(exc))

            from .storage_guard import StorageGuard
            self._storage_guard = StorageGuard(
                storage_dir=self.config.storage_dir,
                max_storage_mb=self.config.max_storage_mb,
                ttl_days=self.config.ttl_days,
                database=self._database,
            )

    def _init_dirs(self) -> None:
        try:
            base_dir = Path(self.config.storage_dir)
            (base_dir / "full_frames").mkdir(parents=True, exist_ok=True)
            if self.config.save_crops:
                (base_dir / "crops").mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning("stage=snapshot_init event=mkdir_failed error=%r", str(exc))

    # ── Public API ────────────────────────────────────────────────────────────

    def should_capture(self, track_id: str, now: float | None = None) -> bool:
        """
        Check if a track ID has passed its cooldown period and disk space is safe.
        """
        if not self.config.enabled:
            return False

        # Emergency host disk space check
        if self._storage_guard is not None and not self._storage_guard.is_disk_safe():
            return False
        
        current_time = time.monotonic() if now is None else now
        last_time = self._last_capture_times.get(track_id)

        if last_time is None:
            return True

        return (current_time - last_time) >= self.config.cooldown_sec

    def process_detections(
        self,
        bgr_frame: np.ndarray,
        confirmed_tracks: Sequence[Any],
        face_result: Any | None = None,
        async_save: bool = True,
    ) -> SnapshotResult:
        """
        Evaluate tracks, enforce cooldowns, and trigger async saving of eligible persons.
        """
        t0 = time.monotonic()
        res = SnapshotResult()

        if not self.config.enabled or not self._is_active:
            res.skipped_disabled = True
            return res

        if bgr_frame is None or bgr_frame.size == 0 or not confirmed_tracks:
            return res

        eligible_tracks = []
        now_mono = time.monotonic()
        now_wall = time.time()

        for track in confirmed_tracks:
            track_id = str(getattr(track, "track_id", ""))
            if not track_id:
                continue

            if self.should_capture(track_id, now_mono):
                self._last_capture_times[track_id] = now_mono
                eligible_tracks.append((track_id, track))
            else:
                self._total_throttled += 1
                res.throttled_tracks.append(track_id)

        if not eligible_tracks:
            res.processing_ms = (time.monotonic() - t0) * 1000
            return res

        # Frame copy for background thread
        frame_copy = bgr_frame.copy()

        # Extract face bboxes for privacy anonymization if available
        face_boxes = []
        if face_result and hasattr(face_result, "faces"):
            face_boxes = [f.bbox for f in face_result.faces if hasattr(f, "bbox")]

        if async_save:
            # Submit to background executor
            self._executor.submit(
                self._save_eligible_worker,
                frame_copy,
                eligible_tracks,
                face_boxes,
                now_wall,
            )
        else:
            events = self._save_eligible_worker(
                frame_copy,
                eligible_tracks,
                face_boxes,
                now_wall,
            )
            res.captured_events = events

        res.processing_ms = (time.monotonic() - t0) * 1000
        return res

    # ── Background Worker ─────────────────────────────────────────────────────

    def _save_eligible_worker(
        self,
        frame: np.ndarray,
        eligible_tracks: list[tuple[str, Any]],
        face_boxes: list[tuple[int, int, int, int]],
        timestamp: float,
    ) -> list[DetectionEvent]:
        """Runs in background thread to compress and write images to disk."""
        events: list[DetectionEvent] = []
        base_dir = Path(self.config.storage_dir)

        # Anonymize frame if privacy guard is configured and active
        save_frame = frame
        if self.config.anonymize_if_privacy and self._privacy_guard is not None:
            try:
                save_frame = self._privacy_guard.anonymise(frame.copy(), face_boxes)
            except Exception as exc:
                logger.debug("privacy_guard anonymise failed: %s", exc)
                save_frame = frame

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]

        for track_id, track in eligible_tracks:
            event_id = f"snap_trk{track_id}_{int(timestamp * 1000)}"
            full_img_path = ""
            crop_img_path = ""

            # 1. Save Full Frame
            if self.config.save_full_frame:
                full_name = f"{event_id}_full.jpg"
                full_path = base_dir / "full_frames" / full_name
                try:
                    success, buf = cv2.imencode(".jpg", save_frame, encode_params)
                    if success:
                        with open(full_path, "wb") as f:
                            f.write(buf)
                        full_img_path = str(full_path)
                except Exception as exc:
                    logger.warning("Failed saving full frame %s: %r", full_path, exc)

            # 2. Save Person Crop
            bbox = getattr(track, "bbox", (0, 0, 0, 0))
            if self.config.save_crops and bbox and len(bbox) == 4:
                x, y, w, h = [int(v) for v in bbox]
                H, W = frame.shape[:2]
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(W, x + w)
                y2 = min(H, y + h)

                if (x2 > x1) and (y2 > y1):
                    crop = save_frame[y1:y2, x1:x2]
                    crop_name = f"{event_id}_crop.jpg"
                    crop_path = base_dir / "crops" / crop_name
                    try:
                        success, buf = cv2.imencode(".jpg", crop, encode_params)
                        if success:
                            with open(crop_path, "wb") as f:
                                f.write(buf)
                            crop_img_path = str(crop_path)
                    except Exception as exc:
                        logger.warning("Failed saving crop %s: %r", crop_path, exc)

            # Create event metadata
            face_id = str(getattr(track, "face_id", ""))
            distance = float(getattr(track, "distance_m", 0.0))
            bearing = float(getattr(track, "bearing_deg", 0.0))
            conf = float(getattr(track, "confidence", 1.0))

            event = DetectionEvent(
                event_id=event_id,
                timestamp=timestamp,
                track_id=track_id,
                face_id=face_id,
                confidence=conf,
                distance_m=distance,
                bearing_deg=bearing,
                bbox=tuple(bbox) if len(bbox) == 4 else (0, 0, 0, 0),
                full_image_path=full_img_path,
                crop_image_path=crop_img_path,
                metadata={
                    "age_group": str(getattr(track, "age_group", "unknown")),
                    "facing_robot": bool(getattr(track, "facing_robot", False)),
                },
            )
            events.append(event)
            self._total_saved += 1
            logger.info(
                "snapshot=saved event_id=%s track_id=%s face_id=%r dist=%.2fm full=%s crop=%s",
                event_id,
                track_id,
                face_id,
                distance,
                bool(full_img_path),
                bool(crop_img_path),
            )

        # Auto-insert into database if available
        if self._database is not None and events:
            try:
                self._database.insert_events(events)
            except Exception as exc:
                logger.warning("stage=snapshot_worker event=db_insert_failed error=%r", str(exc))

        # Run storage guard self-cleaning maintenance
        if self._storage_guard is not None:
            try:
                self._storage_guard.maintain(force=False)
            except Exception as exc:
                logger.debug("stage=snapshot_worker event=maintain_failed error=%r", str(exc))

        return events

    # ── Lifecycle & Diagnostics ───────────────────────────────────────────────

    @property
    def total_saved(self) -> int:
        return self._total_saved

    @property
    def total_throttled(self) -> int:
        return self._total_throttled

    @property
    def database(self) -> Any | None:
        return self._database

    @property
    def storage_guard(self) -> Any | None:
        return self._storage_guard

    def reset_cooldown(self, track_id: str | None = None) -> None:
        """Reset cooldown timers."""
        if track_id is not None:
            self._last_capture_times.pop(track_id, None)
        else:
            self._last_capture_times.clear()

    def shutdown(self, wait: bool = False) -> None:
        """Shut down background executor and close database."""
        self._is_active = False
        self._executor.shutdown(wait=wait)
        if self._database is not None:
            try:
                self._database.close()
            except Exception:
                pass
        logger.info("SnapshotManager background worker shut down successfully.")
