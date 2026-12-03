"""
bonbon_vision.storage.snapshot_db
=================================
High-Performance, Thread-Safe SQLite Store for Person Detections & Snapshot Audit Logs.

100% Free, Local & Embedded (Zero Cloud / Zero API Cost).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .snapshot_manager import DetectionEvent

logger = logging.getLogger(__name__)

_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS person_detections (
    id              TEXT PRIMARY KEY,
    timestamp       REAL NOT NULL,
    track_id        TEXT NOT NULL,
    face_id         TEXT DEFAULT '',
    confidence      REAL DEFAULT 1.0,
    distance_m      REAL DEFAULT 0.0,
    bearing_deg     REAL DEFAULT 0.0,
    bbox_json       TEXT DEFAULT '[]',
    full_image_path TEXT DEFAULT '',
    crop_image_path TEXT DEFAULT '',
    metadata_json   TEXT DEFAULT '{}',
    created_at      REAL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_det_timestamp ON person_detections(timestamp);
CREATE INDEX IF NOT EXISTS idx_det_track_id ON person_detections(track_id);
CREATE INDEX IF NOT EXISTS idx_det_face_id ON person_detections(face_id);
"""


class SnapshotDatabase:
    """
    Thread-safe SQLite database manager for person detections and vision audit history.
    """

    def __init__(self, db_path: str = "/home/arc/bon_bon_2/saved_detections/detections.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._open()

    def _open(self) -> None:
        """Initialize database connection and schema."""
        try:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

            self._conn = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                isolation_level=None,  # autocommit
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(_SCHEMA)
            logger.info("snapshot_db=opened path=%s", self.db_path)
        except Exception as exc:
            logger.error("snapshot_db=open_failed path=%s error=%r", self.db_path, exc)
            self._conn = None

    def close(self) -> None:
        """Close database connection."""
        with self._lock:
            if self._conn:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    # ── Insertion ─────────────────────────────────────────────────────────────

    def insert_event(self, event: DetectionEvent) -> bool:
        """Insert a single detection event into SQLite."""
        if not self._conn:
            return False

        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO person_detections (
                        id, timestamp, track_id, face_id, confidence,
                        distance_m, bearing_deg, bbox_json, full_image_path,
                        crop_image_path, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.timestamp,
                        str(event.track_id),
                        str(event.face_id),
                        float(event.confidence),
                        float(event.distance_m),
                        float(event.bearing_deg),
                        json.dumps(list(event.bbox)),
                        str(event.full_image_path),
                        str(event.crop_image_path),
                        json.dumps(event.metadata or {}),
                        time.time(),
                    ),
                )
                return True
            except Exception as exc:
                logger.warning("snapshot_db=insert_failed id=%s error=%r", event.event_id, exc)
                return False

    def insert_events(self, events: list[DetectionEvent]) -> int:
        """Bulk insert detection events."""
        if not self._conn or not events:
            return 0

        inserted = 0
        with self._lock:
            for event in events:
                try:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO person_detections (
                            id, timestamp, track_id, face_id, confidence,
                            distance_m, bearing_deg, bbox_json, full_image_path,
                            crop_image_path, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event.event_id,
                            event.timestamp,
                            str(event.track_id),
                            str(event.face_id),
                            float(event.confidence),
                            float(event.distance_m),
                            float(event.bearing_deg),
                            json.dumps(list(event.bbox)),
                            str(event.full_image_path),
                            str(event.crop_image_path),
                            json.dumps(event.metadata or {}),
                            time.time(),
                        ),
                    )
                    inserted += 1
                except Exception as exc:
                    logger.warning("snapshot_db=bulk_insert_failed id=%s error=%r", event.event_id, exc)
        return inserted

    # ── Queries ───────────────────────────────────────────────────────────────

    def get_recent_detections(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Retrieve recent detections in reverse chronological order."""
        if not self._conn:
            return []

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT * FROM person_detections
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
            rows = cur.fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_detections_by_track(self, track_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Find all detection events for a specific track ID."""
        if not self._conn:
            return []

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT * FROM person_detections
                WHERE track_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (str(track_id), limit),
            )
            return [self._row_to_dict(r) for r in cur.fetchall()]

    def get_detections_by_face(self, face_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Find all detection events for a recognized person name/face ID."""
        if not self._conn:
            return []

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT * FROM person_detections
                WHERE face_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (str(face_id), limit),
            )
            return [self._row_to_dict(r) for r in cur.fetchall()]

    def get_detections_in_time_range(
        self, start_ts: float, end_ts: float, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Query detections between start and end timestamps."""
        if not self._conn:
            return []

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT * FROM person_detections
                WHERE timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp ASC
                LIMIT ?
                """,
                (start_ts, end_ts, limit),
            )
            return [self._row_to_dict(r) for r in cur.fetchall()]

    def total_records(self) -> int:
        """Count total detection events in the database."""
        if not self._conn:
            return 0

        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM person_detections")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    # ── Deletion & Cleanup ────────────────────────────────────────────────────

    def delete_older_than(self, cutoff_timestamp: float) -> list[str]:
        """
        Delete database records older than cutoff_timestamp.
        Returns a list of image file paths (full and crops) that were linked to deleted rows.
        """
        if not self._conn:
            return []

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT full_image_path, crop_image_path FROM person_detections
                WHERE timestamp < ?
                """,
                (cutoff_timestamp,),
            )
            rows = cur.fetchall()
            files_to_delete: list[str] = []
            for r in rows:
                if r["full_image_path"]:
                    files_to_delete.append(r["full_image_path"])
                if r["crop_image_path"]:
                    files_to_delete.append(r["crop_image_path"])

            self._conn.execute(
                "DELETE FROM person_detections WHERE timestamp < ?",
                (cutoff_timestamp,),
            )
            logger.info(
                "snapshot_db=deleted_stale cutoff=%.2f rows=%d files=%d",
                cutoff_timestamp,
                len(rows),
                len(files_to_delete),
            )
            return files_to_delete

    def delete_oldest_n(self, count: int) -> list[str]:
        """
        Delete the N oldest records (used for FIFO circular buffer quota enforcement).
        Returns the list of associated image file paths.
        """
        if not self._conn or count <= 0:
            return []

        with self._lock:
            cur = self._conn.execute(
                """
                SELECT id, full_image_path, crop_image_path FROM person_detections
                ORDER BY timestamp ASC
                LIMIT ?
                """,
                (count,),
            )
            rows = cur.fetchall()
            if not rows:
                return []

            ids_to_del = [r["id"] for r in rows]
            files_to_del: list[str] = []
            for r in rows:
                if r["full_image_path"]:
                    files_to_del.append(r["full_image_path"])
                if r["crop_image_path"]:
                    files_to_del.append(r["crop_image_path"])

            placeholders = ",".join("?" for _ in ids_to_del)
            self._conn.execute(
                f"DELETE FROM person_detections WHERE id IN ({placeholders})",
                ids_to_del,
            )
            logger.info("snapshot_db=deleted_oldest count=%d files=%d", len(rows), len(files_to_del))
            return files_to_del

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        if "bbox_json" in d and isinstance(d["bbox_json"], str):
            try:
                d["bbox"] = json.loads(d["bbox_json"])
            except Exception:
                d["bbox"] = []
        if "metadata_json" in d and isinstance(d["metadata_json"], str):
            try:
                d["metadata"] = json.loads(d["metadata_json"])
            except Exception:
                d["metadata"] = {}
        return d
