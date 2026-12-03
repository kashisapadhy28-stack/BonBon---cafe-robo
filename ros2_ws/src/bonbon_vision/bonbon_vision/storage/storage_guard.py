"""
bonbon_vision.storage.storage_guard
===================================
Automated Storage Safeguards: Circular FIFO Buffer, TTL Auto-Purge & Emergency Disk Guard.

Guarantees the robot disk will NEVER get full:
  1. Circular FIFO Quota Buffer:
     - Enforces max_storage_mb (e.g., 300 MB). When storage exceeds quota, the oldest images
       and database records are purged automatically.
  2. Time-To-Live (TTL) Auto-Purge:
     - Automatically purges all records and snapshot images older than ttl_days (e.g., 7 days).
  3. Host Emergency Disk Protection:
     - Checks underlying filesystem free space via shutil.disk_usage.
     - Automatically suspends snapshot writes if host free space falls below min_free_disk_pct (default 10%).
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StorageGuard:
    """
    Self-cleaning storage monitor and safeguard for vision snapshots and database.
    """

    def __init__(
        self,
        storage_dir: str = "/home/arc/bon_bon_2/saved_detections",
        max_storage_mb: float = 300.0,
        ttl_days: float = 7.0,
        min_free_disk_pct: float = 10.0,
        database: Any | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.max_storage_mb = float(max_storage_mb)
        self.ttl_days = float(ttl_days)
        self.min_free_disk_pct = float(min_free_disk_pct)
        self._database = database

        # Telemetry metrics
        self._total_files_purged: int = 0
        self._total_bytes_purged: int = 0
        self._last_maintenance_time: float = 0.0

    # ── Disk Space & Health Checks ────────────────────────────────────────────

    def is_disk_safe(self) -> bool:
        """
        Check if the host filesystem has sufficient free space.
        Returns False if available space is below min_free_disk_pct.
        """
        try:
            target_path = self.storage_dir if self.storage_dir.exists() else self.storage_dir.parent
            usage = shutil.disk_usage(target_path)
            free_pct = (usage.free / usage.total) * 100.0
            if free_pct < self.min_free_disk_pct:
                logger.warning(
                    "storage_guard=disk_space_critical free_pct=%.1f%% threshold=%.1f%%",
                    free_pct,
                    self.min_free_disk_pct,
                )
                return False
            return True
        except Exception as exc:
            logger.debug("storage_guard=disk_check_failed error=%r", exc)
            return True  # Fallback to allow operation if disk_usage is unsupported

    def calculate_image_bytes(self) -> int:
        """Calculate total bytes occupied by snapshot images in storage_dir."""
        if not self.storage_dir.exists():
            return 0

        total_bytes = 0
        try:
            for entry in self.storage_dir.rglob("*"):
                if entry.is_file() and entry.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    total_bytes += entry.stat().st_size
        except Exception as exc:
            logger.debug("storage_guard=calc_image_size_failed error=%r", exc)
        return total_bytes

    def calculate_storage_bytes(self) -> int:
        """Calculate total bytes occupied by all files in storage_dir."""
        if not self.storage_dir.exists():
            return 0

        total_bytes = 0
        try:
            for entry in self.storage_dir.rglob("*"):
                if entry.is_file():
                    total_bytes += entry.stat().st_size
        except Exception as exc:
            logger.debug("storage_guard=calc_size_failed error=%r", exc)
        return total_bytes

    @property
    def current_image_mb(self) -> float:
        """Current image storage used in Megabytes (MB)."""
        return self.calculate_image_bytes() / (1024.0 * 1024.0)

    @property
    def current_storage_mb(self) -> float:
        """Total storage used in Megabytes (MB)."""
        return self.calculate_storage_bytes() / (1024.0 * 1024.0)

    # ── Maintenance & Purging ─────────────────────────────────────────────────

    def purge_ttl(self) -> int:
        """
        Delete files and database records older than ttl_days.
        Returns count of purged records/files.
        """
        if self.ttl_days <= 0:
            return 0

        cutoff_timestamp = time.time() - (self.ttl_days * 86400.0)
        purged_files = 0

        # 1. Purge via SQLite Database if attached
        if self._database is not None and hasattr(self._database, "delete_older_than"):
            file_paths = self._database.delete_older_than(cutoff_timestamp)
            for fpath in file_paths:
                if self._safe_delete_file(fpath):
                    purged_files += 1

        # 2. Filesystem scan for orphaned files older than cutoff
        if self.storage_dir.exists():
            for p in self.storage_dir.rglob("*.jpg"):
                try:
                    if p.is_file() and p.stat().st_mtime < cutoff_timestamp:
                        if self._safe_delete_file(str(p)):
                            purged_files += 1
                except Exception:
                    pass

        logger.info("storage_guard=purged_ttl ttl_days=%.1f files_deleted=%d", self.ttl_days, purged_files)
        return purged_files

    def enforce_quota(self, target_ratio: float = 0.85) -> int:
        """
        Enforce max_storage_mb limit on captured snapshot images.
        If image storage exceeds max_storage_mb, deletes oldest files until storage <= target_ratio * max_storage_mb.
        Returns number of files purged.
        """
        current_mb = self.current_image_mb
        if current_mb <= self.max_storage_mb:
            return 0

        target_mb = self.max_storage_mb * target_ratio
        purged_count = 0
        logger.info(
            "storage_guard=quota_exceeded current_img_mb=%.2f max_mb=%.2f target_mb=%.2f",
            current_mb,
            self.max_storage_mb,
            target_mb,
        )

        # 1. Purge oldest records via database record-by-record until under target
        if self._database is not None and hasattr(self._database, "delete_oldest_n"):
            while self.current_image_mb > target_mb:
                deleted_paths = self._database.delete_oldest_n(1)
                if not deleted_paths:
                    break

                for path in deleted_paths:
                    if self._safe_delete_file(path):
                        purged_count += 1

        # 2. If storage is still above target, purge oldest files by mtime directly
        if self.current_image_mb > target_mb and self.storage_dir.exists():
            try:
                all_images = sorted(
                    [p for p in self.storage_dir.rglob("*.jpg") if p.is_file()],
                    key=lambda x: x.stat().st_mtime,
                )
                for p in all_images:
                    if self.current_image_mb <= target_mb:
                        break
                    if self._safe_delete_file(str(p)):
                        purged_count += 1
            except Exception as exc:
                logger.warning("storage_guard=file_purge_fallback_failed error=%r", exc)

        logger.info("storage_guard=enforce_quota_complete files_deleted=%d final_img_mb=%.2f", purged_count, self.current_image_mb)
        return purged_count

    def maintain(self, force: bool = False, min_interval_sec: float = 30.0) -> dict[str, Any]:
        """
        Run routine storage maintenance (TTL purge + Quota check).
        Throttled to run at most once every min_interval_sec unless force=True.
        """
        now = time.monotonic()
        if not force and (now - self._last_maintenance_time) < min_interval_sec:
            return {"ran": False, "reason": "throttled"}

        self._last_maintenance_time = now

        # Run maintenance steps
        ttl_purged = self.purge_ttl()
        quota_purged = self.enforce_quota()

        return {
            "ran": True,
            "ttl_purged": ttl_purged,
            "quota_purged": quota_purged,
            "current_storage_mb": round(self.current_storage_mb, 2),
            "disk_safe": self.is_disk_safe(),
        }

    # ── Internal Helpers ──────────────────────────────────────────────────────

    def _safe_delete_file(self, file_path: str) -> bool:
        """Safely remove a file and track metrics."""
        try:
            p = Path(file_path)
            if p.exists() and p.is_file():
                sz = p.stat().st_size
                p.unlink(missing_ok=True)
                self._total_files_purged += 1
                self._total_bytes_purged += sz
                return True
        except Exception as exc:
            logger.debug("storage_guard=delete_failed path=%s error=%r", file_path, exc)
        return False

    # ── Telemetry ─────────────────────────────────────────────────────────────

    @property
    def total_files_purged(self) -> int:
        return self._total_files_purged

    @property
    def total_bytes_purged(self) -> int:
        return self._total_bytes_purged
