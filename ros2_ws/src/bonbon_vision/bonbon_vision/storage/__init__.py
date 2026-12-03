"""
bonbon_vision.storage
=====================
Smart Snapshot Engine, SQLite Detection Logging & Circular Storage Safeguards.
"""

from .snapshot_manager import SnapshotManager, SnapshotResult, DetectionEvent
from .snapshot_db import SnapshotDatabase
from .storage_guard import StorageGuard

__all__ = [
    "SnapshotManager",
    "SnapshotResult",
    "DetectionEvent",
    "SnapshotDatabase",
    "StorageGuard",
]
