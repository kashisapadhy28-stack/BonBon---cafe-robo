"""
bonbon_vision.diagnostics.vision_diagnostics
==============================================
ROS 2 Standard Diagnostics Aggregator & Perception Observability.

Publishes structured diagnostics to `/diagnostics` compliant with ROS 2
diagnostic_msgs/DiagnosticArray specifications.

Key Monitored Metrics:
----------------------
  1. Performance & Latency Percentiles (P50, P95, P99, Stage timings).
  2. Frame Throughput & Drop Rate (Nominal vs Measured FPS).
  3. Hardware Thermal Zone & Degradation Tier status.
  4. Camera Stream Health & Depth Validity fraction.
  5. Process Memory RSS & Memory Leak monitors.
"""

from __future__ import annotations

import logging
import os
import resource
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .thermal_watchdog import ThermalStatus, ThermalLevel

logger = logging.getLogger(__name__)

try:
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
    _HAS_DIAGNOSTIC_MSGS = True
except ImportError:
    DiagnosticArray = None
    DiagnosticStatus = None
    KeyValue = None
    _HAS_DIAGNOSTIC_MSGS = False


@dataclass
class PerceptionStats:
    total_frames_ingested: int = 0
    total_frames_processed: int = 0
    total_frames_dropped: int = 0
    current_fps: float = 0.0
    nominal_fps: float = 15.0
    cycle_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    preprocess_ms: float = 0.0
    detect_ms: float = 0.0
    tracking_ms: float = 0.0
    face_ms: float = 0.0
    depth_valid_pct: float = 100.0
    active_tier: str = "TIER_0_OPTIMAL"
    consecutive_timeouts: int = 0
    error_count: int = 0
    active_objects_count: int = 0
    active_tracks_count: int = 0
    recognized_faces_count: int = 0


class VisionDiagnostics:
    """
    Observability and standard diagnostic reporting engine for bonbon_vision.
    """

    def __init__(
        self,
        node_name: str = "bonbon_vision_node",
        hardware_id: str = "jetson_orin_perception",
        warn_latency_p95_ms: float = 50.0,
        crit_latency_p95_ms: float = 100.0,
    ) -> None:
        self.node_name = node_name
        self.hardware_id = hardware_id
        self.warn_latency_p95_ms = warn_latency_p95_ms
        self.crit_latency_p95_ms = crit_latency_p95_ms

        self.stats = PerceptionStats()
        self._start_time = time.time()
        self._initial_rss_mb = self._get_memory_rss_mb()

    # ── Memory Profiler ───────────────────────────────────────────────────────

    def _get_memory_rss_mb(self) -> float:
        """Returns Resident Set Size memory in Megabytes."""
        try:
            # resource.getrusage returns KB on Linux
            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(rss_kb / 1024.0, 2)
        except Exception:
            return 0.0

    # ── Update & Aggregation ──────────────────────────────────────────────────

    def update_metrics(
        self,
        cycle_ms: float,
        p50: float,
        p95: float,
        p99: float,
        ingested: int,
        processed: int,
        dropped: int,
        fps: float,
        tier_name: str,
        n_objects: int = 0,
        n_tracks: int = 0,
        n_faces: int = 0,
        depth_valid_pct: float = 100.0,
        timeouts: int = 0,
        errors: int = 0,
    ) -> None:
        self.stats.cycle_latency_ms = round(cycle_ms, 2)
        self.stats.p50_latency_ms = round(p50, 2)
        self.stats.p95_latency_ms = round(p95, 2)
        self.stats.p99_latency_ms = round(p99, 2)
        self.stats.total_frames_ingested = ingested
        self.stats.total_frames_processed = processed
        self.stats.total_frames_dropped = dropped
        self.stats.current_fps = round(fps, 1)
        self.stats.active_tier = tier_name
        self.stats.active_objects_count = n_objects
        self.stats.active_tracks_count = n_tracks
        self.stats.recognized_faces_count = n_faces
        self.stats.depth_valid_pct = round(depth_valid_pct, 1)
        self.stats.consecutive_timeouts = timeouts
        self.stats.error_count = errors

    def generate_summary(self, thermal_status: Optional[ThermalStatus] = None) -> dict[str, Any]:
        """Generates a comprehensive dictionary report of system perception health."""
        current_rss = self._get_memory_rss_mb()
        mem_growth = round(current_rss - self._initial_rss_mb, 2)
        uptime = round(time.time() - self._start_time, 1)

        # Determine diagnostic overall level
        diag_level = "OK"
        status_msg = "Pipeline healthy"

        if self.stats.p95_latency_ms >= self.crit_latency_p95_ms or self.stats.consecutive_timeouts >= 3:
            diag_level = "ERROR"
            status_msg = f"Critical latency spike (P95: {self.stats.p95_latency_ms}ms) or repeated timeouts"
        elif thermal_status and thermal_status.level == ThermalLevel.CRITICAL:
            diag_level = "ERROR"
            status_msg = thermal_status.message
        elif self.stats.p95_latency_ms >= self.warn_latency_p95_ms or (thermal_status and thermal_status.level == ThermalLevel.WARNING):
            diag_level = "WARN"
            status_msg = "Degraded performance or thermal warning active"

        return {
            "level": diag_level,
            "message": status_msg,
            "hardware_id": self.hardware_id,
            "uptime_sec": uptime,
            "memory_rss_mb": current_rss,
            "memory_growth_mb": mem_growth,
            "current_fps": self.stats.current_fps,
            "p50_latency_ms": self.stats.p50_latency_ms,
            "p95_latency_ms": self.stats.p95_latency_ms,
            "p99_latency_ms": self.stats.p99_latency_ms,
            "active_tier": self.stats.active_tier,
            "depth_valid_pct": self.stats.depth_valid_pct,
            "active_objects": self.stats.active_objects_count,
            "active_tracks": self.stats.active_tracks_count,
            "recognized_faces": self.stats.recognized_faces_count,
            "thermal_temp_c": thermal_status.max_temp_c if thermal_status else 45.0,
            "thermal_throttled": thermal_status.is_throttled if thermal_status else False,
            "consecutive_timeouts": self.stats.consecutive_timeouts,
            "error_count": self.stats.error_count,
        }

    def create_diagnostic_array(
        self,
        stamp_msg: Any = None,
        thermal_status: Optional[ThermalStatus] = None,
    ) -> Any:
        """Constructs a ROS 2 DiagnosticArray message."""
        if not _HAS_DIAGNOSTIC_MSGS:
            return self.generate_summary(thermal_status)

        summary = self.generate_summary(thermal_status)
        arr = DiagnosticArray()
        if stamp_msg is not None:
            arr.header.stamp = stamp_msg
        arr.header.frame_id = "base_link"

        status = DiagnosticStatus()
        status.name = f"{self.node_name}: Perception Pipeline"
        status.hardware_id = self.hardware_id

        # Level mapping
        if summary["level"] == "ERROR":
            status.level = DiagnosticStatus.ERROR
        elif summary["level"] == "WARN":
            status.level = DiagnosticStatus.WARN
        else:
            status.level = DiagnosticStatus.OK

        status.message = summary["message"]

        # Populate KeyValues
        kvs = [
            KeyValue(key="Current FPS", value=f"{summary['current_fps']:.1f}"),
            KeyValue(key="P50 Latency (ms)", value=f"{summary['p50_latency_ms']:.1f}"),
            KeyValue(key="P95 Latency (ms)", value=f"{summary['p95_latency_ms']:.1f}"),
            KeyValue(key="P99 Latency (ms)", value=f"{summary['p99_latency_ms']:.1f}"),
            KeyValue(key="Active Degradation Tier", value=str(summary["active_tier"])),
            KeyValue(key="Depth Validity (%)", value=f"{summary['depth_valid_pct']:.1f}"),
            KeyValue(key="Tracked Persons", value=str(summary["active_tracks"])),
            KeyValue(key="Memory RSS (MB)", value=f"{summary['memory_rss_mb']:.1f}"),
            KeyValue(key="Max Temperature (C)", value=f"{summary['thermal_temp_c']:.1f}"),
            KeyValue(key="Consecutive Timeouts", value=str(summary["consecutive_timeouts"])),
            KeyValue(key="Total Errors", value=str(summary["error_count"])),
        ]
        status.values = kvs
        arr.status.append(status)
        return arr
