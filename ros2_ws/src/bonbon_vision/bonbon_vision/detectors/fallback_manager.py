"""
bonbon_vision.detectors.fallback_manager
=========================================
Dynamic multi-tier degradation and automatic recovery state machine.

Degradation Tiers:
------------------
  - TIER_0_OPTIMAL    : Primary GPU TensorRT acceleration at full target frame rate.
  - TIER_1_THROTTLED  : GPU TensorRT at reduced rate (e.g. 50% FPS) during thermal warning.
  - TIER_2_CPU_FALLBACK: ONNXRuntime / OpenVINO / CPU detector when GPU stalls or fails.
  - TIER_3_DEGRADED   : Fallback bounding boxes / motion estimation when model fails.
  - TIER_4_FAULT      : Safe fault state emitting empty detections and raising alarm.

Features:
  - Automatic escalation & recovery: climbs back up tiers after consecutive healthy cycles.
  - Latency percentiles tracking: P50, P95, P99 sliding-window telemetry.
"""

from __future__ import annotations

import collections
import logging
import threading
from enum import IntEnum
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class DegradationTier(IntEnum):
    """Hierarchical degradation levels."""
    TIER_0_OPTIMAL = 0
    TIER_1_THROTTLED = 1
    TIER_2_CPU_FALLBACK = 2
    TIER_3_DEGRADED = 3
    TIER_4_FAULT = 4


class LatencyTracker:
    """Sliding-window latency statistics tracker for percentile telemetry."""

    def __init__(self, window_size: int = 100) -> None:
        self._window: collections.deque[float] = collections.deque(maxlen=window_size)
        self._lock = threading.RLock()

    def record(self, latency_ms: float) -> None:
        if latency_ms > 0 and np.isfinite(latency_ms):
            with self._lock:
                self._window.append(latency_ms)

    def get_percentiles(self) -> tuple[float, float, float]:
        """Return (P50, P95, P99) in milliseconds."""
        with self._lock:
            if not self._window:
                return (0.0, 0.0, 0.0)
            arr = np.array(self._window)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
            return (p50, p95, p99)

    def reset(self) -> None:
        with self._lock:
            self._window.clear()


class FallbackManager:
    """
    Manages multi-tier hardware degradation, thermal throttling, and automatic recovery.
    """

    def __init__(
        self,
        max_timeouts: int = 3,
        max_errors: int = 3,
        recovery_cycles: int = 10,
        enable_auto_recovery: bool = True,
    ) -> None:
        self._max_timeouts = max_timeouts
        self._max_errors = max_errors
        self._recovery_cycles = recovery_cycles
        self._enable_auto_recovery = enable_auto_recovery

        self._tier: DegradationTier = DegradationTier.TIER_0_OPTIMAL
        self._consecutive_timeouts: int = 0
        self._consecutive_errors: int = 0
        self._consecutive_successes: int = 0
        self._thermal_throttled: bool = False
        self._total_inferences: int = 0
        self._total_timeouts: int = 0
        self._total_errors: int = 0

        self._latency_tracker = LatencyTracker(window_size=100)
        self._lock = threading.RLock()

    # ── State Inspection ──────────────────────────────────────────────────────

    @property
    def tier(self) -> DegradationTier:
        with self._lock:
            return self._tier

    @property
    def tier_name(self) -> str:
        with self._lock:
            return self._tier.name

    @property
    def is_degraded(self) -> bool:
        with self._lock:
            return self._tier in (
                DegradationTier.TIER_2_CPU_FALLBACK,
                DegradationTier.TIER_3_DEGRADED,
                DegradationTier.TIER_4_FAULT,
            )

    @property
    def is_fault(self) -> bool:
        with self._lock:
            return self._tier == DegradationTier.TIER_4_FAULT

    @property
    def percentiles(self) -> tuple[float, float, float]:
        return self._latency_tracker.get_percentiles()

    # ── Lifecycle & Telemetry Hooks ───────────────────────────────────────────

    def record_success(self, latency_ms: float) -> None:
        """Record successful inference cycle."""
        with self._lock:
            self._total_inferences += 1
            self._consecutive_timeouts = 0
            self._consecutive_errors = 0
            self._consecutive_successes += 1
            self._latency_tracker.record(latency_ms)

            # Auto-recovery: step tier back up towards optimal if sustained success
            if (
                self._enable_auto_recovery
                and self._tier in (DegradationTier.TIER_2_CPU_FALLBACK, DegradationTier.TIER_3_DEGRADED)
                and self._consecutive_successes >= self._recovery_cycles
            ):
                old_tier = self._tier
                if self._tier == DegradationTier.TIER_3_DEGRADED:
                    self._tier = DegradationTier.TIER_2_CPU_FALLBACK
                else:
                    self._tier = (
                        DegradationTier.TIER_1_THROTTLED
                        if self._thermal_throttled
                        else DegradationTier.TIER_0_OPTIMAL
                    )
                self._consecutive_successes = 0
                logger.info(
                    "stage=fallback_manager event=auto_recovery old_tier=%s new_tier=%s",
                    old_tier.name,
                    self._tier.name,
                )

    def record_timeout(self, elapsed_ms: float) -> DegradationTier:
        """Record an inference timeout and transition down tier if thresholds exceeded."""
        with self._lock:
            self._total_timeouts += 1
            self._consecutive_timeouts += 1
            self._consecutive_successes = 0
            self._latency_tracker.record(elapsed_ms)

            old_tier = self._tier
            if self._consecutive_timeouts >= self._max_timeouts:
                if self._tier == DegradationTier.TIER_0_OPTIMAL or self._tier == DegradationTier.TIER_1_THROTTLED:
                    self._tier = DegradationTier.TIER_2_CPU_FALLBACK
                    self._consecutive_timeouts = 0
                elif self._tier == DegradationTier.TIER_2_CPU_FALLBACK:
                    self._tier = DegradationTier.TIER_3_DEGRADED
                    self._consecutive_timeouts = 0
                elif self._tier == DegradationTier.TIER_3_DEGRADED:
                    self._tier = DegradationTier.TIER_4_FAULT
                    self._consecutive_timeouts = 0

                logger.warning(
                    "stage=fallback_manager event=timeout_degrade consecutive=%d old_tier=%s new_tier=%s",
                    self._consecutive_timeouts,
                    old_tier.name,
                    self._tier.name,
                )
            return self._tier

    def record_error(self, error_msg: str, elapsed_ms: float = 0.0) -> DegradationTier:
        """Record inference exception and transition down tier."""
        with self._lock:
            self._total_errors += 1
            self._consecutive_errors += 1
            self._consecutive_successes = 0
            if elapsed_ms > 0:
                self._latency_tracker.record(elapsed_ms)

            old_tier = self._tier
            if self._consecutive_errors >= self._max_errors:
                if self._tier in (DegradationTier.TIER_0_OPTIMAL, DegradationTier.TIER_1_THROTTLED):
                    self._tier = DegradationTier.TIER_2_CPU_FALLBACK
                    self._consecutive_errors = 0
                elif self._tier == DegradationTier.TIER_2_CPU_FALLBACK:
                    self._tier = DegradationTier.TIER_3_DEGRADED
                    self._consecutive_errors = 0
                elif self._tier == DegradationTier.TIER_3_DEGRADED:
                    self._tier = DegradationTier.TIER_4_FAULT
                    self._consecutive_errors = 0

                logger.error(
                    "stage=fallback_manager event=error_degrade error=%r old_tier=%s new_tier=%s",
                    error_msg,
                    old_tier.name,
                    self._tier.name,
                )
            return self._tier

    def trigger_thermal_throttle(self, throttled: bool) -> None:
        """Trigger or clear Jetson hardware thermal throttling tier."""
        with self._lock:
            self._thermal_throttled = throttled
            if throttled and self._tier == DegradationTier.TIER_0_OPTIMAL:
                self._tier = DegradationTier.TIER_1_THROTTLED
                logger.warning("stage=fallback_manager event=thermal_throttled new_tier=TIER_1_THROTTLED")
            elif not throttled and self._tier == DegradationTier.TIER_1_THROTTLED:
                self._tier = DegradationTier.TIER_0_OPTIMAL
                logger.info("stage=fallback_manager event=thermal_normalized new_tier=TIER_0_OPTIMAL")

    def reset(self) -> None:
        """Explicitly reset state to TIER_0_OPTIMAL."""
        with self._lock:
            self._tier = DegradationTier.TIER_0_OPTIMAL
            self._consecutive_timeouts = 0
            self._consecutive_errors = 0
            self._consecutive_successes = 0
            self._thermal_throttled = False
            self._latency_tracker.reset()

    def stats(self) -> dict[str, Any]:
        """Return structured summary dict."""
        with self._lock:
            p50, p95, p99 = self.percentiles
            return {
                "tier": int(self._tier),
                "tier_name": self._tier.name,
                "is_degraded": self.is_degraded,
                "is_fault": self.is_fault,
                "total_inferences": self._total_inferences,
                "total_timeouts": self._total_timeouts,
                "total_errors": self._total_errors,
                "consecutive_timeouts": self._consecutive_timeouts,
                "consecutive_errors": self._consecutive_errors,
                "p50_ms": p50,
                "p95_ms": p95,
                "p99_ms": p99,
            }
