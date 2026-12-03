"""
Unit tests for FallbackManager and LatencyTracker (Phase 2).
"""

import numpy as np
import pytest

from bonbon_vision.config.vision_config import DetectorConfig
from bonbon_vision.detectors.base_detector import BaseDetector, ObjectDetection
from bonbon_vision.detectors.fallback_manager import DegradationTier, FallbackManager, LatencyTracker
from bonbon_vision.detectors.mock_detector import MockDetector


class TestLatencyTracker:
    def test_empty_tracker(self):
        tracker = LatencyTracker(window_size=10)
        assert tracker.get_percentiles() == (0.0, 0.0, 0.0)

    def test_percentile_calculations(self):
        tracker = LatencyTracker(window_size=100)
        # Record values 1 to 100
        for i in range(1, 101):
            tracker.record(float(i))

        p50, p95, p99 = tracker.get_percentiles()
        assert pytest.approx(p50, rel=1e-2) == 50.5
        assert pytest.approx(p95, rel=1e-2) == 95.05
        assert pytest.approx(p99, rel=1e-2) == 99.01

    def test_invalid_latencies_ignored(self):
        tracker = LatencyTracker(window_size=10)
        tracker.record(-5.0)
        tracker.record(float("nan"))
        tracker.record(float("inf"))
        assert tracker.get_percentiles() == (0.0, 0.0, 0.0)

    def test_reset(self):
        tracker = LatencyTracker(window_size=10)
        tracker.record(25.0)
        assert tracker.get_percentiles()[0] == 25.0
        tracker.reset()
        assert tracker.get_percentiles() == (0.0, 0.0, 0.0)


class TestFallbackManager:
    def test_initial_state(self):
        mgr = FallbackManager(max_timeouts=3, max_errors=3, recovery_cycles=5)
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL
        assert mgr.tier_name == "TIER_0_OPTIMAL"
        assert not mgr.is_degraded
        assert not mgr.is_fault

        st = mgr.stats()
        assert st["tier"] == 0
        assert st["tier_name"] == "TIER_0_OPTIMAL"
        assert st["total_inferences"] == 0
        assert st["total_timeouts"] == 0
        assert st["total_errors"] == 0

    def test_success_recording(self):
        mgr = FallbackManager()
        mgr.record_success(15.2)
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL
        st = mgr.stats()
        assert st["total_inferences"] == 1
        assert st["p50_ms"] == pytest.approx(15.2)

    def test_timeout_escalation(self):
        mgr = FallbackManager(max_timeouts=2)

        # 1st timeout: not yet exceeded
        tier = mgr.record_timeout(100.0)
        assert tier == DegradationTier.TIER_0_OPTIMAL
        assert not mgr.is_degraded

        # 2nd timeout: degrades to TIER_2_CPU_FALLBACK
        tier = mgr.record_timeout(100.0)
        assert tier == DegradationTier.TIER_2_CPU_FALLBACK
        assert mgr.is_degraded
        assert not mgr.is_fault

        # 2 more timeouts: degrades to TIER_3_DEGRADED
        mgr.record_timeout(100.0)
        tier = mgr.record_timeout(100.0)
        assert tier == DegradationTier.TIER_3_DEGRADED

        # 2 more timeouts: degrades to TIER_4_FAULT
        mgr.record_timeout(100.0)
        tier = mgr.record_timeout(100.0)
        assert tier == DegradationTier.TIER_4_FAULT
        assert mgr.is_fault

    def test_error_escalation(self):
        mgr = FallbackManager(max_errors=2)

        mgr.record_error("CUDA OOM", 50.0)
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL

        mgr.record_error("CUDA OOM", 50.0)
        assert mgr.tier == DegradationTier.TIER_2_CPU_FALLBACK

        mgr.record_error("Engine crash", 50.0)
        mgr.record_error("Engine crash", 50.0)
        assert mgr.tier == DegradationTier.TIER_3_DEGRADED

        mgr.record_error("Fatal fail", 50.0)
        mgr.record_error("Fatal fail", 50.0)
        assert mgr.tier == DegradationTier.TIER_4_FAULT
        assert mgr.is_fault

    def test_thermal_throttling(self):
        mgr = FallbackManager()
        mgr.trigger_thermal_throttle(True)
        assert mgr.tier == DegradationTier.TIER_1_THROTTLED
        assert not mgr.is_degraded

        mgr.trigger_thermal_throttle(False)
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL

    def test_auto_recovery(self):
        mgr = FallbackManager(max_timeouts=1, recovery_cycles=3, enable_auto_recovery=True)

        # Degrade to TIER_2_CPU_FALLBACK
        mgr.record_timeout(100.0)
        assert mgr.tier == DegradationTier.TIER_2_CPU_FALLBACK

        # 1 and 2 successes: still in TIER_2
        mgr.record_success(10.0)
        mgr.record_success(10.0)
        assert mgr.tier == DegradationTier.TIER_2_CPU_FALLBACK

        # 3rd success: recovers to TIER_0_OPTIMAL
        mgr.record_success(10.0)
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL

    def test_auto_recovery_from_tier_3(self):
        mgr = FallbackManager(max_timeouts=1, recovery_cycles=2, enable_auto_recovery=True)
        mgr.record_timeout(100.0)  # to TIER_2
        mgr.record_timeout(100.0)  # to TIER_3
        assert mgr.tier == DegradationTier.TIER_3_DEGRADED

        # 2 successes step up to TIER_2
        mgr.record_success(10.0)
        mgr.record_success(10.0)
        assert mgr.tier == DegradationTier.TIER_2_CPU_FALLBACK

        # 2 more successes step up to TIER_0
        mgr.record_success(10.0)
        mgr.record_success(10.0)
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL

    def test_manual_reset(self):
        mgr = FallbackManager(max_timeouts=1)
        mgr.record_timeout(100.0)
        assert mgr.is_degraded
        mgr.reset()
        assert mgr.tier == DegradationTier.TIER_0_OPTIMAL
        assert not mgr.is_degraded


class TestBaseDetectorFallbackIntegration:
    def test_detector_fallback_manager_access(self):
        cfg = DetectorConfig(backend="mock", max_consecutive_timeouts=2)
        detector = MockDetector(cfg)

        assert detector.tier == DegradationTier.TIER_0_OPTIMAL
        assert isinstance(detector.fallback_manager, FallbackManager)

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.detect(img)
        assert not res.is_degraded
        assert res.tier == 0
        assert res.tier_name == "TIER_0_OPTIMAL"
        assert res.p50_ms >= 0.0
        detector.shutdown()
