"""
tests/test_vision_diagnostics.py
=================================
Unit tests for bonbon_vision.diagnostics.vision_diagnostics.

Covered:
--------
* Metrics updating (P50, P95, P99, FPS, drop rate)
* Memory RSS tracking
* Summary dictionary generation (OK, WARN, ERROR)
* ROS 2 DiagnosticArray creation & KeyValue fields
"""

import unittest
from bonbon_vision.diagnostics.thermal_watchdog import ThermalLevel, ThermalStatus
from bonbon_vision.diagnostics.vision_diagnostics import (
    PerceptionStats,
    VisionDiagnostics,
)


class TestVisionDiagnostics(unittest.TestCase):
    def setUp(self):
        self.diag = VisionDiagnostics(
            node_name="bonbon_vision_node",
            hardware_id="jetson_orin_perception",
            warn_latency_p95_ms=50.0,
            crit_latency_p95_ms=100.0,
        )

    def test_update_metrics_and_summary_ok(self):
        self.diag.update_metrics(
            cycle_ms=12.5,
            p50=12.0,
            p95=14.5,
            p99=18.0,
            ingested=100,
            processed=98,
            dropped=2,
            fps=15.0,
            tier_name="TIER_0_OPTIMAL",
            n_objects=3,
            n_tracks=2,
            n_faces=1,
            depth_valid_pct=99.2,
            timeouts=0,
            errors=0,
        )
        summary = self.diag.generate_summary()
        self.assertEqual(summary["level"], "OK")
        self.assertEqual(summary["current_fps"], 15.0)
        self.assertEqual(summary["p95_latency_ms"], 14.5)
        self.assertEqual(summary["active_objects"], 3)
        self.assertGreater(summary["memory_rss_mb"], 0.0)

    def test_summary_warn_on_elevated_latency(self):
        self.diag.update_metrics(
            cycle_ms=65.0,
            p50=55.0,
            p95=70.0,  # > 50.0 warn limit
            p99=85.0,
            ingested=50,
            processed=45,
            dropped=5,
            fps=10.0,
            tier_name="TIER_1_THROTTLED",
        )
        summary = self.diag.generate_summary()
        self.assertEqual(summary["level"], "WARN")

    def test_summary_error_on_critical_latency_or_timeouts(self):
        self.diag.update_metrics(
            cycle_ms=120.0,
            p50=95.0,
            p95=115.0,  # > 100.0 crit limit
            p99=140.0,
            ingested=50,
            processed=40,
            dropped=10,
            fps=5.0,
            tier_name="TIER_3_DEGRADED",
            timeouts=3,
        )
        summary = self.diag.generate_summary()
        self.assertEqual(summary["level"], "ERROR")

    def test_diagnostic_array_creation(self):
        self.diag.update_metrics(
            cycle_ms=15.0,
            p50=14.0,
            p95=16.0,
            p99=18.0,
            ingested=20,
            processed=20,
            dropped=0,
            fps=15.0,
            tier_name="TIER_0_OPTIMAL",
        )
        thermal = ThermalStatus(
            level=ThermalLevel.NORMAL,
            max_temp_c=52.0,
            zone_temps={"soc": 52.0},
            governed_rate_hz=15.0,
            is_throttled=False,
            message="Optimal",
        )
        arr = self.diag.create_diagnostic_array(thermal_status=thermal)
        if hasattr(arr, "status"):
            self.assertEqual(len(arr.status), 1)
            self.assertEqual(arr.status[0].hardware_id, "jetson_orin_perception")
            # Verify key-values are present
            keys = {kv.key for kv in arr.status[0].values}
            self.assertIn("Current FPS", keys)
            self.assertIn("P95 Latency (ms)", keys)
            self.assertIn("Max Temperature (C)", keys)


if __name__ == "__main__":
    unittest.main()
