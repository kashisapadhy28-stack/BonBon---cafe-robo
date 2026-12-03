"""
tests/test_thermal_watchdog.py
===============================
Unit tests for bonbon_vision.diagnostics.thermal_watchdog.

Covered:
--------
* Temperature levels: NORMAL, WARNING, CRITICAL
* Adaptive FPS governor rate assignment (nominal, throttled, critical)
* Hysteresis recovery logic (preventing rapid oscillation)
* Simulated temperature injection & sysfs reading
"""

import unittest
from bonbon_vision.diagnostics.thermal_watchdog import (
    ThermalLevel,
    ThermalStatus,
    ThermalWatchdog,
)


class TestThermalWatchdog(unittest.TestCase):
    def setUp(self):
        self.watchdog = ThermalWatchdog(
            nominal_rate_hz=15.0,
            throttled_rate_hz=8.0,
            critical_rate_hz=2.0,
            warn_temp_c=75.0,
            crit_temp_c=85.0,
            hysteresis_c=3.0,
        )

    def test_normal_temperature_operates_at_nominal_rate(self):
        self.watchdog.simulate_temperature(55.0)
        status = self.watchdog.check()
        self.assertEqual(status.level, ThermalLevel.NORMAL)
        self.assertEqual(status.governed_rate_hz, 15.0)
        self.assertFalse(status.is_throttled)
        self.assertEqual(self.watchdog.governed_rate_hz, 15.0)

    def test_warning_temperature_reduces_fps(self):
        self.watchdog.simulate_temperature(78.0)
        status = self.watchdog.check()
        self.assertEqual(status.level, ThermalLevel.WARNING)
        self.assertEqual(status.governed_rate_hz, 8.0)
        self.assertTrue(status.is_throttled)
        self.assertIn("Thermal warning", status.message)

    def test_critical_temperature_clamps_to_emergency_fps(self):
        self.watchdog.simulate_temperature(88.0)
        status = self.watchdog.check()
        self.assertEqual(status.level, ThermalLevel.CRITICAL)
        self.assertEqual(status.governed_rate_hz, 2.0)
        self.assertTrue(status.is_throttled)
        self.assertIn("CRITICAL", status.message)

    def test_hysteresis_prevents_immediate_unthrottle(self):
        # Escalate to Warning (78°C)
        self.watchdog.simulate_temperature(78.0)
        self.watchdog.check()

        # Temp drops to 73.5°C (below 75°C but above 75-3=72°C hysteresis band)
        self.watchdog.simulate_temperature(73.5)
        status = self.watchdog.check()
        # Must stay in WARNING due to hysteresis
        self.assertEqual(status.level, ThermalLevel.WARNING)
        self.assertEqual(status.governed_rate_hz, 8.0)

        # Temp drops to 71.0°C (below 72°C) -> Returns to NORMAL
        self.watchdog.simulate_temperature(71.0)
        status = self.watchdog.check()
        self.assertEqual(status.level, ThermalLevel.NORMAL)
        self.assertEqual(status.governed_rate_hz, 15.0)


if __name__ == "__main__":
    unittest.main()
