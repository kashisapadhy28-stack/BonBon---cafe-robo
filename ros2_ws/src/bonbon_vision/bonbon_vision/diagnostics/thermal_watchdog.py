"""
bonbon_vision.diagnostics.thermal_watchdog
============================================
Hardware Thermal Zone Monitor & Adaptive FPS Governor.

Features:
---------
  1. Edge Thermal Zone Monitoring:
     - Ingests thermal readings from Linux `/sys/class/thermal/thermal_zone*/temp` (e.g. Jetson Orin SOC / GPU / CPU).
  2. Multi-Level Thermal State Machine:
     - `NORMAL` (< 75°C): Target nominal rate (e.g. 15 Hz / 30 Hz).
     - `WARNING` (75°C - 85°C): Throttled rate (e.g. 8 Hz) to shed thermal load before hardware throttles.
     - `CRITICAL` (>= 85°C): Minimum survivability rate (e.g. 2 Hz) preventing thermal shutdown.
  3. Adaptive Frame Governor:
     - Computes dynamic target frame period and smoothly recovers once temperatures normalize.
"""

from __future__ import annotations

import glob
import logging
import os
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class ThermalLevel(Enum):
    NORMAL = 0
    WARNING = 1
    CRITICAL = 2


@dataclass
class ThermalStatus:
    level: ThermalLevel
    max_temp_c: float
    zone_temps: dict[str, float]
    governed_rate_hz: float
    is_throttled: bool
    message: str


class ThermalWatchdog:
    """
    Monitors edge hardware temperatures and governs pipeline ingestion rates.
    """

    def __init__(
        self,
        nominal_rate_hz: float = 15.0,
        throttled_rate_hz: float = 8.0,
        critical_rate_hz: float = 2.0,
        warn_temp_c: float = 75.0,
        crit_temp_c: float = 85.0,
        hysteresis_c: float = 3.0,
    ) -> None:
        self.nominal_rate_hz = nominal_rate_hz
        self.throttled_rate_hz = throttled_rate_hz
        self.critical_rate_hz = critical_rate_hz
        self.warn_temp_c = warn_temp_c
        self.crit_temp_c = crit_temp_c
        self.hysteresis_c = hysteresis_c

        self._current_level = ThermalLevel.NORMAL
        self._simulated_temp: Optional[float] = None
        self._last_check_time = 0.0
        self._cached_status = ThermalStatus(
            level=ThermalLevel.NORMAL,
            max_temp_c=45.0,
            zone_temps={"default": 45.0},
            governed_rate_hz=nominal_rate_hz,
            is_throttled=False,
            message="Thermal levels optimal",
        )

    def simulate_temperature(self, temp_c: Optional[float]) -> None:
        """Inject a simulated temperature for testing and validation."""
        self._simulated_temp = temp_c

    def check(self) -> ThermalStatus:
        """Read thermal sensors and update governor state."""
        zone_temps = self._read_thermal_zones()
        if not zone_temps:
            zone_temps = {"simulated": self._simulated_temp if self._simulated_temp is not None else 45.0}

        max_temp = max(zone_temps.values()) if zone_temps else 45.0

        # State transitions with hysteresis
        if self._current_level == ThermalLevel.NORMAL:
            if max_temp >= self.crit_temp_c:
                self._current_level = ThermalLevel.CRITICAL
            elif max_temp >= self.warn_temp_c:
                self._current_level = ThermalLevel.WARNING
        elif self._current_level == ThermalLevel.WARNING:
            if max_temp >= self.crit_temp_c:
                self._current_level = ThermalLevel.CRITICAL
            elif max_temp < (self.warn_temp_c - self.hysteresis_c):
                self._current_level = ThermalLevel.NORMAL
        elif self._current_level == ThermalLevel.CRITICAL:
            if max_temp < (self.warn_temp_c - self.hysteresis_c):
                self._current_level = ThermalLevel.NORMAL
            elif max_temp < (self.crit_temp_c - self.hysteresis_c):
                self._current_level = ThermalLevel.WARNING

        # Rate allocation
        if self._current_level == ThermalLevel.CRITICAL:
            rate = self.critical_rate_hz
            msg = f"CRITICAL THERMAL ALERT ({max_temp:.1f}°C >= {self.crit_temp_c}°C) - FPS clamped to {rate:.1f}Hz"
            is_throttled = True
        elif self._current_level == ThermalLevel.WARNING:
            rate = self.throttled_rate_hz
            msg = f"Thermal warning ({max_temp:.1f}°C >= {self.warn_temp_c}°C) - FPS reduced to {rate:.1f}Hz"
            is_throttled = True
        else:
            rate = self.nominal_rate_hz
            msg = f"Thermal levels optimal ({max_temp:.1f}°C)"
            is_throttled = False

        self._cached_status = ThermalStatus(
            level=self._current_level,
            max_temp_c=max_temp,
            zone_temps=zone_temps,
            governed_rate_hz=rate,
            is_throttled=is_throttled,
            message=msg,
        )
        return self._cached_status

    @property
    def governed_rate_hz(self) -> float:
        return self.check().governed_rate_hz

    def _read_thermal_zones(self) -> dict[str, float]:
        if self._simulated_temp is not None:
            return {"simulated": float(self._simulated_temp)}

        temps = {}
        zone_paths = glob.glob("/sys/class/thermal/thermal_zone*")
        for z_path in zone_paths:
            zone_name = os.path.basename(z_path)
            temp_file = os.path.join(z_path, "temp")
            type_file = os.path.join(z_path, "type")

            name = zone_name
            if os.path.exists(type_file):
                try:
                    with open(type_file, "r") as fh:
                        name = fh.read().strip() or zone_name
                except Exception:
                    pass

            if os.path.exists(temp_file):
                try:
                    with open(temp_file, "r") as fh:
                        raw = float(fh.read().strip())
                        # Standard Linux sysfs reports millidegrees C
                        deg_c = raw / 1000.0 if raw > 1000.0 else raw
                        if 0.0 <= deg_c <= 130.0:
                            temps[name] = round(deg_c, 1)
                except Exception:
                    pass
        return temps
