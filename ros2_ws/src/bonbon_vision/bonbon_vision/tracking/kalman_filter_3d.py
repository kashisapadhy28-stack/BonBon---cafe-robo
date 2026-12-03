"""
bonbon_vision.tracking.kalman_filter_3d
========================================
3D Extended Kalman Filter for continuous position and velocity estimation.

Kinematic State Formulation:
----------------------------
  State vector:
    x = [x, y, z, vx, vy, vz]^T  (metric coordinates in target frame e.g. base_link)

  Continuous Constant Velocity (CV) model:
    F(dt) = [ I_3   dt*I_3 ]
            [  0     I_3   ]

  Process Noise Q(dt):
    Discretised continuous white noise acceleration (CWNA) model:
    Q(dt) = [ (dt^3/3)*I_3   (dt^2/2)*I_3 ] * q_acc
            [ (dt^2/2)*I_3     dt*I_3     ]

  Measurement Model:
    z = [x, y, z]^T  (from calibrated 3D de-projection)
    H = [ I_3   0_3 ]

  Measurement Noise R(z):
    Adaptive measurement covariance where depth variance grows quadratically with range:
    R = diag(sigma_xy^2, sigma_xy^2, sigma_z_base^2 * (1.0 + 0.1 * z^2))
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


class KalmanFilter3D:
    """
    Constant-Velocity 3D Kalman Filter for robotic spatial object tracking.
    """

    def __init__(
        self,
        init_pos: Sequence[float],
        process_noise_acc: float = 1.5,
        std_xy: float = 0.08,
        std_z_base: float = 0.12,
    ) -> None:
        """
        Initialize the filter at initial 3D position (x, y, z).
        """
        # State vector [x, y, z, vx, vy, vz]
        self._x = np.zeros(6, dtype=np.float64)
        self._x[0] = float(init_pos[0])
        self._x[1] = float(init_pos[1])
        self._x[2] = float(init_pos[2])

        # Initial state covariance P: high certainty on position, moderate uncertainty on velocity
        self._P = np.diag([0.05, 0.05, 0.08, 1.5, 1.5, 1.5]).astype(np.float64)

        self._q_acc = process_noise_acc
        self._std_xy = std_xy
        self._std_z_base = std_z_base

        # Measurement matrix H (3x6)
        self._H = np.zeros((3, 6), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0

    @property
    def state(self) -> np.ndarray:
        """Full 6D state vector [x, y, z, vx, vy, vz]."""
        return self._x.copy()

    @property
    def position(self) -> tuple[float, float, float]:
        """Estimated 3D position (x, y, z) in metres."""
        return (float(self._x[0]), float(self._x[1]), float(self._x[2]))

    @property
    def velocity(self) -> tuple[float, float, float]:
        """Estimated 3D velocity (vx, vy, vz) in metres/second."""
        return (float(self._x[3]), float(self._x[4]), float(self._x[5]))

    @property
    def speed_mps(self) -> float:
        """Scalar planar/3D speed in metres/second."""
        vx, vy, vz = self.velocity
        return math.sqrt(vx * vx + vy * vy + vz * vz)

    @property
    def covariance(self) -> np.ndarray:
        """Current 6x6 state covariance matrix P."""
        return self._P.copy()

    # ── Predict Step ──────────────────────────────────────────────────────────

    def predict(self, dt: float = 0.1) -> tuple[float, float, float]:
        """
        Predict next state and propagate covariance forward by time interval dt (seconds).
        """
        dt = max(1e-4, float(dt))

        # State transition matrix F(dt)
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        # Process noise covariance Q(dt)
        dt2 = dt * dt
        dt3 = dt2 * dt
        q = self._q_acc

        Q = np.zeros((6, 6), dtype=np.float64)
        # Position-Position block
        for i in range(3):
            Q[i, i] = (dt3 / 3.0) * q
            Q[i, i + 3] = (dt2 / 2.0) * q
            Q[i + 3, i] = (dt2 / 2.0) * q
            Q[i + 3, i + 3] = dt * q

        # State prediction: x' = F * x
        self._x = F @ self._x

        # Covariance prediction: P' = F * P * F^T + Q
        self._P = F @ self._P @ F.T + Q

        return self.position

    # ── Update Step ───────────────────────────────────────────────────────────

    def update(
        self,
        measurement_pos: Sequence[float],
        noise_scale: float = 1.0,
    ) -> tuple[float, float, float]:
        """
        Incorporate a new 3D spatial observation (x, y, z) into the filter state.
        """
        z = np.array(measurement_pos[:3], dtype=np.float64)
        depth = max(0.1, float(z[2]))

        # Adaptive measurement noise R(z)
        r_xy = (self._std_xy * noise_scale) ** 2
        # Depth uncertainty grows quadratically with range
        r_z = ((self._std_z_base * noise_scale) * (1.0 + 0.08 * (depth ** 2))) ** 2
        R = np.diag([r_xy, r_xy, r_z]).astype(np.float64)

        # Innovation: y = z - H * x
        y = z - (self._H @ self._x)

        # Innovation covariance: S = H * P * H^T + R
        S = self._H @ self._P @ self._H.T + R

        # Optimal Kalman Gain: K = P * H^T * S^-1
        try:
            K = self._P @ self._H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self._P @ self._H.T @ np.linalg.pinv(S)

        # State update: x = x + K * y
        self._x = self._x + (K @ y)

        # Joseph form covariance update for numerical stability:
        # P = (I - K*H)*P*(I - K*H)^T + K*R*K^T
        I_KH = np.eye(6, dtype=np.float64) - (K @ self._H)
        self._P = I_KH @ self._P @ I_KH.T + (K @ R @ K.T)

        return self.position

    # ── Statistical Gating ────────────────────────────────────────────────────

    def mahalanobis_distance(
        self,
        measurement_pos: Sequence[float],
        noise_scale: float = 1.0,
    ) -> float:
        """
        Compute the squared Mahalanobis distance d_M^2 = y^T * S^-1 * y
        between observation and current state prediction.
        """
        z = np.array(measurement_pos[:3], dtype=np.float64)
        depth = max(0.1, float(z[2]))

        r_xy = (self._std_xy * noise_scale) ** 2
        r_z = ((self._std_z_base * noise_scale) * (1.0 + 0.08 * (depth ** 2))) ** 2
        R = np.diag([r_xy, r_xy, r_z]).astype(np.float64)

        y = z - (self._H @ self._x)
        S = self._H @ self._P @ self._H.T + R

        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)

        d_m_sq = float(y.T @ S_inv @ y)
        return max(0.0, d_m_sq)
