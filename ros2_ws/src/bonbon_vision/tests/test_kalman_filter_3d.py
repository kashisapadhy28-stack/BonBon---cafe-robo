"""
Unit tests for KalmanFilter3D (Phase 3).
"""

import math
import numpy as np
import pytest

from bonbon_vision.tracking.kalman_filter_3d import KalmanFilter3D


class TestKalmanFilter3D:
    def test_initialization(self):
        kf = KalmanFilter3D(init_pos=(1.0, 2.0, 3.0))
        assert kf.position == (1.0, 2.0, 3.0)
        assert kf.velocity == (0.0, 0.0, 0.0)
        assert kf.speed_mps == 0.0
        assert kf.covariance.shape == (6, 6)

    def test_predict_propagates_velocity(self):
        kf = KalmanFilter3D(init_pos=(0.0, 0.0, 1.0))
        # Manually set velocity
        kf._x[3] = 1.0  # vx = 1.0 m/s
        kf._x[5] = 0.5  # vz = 0.5 m/s

        pred_pos = kf.predict(dt=0.2)
        assert pytest.approx(pred_pos[0]) == 0.2
        assert pytest.approx(pred_pos[1]) == 0.0
        assert pytest.approx(pred_pos[2]) == 1.1

    def test_update_converges_position_and_velocity(self):
        kf = KalmanFilter3D(init_pos=(0.0, 0.0, 2.0))

        # Simulate a target moving along X at 1.0 m/s for 10 steps at dt=0.1s
        for i in range(1, 11):
            t = i * 0.1
            true_x = 1.0 * t
            true_z = 2.0
            kf.predict(dt=0.1)
            # Add small measurement noise
            noisy_obs = (true_x + 0.01, 0.0, true_z - 0.01)
            kf.update(noisy_obs)

        # Final position should be close to x=1.0, z=2.0
        assert pytest.approx(kf.position[0], abs=0.1) == 1.0
        assert pytest.approx(kf.position[2], abs=0.1) == 2.0
        # Estimated velocity should be close to vx=1.0 m/s
        assert pytest.approx(kf.velocity[0], abs=0.25) == 1.0

    def test_depth_dependent_noise(self):
        kf_close = KalmanFilter3D(init_pos=(0.0, 0.0, 1.0))
        kf_far = KalmanFilter3D(init_pos=(0.0, 0.0, 8.0))

        # Measurement offset along Z
        d_close = kf_close.mahalanobis_distance((0.0, 0.0, 1.5))
        d_far = kf_far.mahalanobis_distance((0.0, 0.0, 8.5))

        # Far distance has higher measurement variance, so same 0.5m error produces lower Mahalanobis distance
        assert d_far < d_close

    def test_mahalanobis_distance(self):
        kf = KalmanFilter3D(init_pos=(1.0, 1.0, 2.0))
        # Exact position gives near 0 distance
        d_zero = kf.mahalanobis_distance((1.0, 1.0, 2.0))
        assert pytest.approx(d_zero, abs=1e-3) == 0.0

        # Displaced position gives positive distance
        d_pos = kf.mahalanobis_distance((1.5, 1.0, 2.0))
        assert d_pos > 0.0
