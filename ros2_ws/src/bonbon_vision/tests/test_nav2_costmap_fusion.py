"""
Unit tests for Nav2CostmapBridge (Phase 3).
"""

import numpy as np
import pytest

from bonbon_vision.detectors.base_detector import ObjectDetection
from bonbon_vision.tracking.nav2_costmap_fusion import Nav2CostmapBridge
from bonbon_vision.tracking.tracker_3d import Track3D


def _create_track(x=0.0, y=2.0, z=0.0, vx=0.0, vy=-1.0, vz=0.0) -> Track3D:
    od = ObjectDetection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox=(100, 100, 50, 100),
        depth_m=2.0,
    )
    od.position_3d = (x, y, z)
    track = Track3D(track_id="person_0", detection=od, min_hits_to_confirm=1)
    track.position_3d = (x, y, z)
    track.velocity_3d = (vx, vy, vz)
    track.velocity_mps = float(np.linalg.norm([vx, vy, vz]))
    track.state = track.state.CONFIRMED
    return track


class TestNav2CostmapBridge:
    def test_grid_initialization(self):
        bridge = Nav2CostmapBridge(grid_resolution_m=0.10, grid_size_m=6.0)
        assert bridge.grid_cells == 60

        # Empty tracks produce all zeros
        grid = bridge.compute_social_cost_grid([])
        assert grid.shape == (60, 60)
        assert np.max(grid) == 0

    def test_social_gaussian_cost_peak(self):
        bridge = Nav2CostmapBridge(grid_resolution_m=0.10, grid_size_m=6.0, social_amplitude=200)
        track = _create_track(x=0.0, y=0.0, z=0.0)

        grid = bridge.compute_social_cost_grid([track])
        assert grid.shape == (60, 60)
        assert np.max(grid) > 150
        # Peak cost should be near the center
        center_idx = 30
        assert grid[center_idx, center_idx] > 150

    def test_asymmetric_velocity_expansion(self):
        bridge = Nav2CostmapBridge(grid_resolution_m=0.10, grid_size_m=8.0, social_amplitude=200)
        # Person moving in +X direction at 1.5 m/s
        track_moving = _create_track(x=0.0, y=0.0, z=0.0, vx=1.5, vy=0.0, vz=0.0)

        grid = bridge.compute_social_cost_grid([track_moving])

        center = 40
        # Ahead in direction of motion (X = +1.0m, offset = +10 cells)
        cost_ahead = grid[center, center + 10]
        # Behind motion (X = -1.0m, offset = -10 cells)
        cost_behind = grid[center, center - 10]

        # Due to asymmetric Gaussian, cost ahead of the moving person should be higher than behind
        assert cost_ahead > cost_behind

    def test_obstacle_footprint_extraction(self):
        bridge = Nav2CostmapBridge()
        track = _create_track(x=1.0, y=2.0, z=0.0)
        footprint = bridge.extract_obstacle_footprint(track, radius_m=0.40)
        assert len(footprint) == 8
        for vx, vy in footprint:
            dist = np.hypot(vx - 1.0, vy - 2.0)
            assert pytest.approx(dist, abs=1e-2) == 0.40
