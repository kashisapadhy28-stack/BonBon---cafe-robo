"""
bonbon_vision.tracking.nav2_costmap_fusion
===========================================
Nav2 Dynamic Obstacle & Social Navigation Costmap Bridge.

Key Capabilities:
  1. Asymmetric Social Gaussian Comfort Zones:
     - Implements Hall's proxemic social distance model (intimate, personal, social zones).
     - Models an anisotropic bivariate Gaussian repulsive field expanding in the direction
       of the tracked person's velocity vector:
       cost(x, y) = A * exp( - [ (x_rot / sigma_front)^2 + (y_rot / sigma_side)^2 ] / 2 )
  2. Dynamic Obstacle Footprints:
     - Projects 3D tracked object bounding volumes into 2D polygon footprints for Nav2 costmaps.
  3. Costmap Grid Generator:
     - Generates 2D occupancy cost grid arrays (0..254) for costmap layer injection.
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np

from .tracker_3d import Track3D

logger = logging.getLogger(__name__)


class Nav2CostmapBridge:
    """
    Translates 3D multi-object perception tracks into Nav2 obstacle and social costmap layers.
    """

    def __init__(
        self,
        grid_resolution_m: float = 0.05,
        grid_size_m: float = 8.0,
        social_amplitude: int = 220,
        sigma_front_base: float = 1.20,
        sigma_side_base: float = 0.60,
        sigma_back_base: float = 0.40,
    ) -> None:
        self.resolution = grid_resolution_m
        self.grid_size_m = grid_size_m
        self.grid_cells = int(grid_size_m / grid_resolution_m)
        self.amplitude = social_amplitude
        self.sigma_front = sigma_front_base
        self.sigma_side = sigma_side_base
        self.sigma_back = sigma_back_base

    def compute_social_cost_grid(
        self,
        tracks: Sequence[Track3D],
        robot_center_x: float = 0.0,
        robot_center_y: float = 0.0,
    ) -> np.ndarray:
        """
        Generate a 2D float/uint8 costmap grid centered at (robot_center_x, robot_center_y).
        Returns an array of shape (grid_cells, grid_cells) with values in range [0, 254].
        """
        cost_grid = np.zeros((self.grid_cells, self.grid_cells), dtype=np.float32)

        # Coordinate axes ranges in robot frame
        half_size = self.grid_size_m / 2.0
        x_coords = np.linspace(robot_center_x - half_size, robot_center_x + half_size, self.grid_cells)
        y_coords = np.linspace(robot_center_y - half_size, robot_center_y + half_size, self.grid_cells)
        xx, yy = np.meshgrid(x_coords, y_coords)

        for track in tracks:
            if not track.confirmed:
                continue

            # Person 2D position in robot frame (X=forward, Y=left)
            px, py, pz = track.position_3d
            # In ROS mobile robot base_link: X is forward, Y is left
            # Using track coordinates (X_base, Y_base)
            vx, vy, vz = track.velocity_3d
            speed = track.velocity_mps

            # Heading angle
            heading = math.atan2(vy, vx) if speed > 0.1 else 0.0

            # Compute relative offsets
            dx = xx - px
            dy = yy - py

            # Rotate coordinates into person's local heading frame
            cos_h = math.cos(heading)
            sin_h = math.sin(heading)
            x_rot = cos_h * dx + sin_h * dy
            y_rot = -sin_h * dx + cos_h * dy

            # Asymmetric standard deviations (expanding forward with velocity)
            sigma_f = self.sigma_front * (1.0 + 0.8 * speed)
            sigma_s = self.sigma_side
            sigma_b = self.sigma_back

            # Select sigma based on whether grid point is ahead or behind the person
            sigma_x = np.where(x_rot >= 0, sigma_f, sigma_b)
            sigma_y = sigma_s

            # Bivariate asymmetric Gaussian
            exponent = -0.5 * ((x_rot / np.maximum(1e-3, sigma_x)) ** 2 + (y_rot / np.maximum(1e-3, sigma_y)) ** 2)
            person_cost = self.amplitude * np.exp(exponent)

            # Mask out values below negligible threshold
            person_cost[person_cost < 5.0] = 0.0

            # Accumulate with maximum operator (costmap convention)
            cost_grid = np.maximum(cost_grid, person_cost)

        # Clip to ROS costmap byte bounds [0, 254] (255 is reserved for NO_INFORMATION)
        return np.clip(cost_grid, 0, 254).astype(np.uint8)

    def extract_obstacle_footprint(
        self,
        track: Track3D,
        radius_m: float = 0.35,
    ) -> list[tuple[float, float]]:
        """
        Extract 2D polygon footprint vertices in metric base_link coordinates.
        """
        px, py, pz = track.position_3d
        # Circular polygon footprint (8 vertices)
        vertices = []
        for angle_deg in range(0, 360, 45):
            rad = math.radians(angle_deg)
            vx = px + radius_m * math.cos(rad)
            vy = py + radius_m * math.sin(rad)
            vertices.append((round(vx, 3), round(vy, 3)))
        return vertices
