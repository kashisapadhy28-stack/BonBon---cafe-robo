"""
bonbon_vision.spatial.tf_bridge
================================
TF2 coordinate frame transformations bridge for Bonbon Robot.

Enables seamless transformation of 3D spatial points from the optical camera frame
(camera_color_optical_frame) to robot-centric frames (base_link, base_footprint)
and global navigation frames (odom, map).

Features:
  - Live TF2 buffer and TransformListener integration when running within ROS 2.
  - Graceful fallback static transform when running in standalone mode, during tests,
    or before initial TF broadcasts are received.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from geometry_msgs.msg import Point, PointStamped

try:
    import tf2_ros
    import tf2_geometry_msgs  # noqa: F401
    _HAS_TF2 = True
except ImportError:
    _HAS_TF2 = False

logger = logging.getLogger(__name__)


class TFBridge:
    """
    Manages coordinate frame transformations between camera optical frames
    and robot/map coordinate frames.
    """

    def __init__(
        self,
        node: Any = None,
        target_frame: str = "base_link",
        camera_frame: str = "camera_color_optical_frame",
        use_tf: bool = True,
        camera_mount_offset: tuple[float, float, float] = (0.15, 0.0, 0.85),
    ) -> None:
        self._node = node
        self._target_frame = target_frame
        self._camera_frame = camera_frame
        self._use_tf = use_tf and _HAS_TF2
        self._mount_offset = camera_mount_offset  # (forward_m, left_m, up_m)

        self._tf_buffer = None
        self._tf_listener = None

        if self._use_tf and node is not None:
            try:
                self._tf_buffer = tf2_ros.Buffer()
                self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)
                logger.info("stage=tf_bridge event=tf2_listener_initialized")
            except Exception as exc:
                logger.warning(
                    "stage=tf_bridge event=tf2_init_failed error=%r (using static fallback)",
                    str(exc),
                )
                self._tf_buffer = None
                self._tf_listener = None

    @property
    def target_frame(self) -> str:
        return self._target_frame

    @target_frame.setter
    def target_frame(self, frame: str) -> None:
        self._target_frame = frame

    @property
    def camera_frame(self) -> str:
        return self._camera_frame

    @camera_frame.setter
    def camera_frame(self, frame: str) -> None:
        self._camera_frame = frame

    def transform_point(
        self,
        x: float,
        y: float,
        z: float,
        source_frame: str | None = None,
        target_frame: str | None = None,
        stamp: Any = None,
    ) -> tuple[float, float, float]:
        """
        Transform 3D point (x, y, z) from source_frame to target_frame.

        Parameters:
            x, y, z: Coordinates in meters in source_frame
            source_frame: Origin frame (defaults to self.camera_frame)
            target_frame: Destination frame (defaults to self.target_frame)
            stamp: Timestamp for time-travel transform lookup

        Returns:
            (x_target, y_target, z_target) in meters.
        """
        src = source_frame or self._camera_frame
        tgt = target_frame or self._target_frame

        if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(z):
            return (float("nan"), float("nan"), float("nan"))

        if src == tgt:
            return (float(x), float(y), float(z))

        # 1. Attempt live TF2 transform lookup if enabled
        if self._tf_buffer is not None:
            try:
                pt_stamped = PointStamped()
                pt_stamped.header.frame_id = src
                if stamp is not None and hasattr(pt_stamped.header, "stamp"):
                    pt_stamped.header.stamp = stamp
                pt_stamped.point.x = float(x)
                pt_stamped.point.y = float(y)
                pt_stamped.point.z = float(z)

                transformed = self._tf_buffer.transform(
                    pt_stamped,
                    tgt,
                    timeout=rclpy.duration.Duration(seconds=0.05),
                )
                return (
                    float(transformed.point.x),
                    float(transformed.point.y),
                    float(transformed.point.z),
                )
            except Exception as exc:
                logger.debug(
                    "stage=tf_bridge event=tf2_lookup_fallback src=%s tgt=%s error=%s",
                    src,
                    tgt,
                    exc,
                )

        # 2. Mathematical static fallback transformation: Optical -> base_link
        return self._static_optical_to_base(x, y, z, src, tgt)

    def transform_point_msg(
        self,
        pt: Point,
        source_frame: str | None = None,
        target_frame: str | None = None,
        stamp: Any = None,
    ) -> Point:
        """Helper to transform geometry_msgs/Point."""
        tx, ty, tz = self.transform_point(pt.x, pt.y, pt.z, source_frame, target_frame, stamp)
        return Point(x=tx, y=ty, z=tz)

    def _static_optical_to_base(
        self,
        x: float,
        y: float,
        z: float,
        src: str,
        tgt: str,
    ) -> tuple[float, float, float]:
        """
        Static kinematic projection between standard optical frame and robot body frame.

        Optical frame (REP 103):
          +X_opt = right
          +Y_opt = down
          +Z_opt = forward

        Robot body frame (base_link / base_footprint - REP 103):
          +X_base = forward
          +Y_base = left
          +Z_base = up
        """
        ox, oy, oz = self._mount_offset

        if "optical" in src and ("base" in tgt or "footprint" in tgt or "body" in tgt):
            # Optical -> Robot Base
            x_base = z + ox
            y_base = -x + oy
            z_base = -y + oz
            return (float(x_base), float(y_base), float(z_base))
        elif ("base" in src or "footprint" in src) and "optical" in tgt:
            # Robot Base -> Optical
            x_opt = -(y - oy)
            y_opt = -(z - oz)
            z_opt = x - ox
            return (float(x_opt), float(y_opt), float(z_opt))
        else:
            # Assume direct pass-through with optical convention
            return (float(z + ox), float(-x + oy), float(-y + oz))
