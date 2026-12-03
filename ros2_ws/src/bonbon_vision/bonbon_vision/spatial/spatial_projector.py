"""
bonbon_vision.spatial.spatial_projector
========================================
Pinhole camera 3D de-projection, intrinsic calibration management, and
statistical depth outlier rejection.

Coordinate Frame Standard (Optical Frame - REP 103):
-----------------------------------------------------
  +X : Right (pixels u increasing)
  +Y : Down  (pixels v increasing)
  +Z : Forward (optical axis / range into scene)

Pinhole Inverse Projection:
---------------------------
  Given pixel coordinates (u, v) and depth Z (meters):
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = Z
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config.vision_config import SpatialConfig

logger = logging.getLogger(__name__)


@dataclass
class PinholeIntrinsics:
    """Camera intrinsic parameters for pinhole projection model."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 480
    distortion_model: str = "plumb_bob"
    d_coeffs: list[float] = field(default_factory=list)

    @classmethod
    def from_camera_info(cls, msg: Any) -> PinholeIntrinsics:
        """
        Extract intrinsics from a sensor_msgs/CameraInfo ROS2 message or dict.
        """
        if hasattr(msg, "k") and hasattr(msg, "width") and hasattr(msg, "height"):
            # ROS2 sensor_msgs/CameraInfo object
            k = msg.k
            fx = float(k[0]) if len(k) > 0 and k[0] > 0 else 554.25
            fy = float(k[4]) if len(k) > 4 and k[4] > 0 else 554.25
            cx = float(k[2]) if len(k) > 2 and k[2] > 0 else float(msg.width) / 2.0
            cy = float(k[5]) if len(k) > 5 and k[5] > 0 else float(msg.height) / 2.0
            d = list(msg.d) if hasattr(msg, "d") else []
            model = str(msg.distortion_model) if hasattr(msg, "distortion_model") else "plumb_bob"
            return cls(
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                width=int(msg.width),
                height=int(msg.height),
                distortion_model=model,
                d_coeffs=d,
            )
        elif isinstance(msg, dict):
            return cls(
                fx=float(msg.get("fx", 554.25)),
                fy=float(msg.get("fy", 554.25)),
                cx=float(msg.get("cx", 320.0)),
                cy=float(msg.get("cy", 240.0)),
                width=int(msg.get("width", 640)),
                height=int(msg.get("height", 480)),
                distortion_model=str(msg.get("distortion_model", "plumb_bob")),
                d_coeffs=list(msg.get("d_coeffs", [])),
            )
        else:
            raise TypeError(f"Unsupported CameraInfo type: {type(msg)}")

    @classmethod
    def from_hfov(cls, hfov_deg: float, width: int = 640, height: int = 480) -> PinholeIntrinsics:
        """Construct synthetic intrinsics from horizontal field-of-view and resolution."""
        hfov_rad = math.radians(hfov_deg)
        fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
        fy = fx  # Assume square pixels
        cx = width / 2.0
        cy = height / 2.0
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)


class SpatialProjector:
    """
    Translates 2D image coordinates and depth maps into metric 3D points
    using calibrated camera intrinsics.
    """

    def __init__(self, cfg: SpatialConfig | None = None) -> None:
        self._cfg = cfg or SpatialConfig()
        self._intrinsics: PinholeIntrinsics = PinholeIntrinsics(
            fx=self._cfg.default_fx,
            fy=self._cfg.default_fy,
            cx=self._cfg.default_cx,
            cy=self._cfg.default_cy,
            width=640,
            height=480,
        )
        self._has_calibrated_info: bool = False

    # ── Configuration & State ─────────────────────────────────────────────────

    @property
    def intrinsics(self) -> PinholeIntrinsics:
        return self._intrinsics

    @property
    def has_calibrated_info(self) -> bool:
        return self._has_calibrated_info

    def update_camera_info(self, camera_info: Any) -> None:
        """Update active intrinsics from CameraInfo message or dict."""
        try:
            self._intrinsics = PinholeIntrinsics.from_camera_info(camera_info)
            self._has_calibrated_info = True
            logger.info(
                "stage=spatial_projector event=camera_info_updated fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
                self._intrinsics.fx,
                self._intrinsics.fy,
                self._intrinsics.cx,
                self._intrinsics.cy,
            )
        except Exception as exc:
            logger.warning(
                "stage=spatial_projector event=camera_info_parse_failed error=%r",
                str(exc),
            )

    # ── 3D De-projection ──────────────────────────────────────────────────────

    def deproject_pixel(
        self,
        u: float,
        v: float,
        depth_z: float,
    ) -> tuple[float, float, float]:
        """
        De-project a 2D pixel coordinate (u, v) with known depth Z to a 3D point
        in the optical camera frame (X: right, Y: down, Z: forward).

        Parameters:
            u: Horizontal pixel index (0 to width)
            v: Vertical pixel index (0 to height)
            depth_z: Range / depth in meters along optical axis

        Returns:
            (X, Y, Z) in optical coordinates (meters). If depth is non-finite or <= 0,
            returns (nan, nan, nan).
        """
        if not math.isfinite(depth_z) or depth_z <= 0.0:
            return (float("nan"), float("nan"), float("nan"))

        fx = self._intrinsics.fx
        fy = self._intrinsics.fy
        cx = self._intrinsics.cx
        cy = self._intrinsics.cy

        x = (u - cx) * depth_z / fx
        y = (v - cy) * depth_z / fy
        z = depth_z
        return (float(x), float(y), float(z))

    def compute_bearing_deg(self, u: float) -> float:
        """
        Compute horizontal bearing angle in degrees relative to the camera optical axis.
        Positive = right, Negative = left.
        """
        cx = self._intrinsics.cx
        fx = self._intrinsics.fx
        return math.degrees(math.atan2(u - cx, fx))

    def compute_elevation_deg(self, v: float) -> float:
        """
        Compute vertical elevation angle in degrees relative to camera optical axis.
        Positive = down, Negative = up.
        """
        cy = self._intrinsics.cy
        fy = self._intrinsics.fy
        return math.degrees(math.atan2(v - cy, fy))

    # ── Statistical Depth Extraction ──────────────────────────────────────────

    def extract_filtered_depth(
        self,
        depth_map: np.ndarray | None,
        bbox: tuple[int, int, int, int],
        roi_scale: float | None = None,
    ) -> float:
        """
        Extract robust depth for an object bounding box using statistical outlier rejection.
        Prevents depth bleeding from background walls and foreground occlusions.

        Parameters:
            depth_map: HxW float32 or uint16 depth image in meters (or millimeters if uint16)
            bbox: (x, y, w, h) bounding box in pixel coordinates
            roi_scale: Scale factor for sampling inner box region (defaults to config)

        Returns:
            Representative foreground depth in meters, or nan if no valid depth.
        """
        if depth_map is None or depth_map.size == 0:
            return float("nan")

        x, y, w, h = bbox
        ih, iw = depth_map.shape[:2]
        scale = roi_scale if roi_scale is not None else self._cfg.depth_roi_scale
        scale = max(0.1, min(1.0, scale))

        # Calculate central sub-region
        margin_x = int(w * (1.0 - scale) / 2.0)
        margin_y = int(h * (1.0 - scale) / 2.0)

        x0 = max(0, x + margin_x)
        x1 = min(iw, x + w - margin_x)
        y0 = max(0, y + margin_y)
        y1 = min(ih, y + h - margin_y)

        if x0 >= x1 or y0 >= y1:
            return float("nan")

        roi = depth_map[y0:y1, x0:x1]

        # Convert uint16 mm to float32 meters if necessary
        if roi.dtype == np.uint16:
            roi_m = roi.astype(np.float32) * 0.001
        else:
            roi_m = roi.astype(np.float32)

        # Gate on valid finite range
        min_d = self._cfg.min_valid_depth
        max_d = self._cfg.max_valid_depth
        valid_mask = np.isfinite(roi_m) & (roi_m >= min_d) & (roi_m <= max_d)
        valid_depths = roi_m[valid_mask]

        if valid_depths.size == 0:
            return float("nan")

        # Statistical Outlier Rejection:
        # 1. Take median as initial robust central estimate
        median_d = float(np.median(valid_depths))
        std_d = float(np.std(valid_depths))

        # 2. Filter pixels within k standard deviations of median
        k = self._cfg.depth_outlier_std_factor
        threshold = max(0.05, k * std_d)
        inlier_mask = np.abs(valid_depths - median_d) <= threshold
        inliers = valid_depths[inlier_mask]

        if inliers.size > 0:
            return float(np.median(inliers))
        return median_d

    def project_detection_3d(
        self,
        det: Any,
        depth_map: np.ndarray | None,
    ) -> tuple[float, float, float] | None:
        """
        Process an ObjectDetection, extract its robust depth, calculate true bearing,
        and compute its 3D optical coordinates.

        Mutates:
            det.depth_m
            det.bearing_deg

        Returns:
            (X, Y, Z) in optical coordinates if valid, else None.
        """
        depth_m = self.extract_filtered_depth(depth_map, det.bbox)
        u, v = det.centre_px

        if math.isfinite(depth_m):
            det.depth_m = depth_m
            det.bearing_deg = self.compute_bearing_deg(u)
            x, y, z = self.deproject_pixel(u, v, depth_m)
            return (x, y, z)
        else:
            det.depth_m = float("nan")
            det.bearing_deg = self.compute_bearing_deg(u)
            return None
