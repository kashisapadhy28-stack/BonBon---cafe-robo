"""
bonbon_vision.face.liveness_detector
====================================
Silent multi-modal face anti-spoofing and liveness detection.

Defense Mechanisms:
-------------------
  1. Texture & High-Frequency Specular Analysis (2D RGB):
     - Laplacian gradient variance and Fourier frequency spectrum analysis.
     - Detects printed paper texture, color gamut clipping, and screen refresh/moiré patterns.
  2. 3D Facial Depth Curvature Analysis (3D RGB-D):
     - Analyzes metric depth gradient across facial landmarks.
     - A genuine human head is a 3D convex structure with nose-to-ear/cheek depth delta
       0.03m <= Delta_z <= 0.15m.
     - A 2D presentation attack (flat photo, tablet, printed cardboard) exhibits near-zero
       depth variation (Delta_z < 0.015m) or severe sensor planar reflection.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LivenessResult:
    """Detailed anti-spoofing inspection outcome."""

    is_live: bool
    liveness_score: float  # [0.0, 1.0] (higher = more likely authentic live human)
    spoof_type: str  # "genuine" | "2d_photo_print" | "screen_replay" | "depth_planar"
    texture_score: float
    depth_score: float


class LivenessDetector:
    """
    Passive RGB-D anti-spoofing classifier.
    """

    def __init__(
        self,
        liveness_threshold: float = 0.50,
        min_depth_variation_m: float = 0.025,
        max_depth_variation_m: float = 0.25,
    ) -> None:
        self.threshold = liveness_threshold
        self.min_depth_var = min_depth_variation_m
        self.max_depth_var = max_depth_variation_m

    def check_liveness(
        self,
        face_bgr: np.ndarray,
        depth_roi: np.ndarray | None = None,
    ) -> LivenessResult:
        """
        Evaluate facial crop and depth map for liveness and presentation attacks.
        """
        if face_bgr is None or face_bgr.size == 0 or face_bgr.shape[0] < 10 or face_bgr.shape[1] < 10:
            return LivenessResult(
                is_live=False,
                liveness_score=0.0,
                spoof_type="invalid_input",
                texture_score=0.0,
                depth_score=0.0,
            )

        # 1. RGB Texture & Specular Frequency Analysis
        texture_score, texture_spoof = self._analyze_texture(face_bgr)

        # 2. 3D Depth Curvature Analysis (if depth ROI is available)
        if depth_roi is not None and depth_roi.size > 0:
            depth_score, depth_spoof = self._analyze_depth_curvature(depth_roi)
            # Fused multi-modal confidence: 40% texture + 60% 3D depth geometry
            combined_score = 0.40 * texture_score + 0.60 * depth_score
            primary_spoof = depth_spoof if depth_score < 0.50 else texture_spoof
        else:
            # Fallback to texture-only analysis
            combined_score = texture_score
            depth_score = 1.0
            primary_spoof = texture_spoof

        is_live = combined_score >= self.threshold
        final_spoof = "genuine" if is_live else primary_spoof

        return LivenessResult(
            is_live=is_live,
            liveness_score=round(float(combined_score), 3),
            spoof_type=final_spoof,
            texture_score=round(float(texture_score), 3),
            depth_score=round(float(depth_score), 3),
        )

    def _analyze_texture(self, face_bgr: np.ndarray) -> tuple[float, str]:
        """Examines Laplacian sharpness, Fourier frequency distribution, and color saturation."""
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        # Laplacian gradient variance (sharpness / blurriness)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # HSV saturation check (screen replays often show over-saturation or unnatural white balance)
        hsv = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2HSV)
        sat_mean = np.mean(hsv[:, :, 1])

        # Frequency domain analysis (Fourier transform to detect screen moire / halftone print dots)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.maximum(1e-5, np.abs(fshift)))

        h, w = gray.shape
        cy, cx = h // 2, w // 2
        # Ratio of high-frequency energy outside central low-frequency circle
        r = min(h, w) // 4
        y_idx, x_idx = np.ogrid[:h, :w]
        mask_center = (x_idx - cx)**2 + (y_idx - cy)**2 <= r**2
        low_energy = np.mean(magnitude_spectrum[mask_center])
        high_energy = np.mean(magnitude_spectrum[~mask_center]) if np.any(~mask_center) else low_energy
        hf_ratio = high_energy / max(1e-3, low_energy)

        # Heuristic scoring
        score = 0.50
        spoof_type = "genuine"

        # Laplacian sharpness evaluation
        if laplacian_var < 20.0:  # Very blurry / low-resolution print
            score -= 0.35
            spoof_type = "2d_photo_print"
        elif 30.0 <= laplacian_var <= 900.0:
            score += 0.30

        # High-frequency artifact penalty (moire / halftone screen grid)
        if hf_ratio > 1.25 or (sat_mean > 210 and laplacian_var > 600):
            score -= 0.30
            spoof_type = "screen_replay"
        else:
            score += 0.20

        score = max(0.0, min(1.0, score))
        return score, spoof_type

    def _analyze_depth_curvature(self, depth_roi: np.ndarray) -> tuple[float, str]:
        """Evaluates 3D convexity and metric variance across facial bounding box."""
        # Filter valid depth pixels (0.15m to 5.0m)
        valid_mask = np.isfinite(depth_roi) & (depth_roi > 0.15) & (depth_roi < 5.0)
        valid_depth = depth_roi[valid_mask]

        if valid_depth.size < 20:
            # Insufficient depth points — neutral score
            return 0.50, "genuine"

        # Compute metric depth variation
        d_min = np.percentile(valid_depth, 5)
        d_max = np.percentile(valid_depth, 95)
        d_range = float(d_max - d_min)
        d_std = float(np.std(valid_depth))

        # Check for planar presentation attacks (flat photos / screen replays)
        if d_range < self.min_depth_var or d_std < 0.008:
            # Extremely flat surface — 2D attack detected
            score = 0.10
            spoof_type = "depth_planar"
        elif self.min_depth_var <= d_range <= self.max_depth_var and 0.010 <= d_std <= 0.080:
            # Natural 3D head curvature
            score = 0.95
            spoof_type = "genuine"
        else:
            # Excessive depth noise (likely background leakage or occlusion)
            score = 0.45
            spoof_type = "depth_irregular"

        return score, spoof_type
