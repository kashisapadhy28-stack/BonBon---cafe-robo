"""
bonbon_vision.detectors.dual_yolo_detector
==========================================
Production Dual-YOLO Object Detector integrating standard COCO YOLO
and fine-tuned Hospital YOLO11 with DetectionFusionEngine.

Subclasses BaseDetector and returns native ObjectDetection dataclasses.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from ..config.vision_config import DetectorConfig
from .base_detector import BaseDetector, ObjectDetection

# Import Dual-Model Engine and Fusion Engine from hospital_dual_yolo
from .dual_model_engine import DualModelConfig, DualModelEngine
from ..fusion.fusion_engine import DetectionFusionEngine

logger = logging.getLogger(__name__)


class DualYoloDetector(BaseDetector):
    """
    Dual YOLO (COCO + Hospital) Object Detector for BonBon Vision.
    Fuses general context objects with hospital-specific items.
    """

    def __init__(
        self,
        cfg: DetectorConfig,
        hfov_deg: float = 60.0,
        spatial_projector: Any = None,
        hospital_model_path: str = "",
    ) -> None:
        super().__init__(cfg, hfov_deg, spatial_projector)
        
        # Configure paths
        coco_path = cfg.model_path or "/home/arc/hospital-object-detection/yolo11n.pt"
        hosp_path = hospital_model_path or "/home/arc/Downloads/hospital-object-detection/runs/detect/runs/train/hospital_yolo11/weights/best.pt"

        self.dual_cfg = DualModelConfig(
            coco_model_path=coco_path,
            hospital_model_path=hosp_path,
            coco_conf=cfg.confidence_threshold if cfg.confidence_threshold > 0 else 0.50,
            hospital_conf=0.60,
            device=cfg.device or "auto",
            half_precision=cfg.half_precision,
        )
        self.engine = DualModelEngine(self.dual_cfg)
        self.fusion = DetectionFusionEngine(strict_false_positive_guard=True)

    @property
    def backend_name(self) -> str:
        return "dual_yolo"

    def load_model(self) -> None:
        """Loads and warms up both YOLO models."""
        try:
            logger.info("detector=dual_yolo event=loading_models")
            self.engine.load_models()
            self._is_degraded = False
            logger.info("detector=dual_yolo event=models_ready")
        except Exception as exc:
            logger.error("detector=dual_yolo event=load_failed error=%r", str(exc))
            self._enter_degraded(f"Model load failed: {exc}")

    def _detect_impl(self, bgr: np.ndarray) -> list[ObjectDetection]:
        """
        Executes dual inference + fusion.
        Depth & bearing are automatically computed by BaseDetector after return.
        """
        if not self.engine.is_loaded:
            return []

        coco_dets, hosp_dets, timings = self.engine.infer_raw(bgr)
        fused_list = self.fusion.fuse(coco_dets, hosp_dets)

        detections: list[ObjectDetection] = []
        for fd in fused_list:
            det = ObjectDetection(
                class_id=fd.class_id,
                class_name=fd.class_name,
                confidence=fd.confidence,
                bbox=fd.bbox_xywh,  # (x, y, w, h)
            )
            detections.append(det)

        return detections
