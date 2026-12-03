"""
hospital_dual_yolo.detectors.dual_model_engine
==============================================
Dual YOLO Model Loading, Device Allocation, Warmup & Inference Engine.
Handles both standard COCO YOLO and fine-tuned Hospital YOLO11 models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from .taxonomy import (
    COCO_CLASSES,
    HOSPITAL_CLASSES,
    HOSPITAL_LOCAL_TO_GLOBAL,
    UNIFIED_CLASS_NAMES,
)

logger = logging.getLogger(__name__)


@dataclass
class RawDetection:
    """Raw bounding box output from a single YOLO model."""
    bbox_xyxy: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    local_class_id: int
    global_class_id: int
    class_name: str
    source_model: str  # 'coco' | 'hospital'

    @property
    def bbox_xywh(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))


@dataclass
class DualModelConfig:
    """Configuration for Dual YOLO Inference Engine."""
    coco_model_path: str = "/home/arc/hospital-object-detection/yolo11n.pt"
    hospital_model_path: str = "/home/arc/Downloads/hospital-object-detection/runs/detect/runs/train/hospital_yolo11/weights/best.pt"
    
    windows_coco_path: str = r"yolo11n.pt"
    windows_hospital_path: str = r"C:\hospital-object-detection\runs\detect\runs\train\hospital_yolo11\weights\best.pt"
    
    device: str = "auto"
    imgsz: int = 640
    half_precision: bool = True
    
    coco_conf: float = 0.50
    coco_iou: float = 0.45
    
    # Hospital specific threshold raised to 0.60 to eliminate false reflections
    hospital_conf: float = 0.60
    hospital_iou: float = 0.45


class DualModelEngine:
    """Manages loading, device configuration, warmup, and inference."""

    def __init__(self, config: Optional[DualModelConfig] = None) -> None:
        self.cfg = config or DualModelConfig()
        self.device = self._resolve_device(self.cfg.device)
        self.use_cuda = "cuda" in self.device
        
        self.coco_model: Optional[YOLO] = None
        self.hospital_model: Optional[YOLO] = None
        self.is_loaded: bool = False

    def _resolve_device(self, target: str) -> str:
        if target == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return target

    def _resolve_path(self, linux_path: str, win_path: str) -> str:
        if Path(linux_path).exists():
            return str(Path(linux_path))
        if Path(win_path).exists():
            return str(Path(win_path))
        if Path(Path(win_path).name).exists():
            return str(Path(Path(win_path).name))
        return linux_path

    def load_models(self) -> None:
        coco_p = self._resolve_path(self.cfg.coco_model_path, self.cfg.windows_coco_path)
        hosp_p = self._resolve_path(self.cfg.hospital_model_path, self.cfg.windows_hospital_path)
        
        logger.info(f"Loading COCO YOLO model from: {coco_p} on {self.device}")
        self.coco_model = YOLO(coco_p)
        
        logger.info(f"Loading Hospital YOLO11 model from: {hosp_p} on {self.device}")
        self.hospital_model = YOLO(hosp_p)
        
        self.warmup()
        self.is_loaded = True

    def warmup(self) -> None:
        dummy = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), dtype=np.uint8)
        predict_kwargs = {"device": self.device, "verbose": False}
        if self.use_cuda and self.cfg.half_precision:
            predict_kwargs["half"] = True

        if self.coco_model is not None:
            self.coco_model(dummy, imgsz=self.cfg.imgsz, **predict_kwargs)
        if self.hospital_model is not None:
            self.hospital_model(dummy, imgsz=self.cfg.imgsz, **predict_kwargs)

    def infer_raw(
        self, bgr_frame: np.ndarray
    ) -> tuple[list[RawDetection], list[RawDetection], dict[str, float]]:
        if not self.is_loaded:
            raise RuntimeError("Models are not loaded. Call load_models() first.")

        timings: dict[str, float] = {}
        predict_kwargs = {"device": self.device, "verbose": False}
        if self.use_cuda and self.cfg.half_precision:
            predict_kwargs["half"] = True

        # 1. COCO Inference
        t0 = time.monotonic()
        coco_results = self.coco_model(
            bgr_frame,
            conf=self.cfg.coco_conf,
            iou=self.cfg.coco_iou,
            imgsz=self.cfg.imgsz,
            **predict_kwargs,
        )
        timings["coco_ms"] = (time.monotonic() - t0) * 1000.0

        # 2. Hospital Inference
        t1 = time.monotonic()
        hosp_results = self.hospital_model(
            bgr_frame,
            conf=self.cfg.hospital_conf,
            iou=self.cfg.hospital_iou,
            imgsz=self.cfg.imgsz,
            **predict_kwargs,
        )
        timings["hospital_ms"] = (time.monotonic() - t1) * 1000.0
        timings["total_inference_ms"] = timings["coco_ms"] + timings["hospital_ms"]

        # Parse COCO
        coco_dets: list[RawDetection] = []
        for res in coco_results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                local_cls = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = tuple(map(int, box.xyxy[0].cpu().numpy()))
                name = COCO_CLASSES.get(local_cls, f"coco_{local_cls}")
                
                coco_dets.append(
                    RawDetection(
                        bbox_xyxy=xyxy,
                        confidence=conf,
                        local_class_id=local_cls,
                        global_class_id=local_cls,
                        class_name=name,
                        source_model="coco",
                    )
                )

        # Parse Hospital
        hosp_dets: list[RawDetection] = []
        for res in hosp_results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                local_cls = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = tuple(map(int, box.xyxy[0].cpu().numpy()))
                name = HOSPITAL_CLASSES.get(local_cls, f"hosp_{local_cls}")
                global_cls = HOSPITAL_LOCAL_TO_GLOBAL.get(local_cls, 100 + local_cls)
                
                hosp_dets.append(
                    RawDetection(
                        bbox_xyxy=xyxy,
                        confidence=conf,
                        local_class_id=local_cls,
                        global_class_id=global_cls,
                        class_name=name,
                        source_model="hospital",
                    )
                )

        return coco_dets, hosp_dets, timings
