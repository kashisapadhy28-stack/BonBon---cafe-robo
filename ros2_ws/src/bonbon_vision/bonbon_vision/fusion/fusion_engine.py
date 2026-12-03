"""
hospital_dual_yolo.fusion.fusion_engine
=======================================
Production Fusion Engine with Strict False-Positive Filtering & Intra-Class NMS.

Filters Applied:
1. Intra-Class NMS: Merges fragmented multiple boxes of the same object (e.g. 3 boxes for 1 chair).
2. Context Guard: Drops appliances/coolers falsely detected as 'chair'.
3. Minimum Physical Size Gate: Rejects tiny floating boxes/slivers.
4. Confidence Quality Gate: Filters out weak noisy detections (< 0.60).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import numpy as np

from ..detectors.dual_model_engine import RawDetection
from ..detectors.taxonomy import (
    COCO_CLASSES,
    HOSPITAL_CLASSES,
    HOSPITAL_LOCAL_TO_GLOBAL,
    HOSPITAL_OVERRIDE_RULES,
    UNIFIED_CLASS_NAMES,
)
from .iou import calculate_containment_ratio, calculate_iou

logger = logging.getLogger(__name__)

# Minimum box dimensions (min_w, min_h, min_area)
MIN_SIZE_REQUIREMENTS: dict[str, tuple[int, int, int]] = {
    "chair": (65, 65, 5000),             # Eliminates small slivers/parts of chair
    "medical_monitor": (50, 45, 2500),
    "hospital_bed": (90, 70, 7000),
    "stretcher": (90, 70, 7000),
    "wheelchair": (60, 60, 4000),
    "oxygen_cylinder": (25, 45, 1200),
    "fire_extinguisher": (25, 45, 1200),
    "iv_stand": (20, 60, 1500),
    "dining table": (80, 60, 6000),
    "tv": (60, 45, 3000),
    "bottle": (20, 40, 800),
    "person": (50, 80, 5000),
}

# Strict confidence gates
CLASS_CONFIDENCE_GATES: dict[str, float] = {
    "chair": 0.62,              # Air-coolers/reflections around 0.50-0.58 get rejected
    "medical_monitor": 0.65,
    "hospital_bed": 0.60,
    "stretcher": 0.60,
    "wheelchair": 0.60,
    "oxygen_cylinder": 0.60,
    "fire_extinguisher": 0.60,
    "iv_stand": 0.60,
    "person": 0.50,
    "tv": 0.55,
    "bottle": 0.55,
    "dining table": 0.55,
}


@dataclass
class FusedDetection:
    """Unified detection output post-fusion."""
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    source_model: str
    fusion_tag: str

    @property
    def bbox_xywh(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    @property
    def is_person(self) -> bool:
        return self.class_id == 0 or self.class_name == "person"


class DetectionFusionEngine:
    """Orchestrates detection merging, conflict resolution, and strict false-positive rejection."""

    def __init__(
        self,
        person_iou_threshold: float = 0.50,
        fusion_mode: str = "priority_nms",
        conflict_iou_threshold: float = 0.35,
        conflict_containment_threshold: float = 0.50,
        same_class_nms_iou: float = 0.30,
        strict_false_positive_guard: bool = True,
    ) -> None:
        self.person_iou_thresh = person_iou_threshold
        self.conflict_iou_thresh = conflict_iou_threshold
        self.conflict_containment_thresh = conflict_containment_threshold
        self.same_class_nms_iou = same_class_nms_iou
        self.fp_guard = strict_false_positive_guard

    def fuse(
        self,
        coco_detections: list[RawDetection],
        hospital_detections: list[RawDetection],
    ) -> list[FusedDetection]:
        # Step 1: Apply Quality Gates (Min Confidence & Min Size)
        if self.fp_guard:
            coco_detections = self._apply_quality_gates(coco_detections)
            hospital_detections = self._apply_quality_gates(hospital_detections)

        # Step 2: Intra-Class NMS (Deduplicate fragmented chair/table boxes)
        coco_detections = self._apply_intraclass_nms(coco_detections)
        hospital_detections = self._apply_intraclass_nms(hospital_detections)

        fused_results: list[FusedDetection] = []

        coco_persons = [d for d in coco_detections if d.class_name == "person"]
        coco_others = [d for d in coco_detections if d.class_name != "person"]

        hosp_persons = [d for d in hospital_detections if d.class_name == "person"]
        hosp_others = [d for d in hospital_detections if d.class_name != "person"]

        # Step 3: Deduplicate Persons
        fused_persons = self._fuse_person_detections(coco_persons, hosp_persons)
        fused_results.extend(fused_persons)

        # Step 4: Hospital Override vs COCO
        surviving_coco_others = self._filter_coco_conflicts(coco_others, hosp_others)

        # Add hospital detections
        for hd in hosp_others:
            fused_results.append(
                FusedDetection(
                    bbox_xyxy=hd.bbox_xyxy,
                    confidence=hd.confidence,
                    class_id=hd.global_class_id,
                    class_name=hd.class_name,
                    source_model="hospital",
                    fusion_tag="direct_hospital",
                )
            )

        # Add surviving clean COCO detections
        for cd in surviving_coco_others:
            fused_results.append(
                FusedDetection(
                    bbox_xyxy=cd.bbox_xyxy,
                    confidence=cd.confidence,
                    class_id=cd.global_class_id,
                    class_name=cd.class_name,
                    source_model="coco",
                    fusion_tag="direct_coco",
                )
            )

        fused_results.sort(key=lambda d: d.confidence, reverse=True)
        return fused_results

    def _apply_quality_gates(self, detections: list[RawDetection]) -> list[RawDetection]:
        valid: list[RawDetection] = []
        for det in detections:
            min_conf = CLASS_CONFIDENCE_GATES.get(det.class_name, 0.60)
            if det.confidence < min_conf:
                continue

            x1, y1, x2, y2 = det.bbox_xyxy
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            area = w * h

            if det.class_name in MIN_SIZE_REQUIREMENTS:
                req_w, req_h, req_area = MIN_SIZE_REQUIREMENTS[det.class_name]
                if w < req_w or h < req_h or area < req_area:
                    continue

            valid.append(det)
        return valid

    def _apply_intraclass_nms(self, detections: list[RawDetection]) -> list[RawDetection]:
        """Suppresses redundant, overlapping sub-boxes of the exact same class."""
        if len(detections) <= 1:
            return detections

        # Group by class_name
        by_class: dict[str, list[RawDetection]] = {}
        for d in detections:
            by_class.setdefault(d.class_name, []).append(d)

        surviving: list[RawDetection] = []

        for c_name, d_list in by_class.items():
            # Sort highest confidence first
            d_list.sort(key=lambda x: x.confidence, reverse=True)
            keep: list[RawDetection] = []

            for candidate in d_list:
                should_keep = True
                for accepted in keep:
                    iou = calculate_iou(candidate.bbox_xyxy, accepted.bbox_xyxy)
                    containment = max(
                        calculate_containment_ratio(candidate.bbox_xyxy, accepted.bbox_xyxy),
                        calculate_containment_ratio(accepted.bbox_xyxy, candidate.bbox_xyxy),
                    )
                    # If high overlap or one box is inside another
                    if iou >= self.same_class_nms_iou or containment >= 0.60:
                        should_keep = False
                        break

                if should_keep:
                    keep.append(candidate)

            surviving.extend(keep)

        return surviving

    def _fuse_person_detections(
        self,
        coco_persons: list[RawDetection],
        hosp_persons: list[RawDetection],
    ) -> list[FusedDetection]:
        matched_hosp_indices: set[int] = set()
        matched_coco_indices: set[int] = set()
        fused: list[FusedDetection] = []

        for c_idx, c_det in enumerate(coco_persons):
            best_iou = 0.0
            best_h_idx = -1

            for h_idx, h_det in enumerate(hosp_persons):
                if h_idx in matched_hosp_indices:
                    continue
                iou = calculate_iou(c_det.bbox_xyxy, h_det.bbox_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_h_idx = h_idx

            if best_iou >= self.person_iou_thresh and best_h_idx != -1:
                h_det = hosp_persons[best_h_idx]
                matched_coco_indices.add(c_idx)
                matched_hosp_indices.add(best_h_idx)

                merged_box = h_det.bbox_xyxy if h_det.confidence >= c_det.confidence else c_det.bbox_xyxy
                merged_conf = max(h_det.confidence, c_det.confidence)

                fused.append(
                    FusedDetection(
                        bbox_xyxy=merged_box,
                        confidence=merged_conf,
                        class_id=0,
                        class_name="person",
                        source_model="fused_person",
                        fusion_tag="deduplicated_person",
                    )
                )

        for c_idx, c_det in enumerate(coco_persons):
            if c_idx not in matched_coco_indices:
                fused.append(
                    FusedDetection(
                        bbox_xyxy=c_det.bbox_xyxy,
                        confidence=c_det.confidence,
                        class_id=0,
                        class_name="person",
                        source_model="coco",
                        fusion_tag="direct_coco",
                    )
                )

        for h_idx, h_det in enumerate(hosp_persons):
            if h_idx not in matched_hosp_indices:
                fused.append(
                    FusedDetection(
                        bbox_xyxy=h_det.bbox_xyxy,
                        confidence=h_det.confidence,
                        class_id=0,
                        class_name="person",
                        source_model="hospital",
                        fusion_tag="direct_hospital",
                    )
                )

        return fused

    def _filter_coco_conflicts(
        self,
        coco_others: list[RawDetection],
        hosp_others: list[RawDetection],
    ) -> list[RawDetection]:
        if not hosp_others or not coco_others:
            return coco_others

        surviving: list[RawDetection] = []

        for c_det in coco_others:
            is_suppressed = False
            c_name = c_det.class_name

            for h_det in hosp_others:
                h_name = h_det.class_name
                conflicting_coco_classes = HOSPITAL_OVERRIDE_RULES.get(h_name, set())

                if c_name in conflicting_coco_classes:
                    iou = calculate_iou(c_det.bbox_xyxy, h_det.bbox_xyxy)
                    containment = max(
                        calculate_containment_ratio(c_det.bbox_xyxy, h_det.bbox_xyxy),
                        calculate_containment_ratio(h_det.bbox_xyxy, c_det.bbox_xyxy),
                    )

                    if (iou >= self.conflict_iou_thresh) or (containment >= self.conflict_containment_thresh):
                        is_suppressed = True
                        break

            if not is_suppressed:
                surviving.append(c_det)

        return surviving
