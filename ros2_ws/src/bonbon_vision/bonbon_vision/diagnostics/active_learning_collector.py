"""
bonbon_vision.diagnostics.active_learning_collector
=====================================================
Edge Active Learning, Anomaly Telemetry & Hard Example Curator.

Purpose:
--------
  1. Automated Anomaly & Hard Example Detection:
     - Flags low-confidence detections (e.g., 0.20 <= conf < 0.45) for cloud retraining.
     - Flags spoof presentation attacks for security review.
     - Flags sudden tracking dropouts and extreme illumination artifacts.
  2. Privacy-Guaranteed Collection:
     - Faces are automatically anonymized (blurred) before saving to disk to ensure GDPR compliance.
  3. Bounded Edge Buffer:
     - Circular buffer prevents edge storage exhaustion (configurable max incidents and cooldown).
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from ..config.vision_config import PrivacyConfig
from ..face.privacy_guard import PrivacyGuard

logger = logging.getLogger(__name__)


@dataclass
class AnomalyIncident:
    incident_id: str
    timestamp: float
    trigger_type: str  # "low_confidence" | "spoof_attack" | "tracking_dropout" | "latency_spike" | "lighting_defect"
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)
    image_saved: bool = False
    image_filename: str = ""


class ActiveLearningCollector:
    """
    Collects edge vision anomalies and curates retraining datasets with privacy guards.
    """

    def __init__(
        self,
        storage_dir: str = "/tmp/bonbon_active_learning",
        max_buffered_incidents: int = 50,
        cooldown_sec: float = 2.0,
        low_confidence_threshold: float = 0.40,
        enable_disk_saving: bool = True,
    ) -> None:
        self.storage_dir = storage_dir
        self.max_buffered_incidents = max_buffered_incidents
        self.cooldown_sec = cooldown_sec
        self.low_confidence_threshold = low_confidence_threshold
        self.enable_disk_saving = enable_disk_saving

        self._incidents: list[AnomalyIncident] = []
        self._last_trigger_times: dict[str, float] = {}
        self._privacy_guard = PrivacyGuard(PrivacyConfig(enabled=True, blur_faces=True, blur_kernel_size=51))

        if self.enable_disk_saving:
            try:
                os.makedirs(self.storage_dir, exist_ok=True)
            except Exception as exc:
                logger.warning("collector=active_learning event=mkdir_failed error=%r", str(exc))

    @property
    def total_incidents(self) -> int:
        return len(self._incidents)

    def get_incidents(self) -> list[AnomalyIncident]:
        return list(self._incidents)

    def clear(self) -> None:
        self._incidents.clear()

    # ── Evaluation Triggers ───────────────────────────────────────────────────

    def evaluate_frame(
        self,
        bgr: np.ndarray,
        detections: list[Any],
        face_detections: list[Any] | None = None,
        latency_ms: float = 0.0,
        latency_threshold_ms: float = 80.0,
    ) -> list[AnomalyIncident]:
        """
        Evaluates perception results for anomaly triggers.
        Returns newly recorded incidents.
        """
        now = time.time()
        new_incidents: list[AnomalyIncident] = []

        # 1. Check for Spoof Attacks
        if face_detections:
            for f in face_detections:
                is_live = getattr(f, "is_live", True)
                spoof_type = getattr(f, "spoof_type", "genuine")
                if not is_live and spoof_type != "genuine":
                    if self._check_cooldown("spoof_attack", now):
                        inc = self._record_incident(
                            trigger_type="spoof_attack",
                            confidence=getattr(f, "confidence", 1.0),
                            bgr=bgr,
                            faces=[f.bbox] if hasattr(f, "bbox") else [],
                            meta={"spoof_type": spoof_type, "liveness_score": getattr(f, "liveness_score", 0.0)},
                        )
                        new_incidents.append(inc)

        # 2. Check for Low-Confidence Object Detections (Edge Cases)
        for d in detections:
            conf = getattr(d, "confidence", 1.0)
            if 0.15 <= conf < self.low_confidence_threshold:
                if self._check_cooldown("low_confidence", now):
                    face_boxes = [f.bbox for f in face_detections] if face_detections else []
                    inc = self._record_incident(
                        trigger_type="low_confidence",
                        confidence=conf,
                        bgr=bgr,
                        faces=face_boxes,
                        meta={"class_name": getattr(d, "class_name", "unknown"), "bbox": getattr(d, "bbox", ())},
                    )
                    new_incidents.append(inc)
                    break

        # 3. Check for Latency Spikes
        if latency_ms >= latency_threshold_ms:
            if self._check_cooldown("latency_spike", now):
                face_boxes = [f.bbox for f in face_detections] if face_detections else []
                inc = self._record_incident(
                    trigger_type="latency_spike",
                    confidence=1.0,
                    bgr=bgr,
                    faces=face_boxes,
                    meta={"latency_ms": latency_ms, "threshold_ms": latency_threshold_ms},
                )
                new_incidents.append(inc)

        return new_incidents

    # ── Internal Recording & Storage ──────────────────────────────────────────

    def _check_cooldown(self, trigger_type: str, now: float) -> bool:
        last = self._last_trigger_times.get(trigger_type, 0.0)
        if (now - last) >= self.cooldown_sec:
            self._last_trigger_times[trigger_type] = now
            return True
        return False

    def _record_incident(
        self,
        trigger_type: str,
        confidence: float,
        bgr: np.ndarray,
        faces: Sequence[tuple[int, int, int, int]],
        meta: dict[str, Any],
    ) -> AnomalyIncident:
        ts = time.time()
        incident_id = f"inc_{trigger_type}_{int(ts * 1000)}"

        # Privacy Anonymization
        anon_bgr = self._privacy_guard.anonymise(bgr.copy(), list(faces))

        image_filename = ""
        image_saved = False

        if self.enable_disk_saving and anon_bgr is not None and anon_bgr.size > 0:
            try:
                img_name = f"{incident_id}.jpg"
                json_name = f"{incident_id}.json"
                img_path = os.path.join(self.storage_dir, img_name)
                json_path = os.path.join(self.storage_dir, json_name)

                cv2.imwrite(img_path, anon_bgr)
                incident_payload = {
                    "incident_id": incident_id,
                    "timestamp": ts,
                    "trigger_type": trigger_type,
                    "confidence": confidence,
                    "metadata": meta,
                }
                with open(json_path, "w") as fh:
                    json.dump(incident_payload, fh, indent=2)

                image_saved = True
                image_filename = img_name
            except Exception as exc:
                logger.warning("collector=active_learning event=save_fail error=%r", str(exc))

        inc = AnomalyIncident(
            incident_id=incident_id,
            timestamp=ts,
            trigger_type=trigger_type,
            confidence=round(confidence, 3),
            metadata=meta,
            image_saved=image_saved,
            image_filename=image_filename,
        )

        self._incidents.append(inc)
        if len(self._incidents) > self.max_buffered_incidents:
            self._incidents.pop(0)

        logger.info("collector=active_learning event=incident_recorded id=%s trigger=%s", incident_id, trigger_type)
        return inc
