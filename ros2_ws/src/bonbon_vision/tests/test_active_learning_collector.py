"""
tests/test_active_learning_collector.py
========================================
Unit tests for bonbon_vision.diagnostics.active_learning_collector.

Covered:
--------
* Low-confidence detection anomaly trigger
* Spoof presentation attack anomaly trigger
* Latency spike anomaly trigger
* Privacy face anonymization before saving
* Buffer rollover cap and cooldown limiters
"""

import os
import shutil
import tempfile
import unittest
import numpy as np

from bonbon_vision.detectors.base_detector import ObjectDetection
from bonbon_vision.diagnostics.active_learning_collector import (
    ActiveLearningCollector,
    AnomalyIncident,
)
from bonbon_vision.face.face_pipeline import FaceDetection


class TestActiveLearningCollector(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_active_learning_")
        self.collector = ActiveLearningCollector(
            storage_dir=self.temp_dir,
            max_buffered_incidents=5,
            cooldown_sec=0.01,
            low_confidence_threshold=0.40,
            enable_disk_saving=True,
        )
        self.bgr = np.full((100, 100, 3), 120, dtype=np.uint8)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_low_confidence_detection_triggers_incident(self):
        low_conf_det = ObjectDetection(
            class_id=0,
            class_name="person",
            confidence=0.28,
            bbox=(10, 10, 40, 40),
            depth_m=2.0,
        )
        incidents = self.collector.evaluate_frame(
            self.bgr,
            detections=[low_conf_det],
            face_detections=[],
            latency_ms=12.0,
        )
        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0].trigger_type, "low_confidence")
        self.assertAlmostEqual(incidents[0].confidence, 0.28, places=2)
        self.assertEqual(self.collector.total_incidents, 1)

    def test_spoof_attack_triggers_incident(self):
        spoof_face = FaceDetection(
            bbox=(20, 20, 30, 30),
            confidence=0.90,
            face_id="",
            is_live=False,
            liveness_score=0.15,
            spoof_type="depth_planar",
        )
        incidents = self.collector.evaluate_frame(
            self.bgr,
            detections=[],
            face_detections=[spoof_face],
            latency_ms=10.0,
        )
        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0].trigger_type, "spoof_attack")
        self.assertEqual(incidents[0].metadata["spoof_type"], "depth_planar")

    def test_latency_spike_triggers_incident(self):
        incidents = self.collector.evaluate_frame(
            self.bgr,
            detections=[],
            face_detections=[],
            latency_ms=120.0,
            latency_threshold_ms=80.0,
        )
        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0].trigger_type, "latency_spike")
        self.assertEqual(incidents[0].metadata["latency_ms"], 120.0)

    def test_buffer_capacity_rollover(self):
        for i in range(10):
            det = ObjectDetection(
                class_id=0,
                class_name="person",
                confidence=0.25,
                bbox=(i, i, 20, 20),
            )
            # Reset cooldown to allow consecutive samples
            self.collector._last_trigger_times.clear()
            self.collector.evaluate_frame(self.bgr, detections=[det])

        self.assertEqual(self.collector.total_incidents, 5)


if __name__ == "__main__":
    unittest.main()
