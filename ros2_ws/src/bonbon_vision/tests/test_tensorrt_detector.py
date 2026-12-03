"""
Unit tests for TensorRTDetector (Phase 2).
"""

import numpy as np
import pytest

from bonbon_vision.config.vision_config import DetectorConfig
from bonbon_vision.detectors.base_detector import ObjectDetection
from bonbon_vision.detectors.tensorrt_detector import TensorRTDetector
from bonbon_vision.spatial.spatial_projector import SpatialProjector


class TestTensorRTDetector:
    def test_init_and_simulated_load(self):
        cfg = DetectorConfig(
            backend="tensorrt",
            model_path="non_existent_engine.engine",
            img_size=640,
        )
        detector = TensorRTDetector(cfg, hfov_deg=60.0)
        assert detector.backend_name == "tensorrt"
        assert not detector.is_degraded

        # Calling load_model without real TRT engine should smoothly enter simulated mode without raising exception
        detector.load_model()
        assert detector._is_simulated

    def test_detect_simulated(self):
        cfg = DetectorConfig(
            backend="tensorrt",
            model_path="",
            img_size=640,
        )
        detector = TensorRTDetector(cfg, hfov_deg=60.0)
        detector.load_model()

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        depth = np.ones((480, 640), dtype=np.float32) * 2.5

        res = detector.detect(img, depth)
        assert not res.is_degraded
        assert len(res.detections) == 1
        det = res.detections[0]
        assert det.class_name == "person"
        assert det.class_id == 0
        assert det.confidence == pytest.approx(0.92)
        assert det.depth_m == pytest.approx(2.5)
        assert abs(det.bearing_deg) < 30.0

        detector.shutdown()

    def test_detect_with_spatial_projector(self):
        from bonbon_vision.config.vision_config import SpatialConfig

        cfg = DetectorConfig(
            backend="tensorrt",
            model_path="",
            img_size=640,
        )
        projector = SpatialProjector(SpatialConfig(camera_frame="camera_link"))
        detector = TensorRTDetector(cfg, hfov_deg=60.0, spatial_projector=projector)
        detector.load_model()

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        depth = np.ones((480, 640), dtype=np.float32) * 2.0

        res = detector.detect(img, depth)
        assert len(res.detections) == 1
        det = res.detections[0]
        assert det.position_3d is not None
        assert det.position_3d[2] == pytest.approx(2.0, rel=1e-1)

        detector.shutdown()

    def test_preprocessing(self):
        cfg = DetectorConfig(backend="tensorrt", img_size=320)
        detector = TensorRTDetector(cfg)

        img = np.full((480, 640, 3), 128, dtype=np.uint8)
        chw = detector._preprocess_bgr(img)
        assert chw.shape == (3, 320, 320)
        assert chw.dtype == np.float32
        assert np.max(chw) <= 1.0 and np.min(chw) >= 0.0

    def test_shutdown(self):
        cfg = DetectorConfig(backend="tensorrt")
        detector = TensorRTDetector(cfg)
        detector.shutdown()
        assert detector._context is None
        assert detector._engine is None
