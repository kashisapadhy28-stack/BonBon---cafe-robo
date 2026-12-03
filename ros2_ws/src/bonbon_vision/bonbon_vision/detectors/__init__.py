from .base_detector import BaseDetector, DetectionResult, ObjectDetection
from .mock_detector import MockDetector
from .fallback_manager import FallbackManager, DegradationTier
from .tensorrt_detector import TensorRTDetector

__all__ = [
    "BaseDetector",
    "DetectionResult",
    "ObjectDetection",
    "MockDetector",
    "FallbackManager",
    "DegradationTier",
    "TensorRTDetector",
]

try:
    from .yolo_detector import YoloDetector  # noqa: F401

    __all__.append("YoloDetector")
except ImportError:
    pass

try:
    from .dual_yolo_detector import DualYoloDetector  # noqa: F401

    __all__.append("DualYoloDetector")
except ImportError:
    pass
