"""
hospital_dual_yolo.detectors.taxonomy
=====================================
Unified Class Taxonomy & Conflict Resolution Mappings for Dual YOLO System.

Models:
1. Standard COCO YOLO (80 classes)
2. Hospital YOLO11 (8 classes: person, hospital_bed, wheelchair, iv_stand,
   medical_monitor, stretcher, oxygen_cylinder, fire_extinguisher)
"""

from __future__ import annotations
from typing import Dict, List, Set, Tuple

# ── COCO Class Names (80 classes) ─────────────────────────────────────────────
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

# ── Hospital YOLO11 Class Names (8 classes) ───────────────────────────────────
HOSPITAL_CLASSES: dict[int, str] = {
    0: "person",
    1: "hospital_bed",
    2: "wheelchair",
    3: "iv_stand",
    4: "medical_monitor",
    5: "stretcher",
    6: "oxygen_cylinder",
    7: "fire_extinguisher",
}

# ── Unified Global Class Taxonomy (87 Unique Classes) ─────────────────────────
# Index 0-79: COCO classes
# Index 101-107: Unique Hospital Domain classes (100+ series for clear distinction)
UNIFIED_CLASS_NAMES: dict[int, str] = {
    **COCO_CLASSES,
    101: "hospital_bed",
    102: "wheelchair",
    103: "iv_stand",
    104: "medical_monitor",
    105: "stretcher",
    106: "oxygen_cylinder",
    107: "fire_extinguisher",
}

# Map Hospital model local class index to Global Unified ID
HOSPITAL_LOCAL_TO_GLOBAL: dict[int, int] = {
    0: 0,    # person -> 0 (Shared)
    1: 101,  # hospital_bed -> 101
    2: 102,  # wheelchair -> 102
    3: 103,  # iv_stand -> 103
    4: 104,  # medical_monitor -> 104
    5: 105,  # stretcher -> 105
    6: 106,  # oxygen_cylinder -> 106
    7: 107,  # fire_extinguisher -> 107
}

# ── Class Conflict & Override Rules ───────────────────────────────────────────
# When a Hospital detection overlaps with a COCO detection (IoU >= threshold),
# suppress the generic COCO detection in favor of the specialized hospital detection.
HOSPITAL_OVERRIDE_RULES: dict[str, set[str]] = {
    "hospital_bed": {"bed", "couch", "dining table"},
    "stretcher": {"bed", "couch", "bench"},
    "wheelchair": {"chair", "couch"},
    "medical_monitor": {"tv", "laptop", "cell phone"},
    "fire_extinguisher": {"bottle", "fire hydrant"},
    "oxygen_cylinder": {"bottle", "vase"},
}
