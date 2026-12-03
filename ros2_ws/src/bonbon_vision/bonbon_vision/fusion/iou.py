"""
hospital_dual_yolo.fusion.iou
=============================
Fast Bounding Box Geometry and IoU (Intersection-over-Union) Utilities.
"""

from __future__ import annotations
import numpy as np
from typing import Sequence, Tuple


def calculate_iou(
    box1: Sequence[int | float],
    box2: Sequence[int | float]
) -> float:
    """
    Computes Intersection over Union (IoU) of two bounding boxes.
    Format: (x1, y1, x2, y2)
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_w = max(0.0, x2 - x1)
    intersection_h = max(0.0, y2 - y1)
    intersection_area = intersection_w * intersection_h

    if intersection_area <= 0.0:
        return 0.0

    area1 = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union_area = area1 + area2 - intersection_area

    if union_area <= 0.0:
        return 0.0

    return float(intersection_area / union_area)


def calculate_containment_ratio(
    inner_candidate: Sequence[int | float],
    outer_candidate: Sequence[int | float]
) -> float:
    """
    Calculates what fraction of `inner_candidate` is inside `outer_candidate`.
    Useful for cases where one box is mostly contained within another (e.g., monitor on table).
    """
    x1 = max(inner_candidate[0], outer_candidate[0])
    y1 = max(inner_candidate[1], outer_candidate[1])
    x2 = min(inner_candidate[2], outer_candidate[2])
    y2 = min(inner_candidate[3], outer_candidate[3])

    intersection_w = max(0.0, x2 - x1)
    intersection_h = max(0.0, y2 - y1)
    intersection_area = intersection_w * intersection_h

    if intersection_area <= 0.0:
        return 0.0

    inner_area = max(0.0, (inner_candidate[2] - inner_candidate[0]) * (inner_candidate[3] - inner_candidate[1]))
    if inner_area <= 0.0:
        return 0.0

    return float(intersection_area / inner_area)


def compute_iou_matrix(
    boxes_a: list[tuple[int, int, int, int]],
    boxes_b: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """
    Computes pairwise IoU matrix between list A and list B of boxes.
    Returns: (len(A), len(B)) numpy float array.
    """
    n_a = len(boxes_a)
    n_b = len(boxes_b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float32)

    matrix = np.zeros((n_a, n_b), dtype=np.float32)
    for i, b_a in enumerate(boxes_a):
        for j, b_b in enumerate(boxes_b):
            matrix[i, j] = calculate_iou(b_a, b_b)
    return matrix
