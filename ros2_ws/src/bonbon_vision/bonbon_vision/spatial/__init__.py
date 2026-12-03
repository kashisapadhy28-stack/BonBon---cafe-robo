"""
bonbon_vision.spatial
=====================
3D spatial perception, pinhole camera de-projection, depth statistical outlier
filtering, and TF2 coordinate frame transformations for Bonbon Robot.
"""

from .spatial_projector import PinholeIntrinsics, SpatialProjector
from .tf_bridge import TFBridge

__all__ = [
    "PinholeIntrinsics",
    "SpatialProjector",
    "TFBridge",
]
