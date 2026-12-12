"""Automated match boundary splitter for fixed-camera badminton videos.

Implements the frozen P30F pipeline with geometry auto-calibration and
calibration guard. Invoke via ``python -m matchsplit <video> --out <dir>``.
"""

from .config import P30F, calibrate_geometry, calibration_check, find_registered_config

__all__ = [
    "P30F",
    "calibrate_geometry",
    "calibration_check",
    "find_registered_config",
]
