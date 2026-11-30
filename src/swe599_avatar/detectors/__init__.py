"""Detector interfaces and 2025 SOTA temporal forensic implementations."""

from swe599_avatar.detectors.base import BaseDetector, DetectorResult
from swe599_avatar.detectors.d3_iccv25 import D3Detector, compute_d3_features
from swe599_avatar.detectors.demamba_genvideo25 import (
    DeMambaDetector,
    preprocess_demamba_clips,
)
from swe599_avatar.detectors.effort_icml25 import (
    EffortDetector,
    decompose_weight_svd,
    preprocess_effort_frames,
)
from swe599_avatar.detectors.restrav_neurips25 import ReStraVDetector, compute_restrav_features

__all__ = [
    "BaseDetector",
    "DetectorResult",
    "D3Detector",
    "DeMambaDetector",
    "EffortDetector",
    "ReStraVDetector",
    "compute_d3_features",
    "compute_restrav_features",
    "decompose_weight_svd",
    "preprocess_demamba_clips",
    "preprocess_effort_frames",
]
