"""Abstract detector contract shared by all Legacy and 2025 SOTA detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class DetectorResult:
    """Standardized clip-level prediction output."""

    model_name: str
    family: str
    fake_prob: float
    raw_score: float
    latency_s: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """Unified interface for all 2D, 3D, and 2025 temporal forensic detectors."""

    name: str
    family: str

    def load(self) -> None:
        """Load model weights onto the active compute device."""

    @abstractmethod
    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        """Run inference on an RGB face sequence of shape (T, H, W, 3) uint8."""

    def unload(self) -> None:
        """Release GPU memory after sequential evaluation."""
