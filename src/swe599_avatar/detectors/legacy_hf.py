"""Phase-1 legacy HuggingFace deepfake detection baselines (2023-2024 checkpoints)."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

import numpy as np

from swe599_avatar.detectors.base import BaseDetector, DetectorResult


@dataclass(frozen=True)
class LegacySpec:
    key: str
    name: str
    modality: str  # "image" or "video"
    repo_id: str
    fallback_processor: str
    input_stream: str  # "2d", "16", or "32"


LEGACY_SPECS: Dict[str, LegacySpec] = {
    "siglip2": LegacySpec(
        "siglip2", "SigLIP2_2D", "image",
        "prithivMLmods/Deepfake-Detect-Siglip2", "google/siglip2-base-patch16-224", "2d",
    ),
    "vit": LegacySpec(
        "vit", "ViT_2D", "image",
        "dima806/deepfake_vs_real_image_detection", "google/vit-base-patch16-224", "2d",
    ),
    "vitv2": LegacySpec(
        "vitv2", "ViTv2_2D", "image",
        "prithivMLmods/Deep-Fake-Detector-v2-Model", "google/vit-base-patch16-224", "2d",
    ),
    "videomae_b": LegacySpec(
        "videomae_b", "VideoMAE_B", "video",
        "Ammar2k/videomae-base-finetuned-deepfake-subset", "MCG-NJU/videomae-base", "16",
    ),
    "videomae_l": LegacySpec(
        "videomae_l", "VideoMAE_L", "video",
        "shylhy/videomae-large-finetuned-deepfake-subset", "MCG-NJU/videomae-large", "32",
    ),
}


def resolve_fake_indices(id2label: Mapping[int | str, str]) -> List[int]:
    """Identify output class indices corresponding to fake/deepfake predictions."""
    keywords = ("fake", "deep", "ai", "synth", "manip", "spoof", "artificial")
    idx = [int(k) for k, v in id2label.items() if any(w in str(v).lower() for w in keywords)]
    return idx if idx else [1]


class LegacyHFDetector(BaseDetector):
    """Unified wrapper for Phase-1 2D image and 3D VideoMAE HuggingFace baselines."""

    family = "Legacy_2024"

    def __init__(self, spec: LegacySpec, device: Optional[str] = None):
        self.spec = spec
        self.name = spec.name
        self.input_stream = spec.input_stream
        self._device = device
        self._model = None
        self._processor = None
        self._fake_idx: List[int] = [1]
        self._req_frames: int = 16

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
            AutoModelForVideoClassification,
        )

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._processor = AutoImageProcessor.from_pretrained(self.spec.repo_id)
        except Exception:
            self._processor = AutoImageProcessor.from_pretrained(self.spec.fallback_processor)

        cls = (
            AutoModelForImageClassification
            if self.spec.modality == "image"
            else AutoModelForVideoClassification
        )
        self._model = cls.from_pretrained(self.spec.repo_id).to(self._device).eval()
        self._fake_idx = resolve_fake_indices(self._model.config.id2label)
        self._req_frames = int(getattr(self._model.config, "num_frames", 16))

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        self.load()
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        with torch.no_grad():
            if self.spec.modality == "image":
                imgs = [Image.fromarray(f) for f in frames]
                inputs = self._processor(images=imgs, return_tensors="pt").to(self._device)
                logits = self._model(**inputs).logits
                prob = float(torch.softmax(logits, dim=-1)[:, self._fake_idx].sum(dim=-1).mean())
            else:
                seq = frames
                if len(seq) != self._req_frames:
                    idx = np.linspace(0, len(seq) - 1, self._req_frames, dtype=int)
                    seq = seq[idx]
                vid = [seq[i] for i in range(len(seq))]
                try:
                    inputs = self._processor(vid, return_tensors="pt").to(self._device)
                except Exception:
                    inputs = self._processor(videos=vid, return_tensors="pt").to(self._device)
                logits = self._model(**inputs).logits
                prob = float(torch.softmax(logits, dim=-1)[0, self._fake_idx].sum())
        if self._device == "cuda":
            torch.cuda.synchronize()
        return DetectorResult(
            model_name=self.name,
            family=self.family,
            fake_prob=prob,
            raw_score=prob,
            latency_s=time.perf_counter() - t0,
        )

    def unload(self) -> None:
        if self._model is not None:
            del self._model, self._processor
            self._model = None
            self._processor = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
