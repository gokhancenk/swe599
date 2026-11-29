"""ReStraV: AI-Generated Video Detection via Perceptual Straightening (NeurIPS 2025).

Reference:
    Interno et al., "AI-Generated Video Detection via Perceptual Straightening",
    NeurIPS 2025 (GitHub: ChristianInterno/ReStraV).
"""

from __future__ import annotations

import gc
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from swe599_avatar.detectors.base import BaseDetector, DetectorResult

EncoderFn = Callable[[np.ndarray], np.ndarray]


def _pad_or_slice(arr: np.ndarray, length: int) -> np.ndarray:
    """Ensure fixed-length early-step prefix for the 21-D ReStraV descriptor."""
    if len(arr) >= length:
        return arr[:length]
    pad_val = float(arr[-1]) if len(arr) > 0 else 0.0
    return np.pad(arr, (0, length - len(arr)), mode="constant", constant_values=pad_val)


def compute_restrav_features(embeddings: np.ndarray, eps: float = 1e-8) -> Dict[str, Any]:
    """Compute ReStraV stepwise distances, turning angles (curvature), and 21-D descriptor.

    Args:
        embeddings: Frame [CLS] representation trajectory of shape (T, D) with T >= 3.
        eps: Numerical stability constant for near-zero step norms.

    Returns:
        Dictionary with turning angles in degrees, stepwise L2 distances, exact 21-D
        geometric descriptor (7 early distances + 6 early angles + 8 summary stats),
        and trajectory straightness ratio.
    """
    z = np.asarray(embeddings, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 3:
        raise ValueError(f"ReStraV requires embeddings of shape (T>=3, D), got {z.shape}")

    steps = np.diff(z, axis=0)  # (T-1, D)
    dists = np.linalg.norm(steps, axis=1)  # (T-1,)

    v1, v2 = steps[:-1], steps[1:]  # (T-2, D)
    n1, n2 = dists[:-1], dists[1:]
    denom = n1 * n2
    valid = denom > eps
    cos_sim = np.ones(len(v1), dtype=np.float64)
    if np.any(valid):
        dots = np.einsum("ij,ij->i", v1[valid], v2[valid])
        cos_sim[valid] = np.clip(dots / denom[valid], -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_sim))  # (T-2,) in [0, 180]

    # Exact 21-D ReStraV descriptor: 7 early distances + 6 early angles + 8 summary stats
    d_early = _pad_or_slice(dists, 7)
    a_early = _pad_or_slice(angles_deg, 6)
    summary = np.array(
        [
            np.mean(dists),
            np.std(dists),
            np.min(dists),
            np.max(dists),
            np.mean(angles_deg),
            np.std(angles_deg),
            np.min(angles_deg),
            np.max(angles_deg),
        ],
        dtype=np.float64,
    )
    features_21d = np.concatenate([d_early, a_early, summary]).astype(np.float32)

    total_path = float(np.sum(dists))
    net_disp = float(np.linalg.norm(z[-1] - z[0]))
    straightness = float(net_disp / (total_path + eps))

    return {
        "mean_curvature_deg": float(np.mean(angles_deg)),
        "std_curvature_deg": float(np.std(angles_deg)),
        "mean_step_dist": float(np.mean(dists)),
        "straightness_ratio": straightness,
        "features_21d": features_21d.tolist(),
        "step_distances": dists.astype(np.float32).tolist(),
        "turning_angles_deg": angles_deg.astype(np.float32).tolist(),
    }


class ReStraVDetector(BaseDetector):
    """NeurIPS 2025 ReStraV perceptual straightening detector over frozen DINOv2."""

    name = "ReStraV_NeurIPS25"
    family = "2025_SOTA"

    def __init__(
        self,
        backbone_id: str = "facebook/dinov2-small",
        device: Optional[str] = None,
        encoder_fn: Optional[EncoderFn] = None,
    ):
        self.backbone_id = backbone_id
        self._device = device
        self._encoder_fn = encoder_fn
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._encoder_fn is not None or self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoImageProcessor.from_pretrained(self.backbone_id)
        self._model = AutoModel.from_pretrained(self.backbone_id).to(self._device).eval()

    def _encode_frames(self, frames: np.ndarray) -> np.ndarray:
        if self._encoder_fn is not None:
            return self._encoder_fn(frames)
        self.load()
        import torch
        from PIL import Image

        pil_frames = [Image.fromarray(f) for f in frames]
        inputs = self._processor(images=pil_frames, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)
            cls_tokens = outputs.last_hidden_state[:, 0, :]
        return cls_tokens.detach().cpu().numpy()

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        t0 = time.perf_counter()
        embeddings = self._encode_frames(frames)
        feats = compute_restrav_features(embeddings)
        latency = time.perf_counter() - t0

        # Higher mean turning angle (curvature in [0, 180] deg) => less straight => more likely AI.
        mean_curv = feats["mean_curvature_deg"]
        fake_prob = float(np.clip(mean_curv / 180.0, 0.0, 1.0))
        return DetectorResult(
            model_name=self.name,
            family=self.family,
            fake_prob=fake_prob,
            raw_score=mean_curv,
            latency_s=latency,
            diagnostics=feats,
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
