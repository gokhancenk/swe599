"""D3: Training-Free AI-Generated Video Detection Using Second-Order Features (ICCV 2025).

Reference:
    Zheng et al., "D3: Training-Free AI-Generated Video Detection Using Second-Order Features",
    ICCV 2025 (GitHub: Zig-HS/D3).
"""

from __future__ import annotations

import gc
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from swe599_avatar.detectors.base import BaseDetector, DetectorResult

EncoderFn = Callable[[np.ndarray], np.ndarray]


def compute_d3_features(embeddings: np.ndarray) -> Dict[str, Any]:
    """Compute D3 first-order L2 speeds, second-order differences, and volatility score.

    Args:
        embeddings: Frame feature trajectory of shape (T, D) with T >= 3.

    Returns:
        Dictionary containing scalar volatility (std of second-order L2 differences),
        vector acceleration volatility, and temporal diagnostic series.
    """
    z = np.asarray(embeddings, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 3:
        raise ValueError(f"D3 requires embeddings of shape (T>=3, D), got {z.shape}")

    # First-order inter-frame L2 displacement (velocity magnitude)
    delta1 = np.diff(z, axis=0)  # (T-1, D)
    first_order_l2 = np.linalg.norm(delta1, axis=1)  # (T-1,)

    # Differences between consecutive L2 distances.
    second_order_scalar = np.diff(first_order_l2)  # (T-2,)
    # Population std (divisor T-2). Zig-HS/D3 uses torch.std (divisor T-3).
    volatility = float(np.std(second_order_scalar))

    # Vector second-order difference ||z_{t+2} - 2 z_{t+1} + z_t||_2
    delta2_vec = np.diff(z, n=2, axis=0)  # (T-2, D)
    second_order_vec = np.linalg.norm(delta2_vec, axis=1)
    vec_volatility = float(np.std(second_order_vec))

    # Normalized volatility (scale-invariant companion feature for fusion)
    mean_speed = float(np.mean(first_order_l2))
    rel_volatility = float(volatility / (mean_speed + 1e-8))

    return {
        "volatility": volatility,
        "vec_volatility": vec_volatility,
        "rel_volatility": rel_volatility,
        "mean_first_order": mean_speed,
        "std_first_order": float(np.std(first_order_l2)),
        "mean_second_order_abs": float(np.mean(np.abs(second_order_scalar))),
        "first_order_series": first_order_l2.astype(np.float32).tolist(),
        "second_order_series": second_order_scalar.astype(np.float32).tolist(),
    }


class D3Detector(BaseDetector):
    """D3 adaptation using projected CLIP image features and two score directions."""

    name = "D3_ICCV25"
    family = "2025_SOTA"

    def __init__(
        self,
        backbone_id: str = "openai/clip-vit-base-patch16",
        device: Optional[str] = None,
        encoder_fn: Optional[EncoderFn] = None,
        polarity: str = "t2v",
    ):
        if polarity not in {"t2v", "avatar"}:
            raise ValueError(f"Unsupported D3 polarity '{polarity}'; expected 't2v' or 'avatar'")
        self.backbone_id = backbone_id
        self.polarity = polarity
        self.name = "D3_ICCV25" if polarity == "t2v" else "D3_Avatar_ICCV25"
        self._device = device
        self._encoder_fn = encoder_fn
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._encoder_fn is not None or self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = CLIPProcessor.from_pretrained(self.backbone_id)
        self._model = CLIPModel.from_pretrained(self.backbone_id).to(self._device).eval()

    def _encode_frames(self, frames: np.ndarray) -> np.ndarray:
        if self._encoder_fn is not None:
            return self._encoder_fn(frames)
        self.load()
        import torch
        from PIL import Image

        pil_frames = [Image.fromarray(f) for f in frames]
        inputs = self._processor(images=pil_frames, return_tensors="pt").to(self._device)
        with torch.no_grad():
            # Zig-HS/D3 takes the pooled vision output before this projection.
            feats = self._model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
        return feats.detach().cpu().numpy()

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        t0 = time.perf_counter()
        embeddings = self._encode_frames(frames)
        feats = compute_d3_features(embeddings)
        latency = time.perf_counter() - t0

        volatility = feats["volatility"]
        if self.polarity == "avatar":
            # The pilot avatars had higher mean volatility than the real clips.
            raw_score = volatility
            fake_prob = float(volatility / (1.0 + volatility))
        else:
            # The original D3 direction ranks lower volatility as more likely fake.
            raw_score = -volatility
            fake_prob = float(1.0 / (1.0 + volatility))
        return DetectorResult(
            model_name=self.name,
            family=self.family,
            fake_prob=fake_prob,
            raw_score=raw_score,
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
