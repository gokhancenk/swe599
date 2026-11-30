"""Effort: Orthogonal Subspace Decomposition for Generalizable AIGI Detection (ICML 2025 Oral).

Reference:
    Yan et al., "Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection",
    ICML 2025 Oral (GitHub: YZY-stack/Effort-AIGI-Detection).
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from swe599_avatar.detectors.base import BaseDetector, DetectorResult

FrameScorerFn = Callable[[np.ndarray], np.ndarray]

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# Official pretrained CLIP-ViT-L/14 + Effort checkpoints from YZY-stack/Effort-AIGI-Detection README
EFFORT_CHECKPOINTS: Dict[str, Tuple[str, str]] = {
    "ffpp": ("Effort_FFPP_ICML25", "1m4fyJecABU-Yk3bJ4b1WhUwQa0xCkMLI"),
    "genimage": ("Effort_GenImage_ICML25", "1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d"),
    "chameleon": ("Effort_Chameleon_ICML25", "1GlJ1y4xmTdqV0FfIcyBwNNU6cQird9DR"),
}


def decompose_weight_svd(weight: np.ndarray, rank: int) -> Dict[str, np.ndarray]:
    """Decompose a 2D weight matrix into fixed principal (top-r) and orthogonal residual parts."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    max_r = min(w.shape)
    if rank < 1 or rank >= max_r:
        raise ValueError(f"SVD rank must satisfy 1 <= rank < {max_r}, got {rank}")

    u, s, vh = np.linalg.svd(w, full_matrices=False)
    u_r, s_r, vh_r = u[:, :rank], s[:rank], vh[:rank, :]
    u_res, s_res, vh_res = u[:, rank:], s[rank:], vh[rank:, :]
    weight_main = (u_r * s_r) @ vh_r
    return {
        "weight_main": weight_main,
        "U_r": u_r, "S_r": s_r, "Vh_r": vh_r,
        "U_residual": u_res, "S_residual": s_res, "Vh_residual": vh_res,
    }


def preprocess_effort_frames(frames: np.ndarray, size: int = 224) -> np.ndarray:
    """Normalize RGB face frames (T, H, W, 3) into CLIP float32 tensors (T, 3, size, size)."""
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[0] < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected frames of shape (T>=1, H, W, 3), got {arr.shape}")

    if arr.shape[1] != size or arr.shape[2] != size:
        from PIL import Image

        arr = np.stack(
            [np.asarray(Image.fromarray(f.astype(np.uint8)).resize((size, size))) for f in arr],
            axis=0,
        )
    x = arr.astype(np.float32)
    if x.max() > 1.0:
        x = x / 255.0
    x = (x - CLIP_MEAN[None, None, None, :]) / CLIP_STD[None, None, None, :]
    return np.transpose(x, (0, 3, 1, 2)).astype(np.float32)


def normalize_effort_state_dict(raw_ckpt: Mapping[str, Any]) -> Dict[str, Any]:
    """Unwrap nested state_dict and strip DataParallel 'module.' prefixes."""
    state = raw_ckpt.get("state_dict", raw_ckpt.get("model_state_dict", raw_ckpt))
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}


def infer_svd_rank_from_state(state: Mapping[str, Any], default_rank: int = 1023) -> int:
    """Infer principal SVD rank r = dim - len(S_residual) directly from a checkpoint."""
    for k, v in state.items():
        if k.endswith(".S_residual") and hasattr(v, "shape"):
            wm = state.get(k[: -len("S_residual")] + "weight_main")
            if wm is not None and hasattr(wm, "shape"):
                return int(min(wm.shape) - int(v.shape[0]))
    return default_rank


def resolve_effort_checkpoint(
    variant: str,
    checkpoint_path: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
) -> Path:
    """Locate or download the official ICML'25 Effort checkpoint via gdown."""
    if variant not in EFFORT_CHECKPOINTS:
        raise ValueError(f"Unknown Effort variant '{variant}'; expected {list(EFFORT_CHECKPOINTS)}")
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Effort checkpoint not found: {p}")
        return p

    default_dir = Path.home() / ".cache/swe599"
    base = Path(weights_dir or os.environ.get("SWE599_WEIGHTS_DIR") or default_dir)
    base.mkdir(parents=True, exist_ok=True)
    dest = base / f"effort_{variant}.pth"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest

    _, gdrive_id = EFFORT_CHECKPOINTS[variant]
    url = f"https://drive.google.com/file/d/{gdrive_id}/view?usp=sharing"
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            f"Effort checkpoint missing at {dest}. Install `gdown` or download manually from {url}"
        ) from exc

    out = gdown.download(id=gdrive_id, output=str(dest), quiet=False)
    if not out or not dest.exists() or dest.stat().st_size < 1_000_000:
        raise RuntimeError(f"Failed to download Effort ({variant}) checkpoint from {url}")
    return dest


def _build_effort_net(backbone_id: str, svd_rank: int):
    """Build CLIP-ViT-L/14 with SVDResidualLinear self-attention layers matching YZY-stack."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import CLIPVisionModel

    class SVDResidualLinear(nn.Module):
        def __init__(self, linear: nn.Linear, r: int):
            super().__init__()
            out_f, in_f = linear.weight.shape
            self.weight_main = nn.Parameter(torch.empty(out_f, in_f), requires_grad=False)
            self.bias = nn.Parameter(linear.bias.data.clone()) if linear.bias is not None else None
            u, s, vh = torch.linalg.svd(linear.weight.data.float(), full_matrices=False)
            r_eff = min(r, len(s) - 1)
            self.weight_main.data.copy_((u[:, :r_eff] * s[:r_eff]) @ vh[:r_eff, :])
            self.U_r = nn.Parameter(u[:, :r_eff].clone(), requires_grad=False)
            self.S_r = nn.Parameter(s[:r_eff].clone(), requires_grad=False)
            self.V_r = nn.Parameter(vh[:r_eff, :].clone(), requires_grad=False)
            self.U_residual = nn.Parameter(u[:, r_eff:].clone())
            self.S_residual = nn.Parameter(s[r_eff:].clone())
            self.V_residual = nn.Parameter(vh[r_eff:, :].clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.weight_main + (self.U_residual * self.S_residual) @ self.V_residual
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w.to(x.dtype), b)

    def _patch_self_attn(module: nn.Module, r: int) -> None:
        for name, child in module.named_children():
            if "self_attn" in name:
                for sub_name, sub_mod in list(child.named_modules()):
                    if isinstance(sub_mod, nn.Linear):
                        parts = sub_name.split(".")
                        parent = child
                        for p in parts[:-1]:
                            parent = getattr(parent, p)
                        setattr(parent, parts[-1], SVDResidualLinear(sub_mod, r))
            else:
                _patch_self_attn(child, r)

    class EffortNet(nn.Module):
        def __init__(self):
            super().__init__()
            loaded = CLIPVisionModel.from_pretrained(backbone_id)
            clip_vision = getattr(loaded, "vision_model", loaded)
            _patch_self_attn(clip_vision, svd_rank)
            self.backbone = clip_vision
            self.head = nn.Linear(clip_vision.config.hidden_size, 2)

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            feats = self.backbone(pixel_values=pixel_values).pooler_output
            return self.head(feats)

    return EffortNet()


class EffortDetector(BaseDetector):
    """ICML 2025 Oral Effort detector (CLIP-ViT-L/14 SVD orthogonal subspace)."""

    family = "2025_SOTA"
    input_stream = "2d"

    def __init__(
        self,
        variant: str = "ffpp",
        backbone_id: str = "openai/clip-vit-large-patch14",
        checkpoint_path: Optional[str | Path] = None,
        weights_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        frame_scorer: Optional[FrameScorerFn] = None,
    ):
        if variant not in EFFORT_CHECKPOINTS:
            valid = list(EFFORT_CHECKPOINTS)
            raise ValueError(f"Unknown Effort variant '{variant}'; expected {valid}")
        self.variant = variant
        self.name = EFFORT_CHECKPOINTS[variant][0]
        self.backbone_id = backbone_id
        self.checkpoint_path = checkpoint_path
        self.weights_dir = weights_dir
        self._device = device
        self._frame_scorer = frame_scorer
        self._model = None

    def load(self) -> None:
        if self._frame_scorer is not None or self._model is not None:
            return
        import torch

        ckpt_file = resolve_effort_checkpoint(self.variant, self.checkpoint_path, self.weights_dir)
        raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        state = normalize_effort_state_dict(raw)
        svd_rank = infer_svd_rank_from_state(state)

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = _build_effort_net(self.backbone_id, svd_rank)
        missing, unexpected = model.load_state_dict(state, strict=False)
        loaded_u_res = [k for k in state if k.endswith(".U_residual") and k not in unexpected]
        if "head.weight" in missing or not loaded_u_res:
            raise RuntimeError(
                f"Effort checkpoint {ckpt_file} incompatible (missing={missing[:5]}, "
                f"unexpected={unexpected[:5]})"
            )
        self._model = model.to(self._device).eval()

    def _score_frames(self, tensor_nchw: np.ndarray) -> np.ndarray:
        if self._frame_scorer is not None:
            return np.asarray(self._frame_scorer(tensor_nchw), dtype=np.float64)
        self.load()
        import torch

        x = torch.from_numpy(tensor_nchw).to(self._device)
        with torch.inference_mode():
            logits = self._model(x).float()
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return probs.astype(np.float64)

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        t0 = time.perf_counter()
        tensor = preprocess_effort_frames(frames)
        probs = np.clip(self._score_frames(tensor), 0.0, 1.0)
        latency = time.perf_counter() - t0
        mean_p = float(np.mean(probs))
        return DetectorResult(
            model_name=self.name,
            family=self.family,
            fake_prob=mean_p,
            raw_score=mean_p,
            latency_s=latency,
            diagnostics={
                "variant": self.variant,
                "max_frame_prob": float(np.max(probs)),
                "std_frame_prob": float(np.std(probs)),
                "per_frame_probs": np.round(probs, 4).tolist(),
            },
        )

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
