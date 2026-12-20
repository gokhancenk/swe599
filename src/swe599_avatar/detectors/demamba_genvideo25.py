"""DeMamba: AI-Generated Video Detection on Million-Scale GenVideo Benchmark (2025).

Pure-PyTorch XCLIP + Detail Mamba inference wrapper (no native `mamba-ssm` build required).
Reference: Chen et al., "DeMamba", 2025 (chenhaoxing/DeMamba; HF: Ahsanz/DeMamba-GenVideo100K).
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

import numpy as np

from swe599_avatar.detectors.base import BaseDetector, DetectorResult

ClipScorerFn = Callable[[np.ndarray], np.ndarray]

DEMAMBA_HF_REPO = "Ahsanz/DeMamba-GenVideo100K"
DEMAMBA_HF_FILE = "best_acc.pth"
DEMAMBA_NUM_FRAMES = 8
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0

XCLIP_CFG: Dict[str, Any] = {
    "hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 12,
    "num_attention_heads": 12, "mit_hidden_size": 512, "mit_intermediate_size": 2048,
    "mit_num_hidden_layers": 1, "mit_num_attention_heads": 8, "image_size": 224,
    "patch_size": 16, "num_frames": 8, "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5,
    "attention_dropout": 0.0, "dropout": 0.0, "drop_path_rate": 0.0,
}


def preprocess_demamba_clips(
    frames: np.ndarray, num_frames: int = DEMAMBA_NUM_FRAMES, size: int = 224, max_windows: int = 2
) -> np.ndarray:
    """Normalize RGB frames (T, H, W, 3) and slice into (W, num_frames, 3, size, size) clips."""
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[0] < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected frames of shape (T>=1, H, W, 3), got {arr.shape}")

    if arr.shape[1] != size or arr.shape[2] != size:
        from PIL import Image

        arr = np.stack(
            [np.asarray(Image.fromarray(f.astype(np.uint8)).resize((size, size))) for f in arr], 0
        )
    x = arr.astype(np.float32)
    if x.max() <= 1.0:
        x = x * 255.0
    x = (x - IMAGENET_MEAN[None, None, None, :]) / IMAGENET_STD[None, None, None, :]
    x = np.transpose(x, (0, 3, 1, 2)).astype(np.float32)

    t = len(x)
    if t < num_frames:
        pad = np.zeros((num_frames - t, 3, size, size), dtype=np.float32)
        return np.concatenate([x, pad], axis=0)[None, ...]
    last = t - num_frames
    if max_windows <= 1 or last == 0:
        starts = [last // 2]
    else:
        starts = sorted(set(np.linspace(0, last, max_windows).round().astype(int).tolist()))
    return np.stack([x[s : s + num_frames] for s in starts], axis=0)


def remap_demamba_state_dict(
    raw_ckpt: Mapping[str, Any], target_keys: Iterable[str]
) -> Dict[str, Any]:
    """Strip DataParallel 'module.' and remap transformers 4.x/5.x encoder.vision_model keys."""
    sd = raw_ckpt.get("model_state_dict", raw_ckpt.get("state_dict", raw_ckpt))
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model_keys = set(target_keys)
    if set(sd) <= model_keys:
        return sd
    remapped: Dict[str, Any] = {}
    for k, v in sd.items():
        if k.startswith("encoder.vision_model."):
            k = "encoder." + k[len("encoder.vision_model.") :]
        elif k.startswith("encoder."):
            k = "encoder.vision_model." + k[len("encoder.") :]
        remapped[k] = v
    return remapped if set(remapped) <= model_keys else sd


def resolve_demamba_checkpoint(
    checkpoint_path: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
    hf_repo: str = DEMAMBA_HF_REPO,
    hf_file: str = DEMAMBA_HF_FILE,
) -> Path:
    """Locate local DeMamba checkpoint or download best_acc.pth from HuggingFace Hub."""
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"DeMamba checkpoint not found: {p}")
        return p

    wdir = weights_dir or os.environ.get("SWE599_WEIGHTS_DIR")
    if wdir:
        dest = Path(wdir) / "demamba_genvideo100k.pth"
        if dest.exists() and dest.stat().st_size > 1_000_000:
            return dest

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            f"Install `huggingface_hub` or supply checkpoint_path for {hf_repo}/{hf_file}"
        ) from exc

    downloaded = Path(hf_hub_download(repo_id=hf_repo, filename=hf_file))
    if wdir:
        dest = Path(wdir) / "demamba_genvideo100k.pth"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, dest)
        return dest
    return downloaded


def _build_xclip_demamba():
    """Construct pure-PyTorch XCLIP_DeMamba matching Ahsanz/DeMamba-GenVideo100K."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import XCLIPVisionConfig, XCLIPVisionModel

    def _ssm_scan(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Exact recurrence h[t] = a[t] * h[t-1] + x[t] for (B, L, D, N)
        hs = [x[:, 0]]
        for t in range(1, x.size(1)):
            hs.append(a[:, t] * hs[-1] + x[:, t])
        return torch.stack(hs, dim=1)

    @dataclass
    class MambaConfig:
        d_model: int = 768
        d_state: int = 16
        expand_factor: int = 2
        d_conv: int = 4
        bimamba: bool = True

        def __post_init__(self):
            self.d_inner = self.expand_factor * self.d_model
            self.dt_rank = math.ceil(self.d_model / 16)

    class RMSNorm(nn.Module):
        def __init__(self, d_model: int, eps: float = 1e-5):
            super().__init__()
            self.eps, self.weight = eps, nn.Parameter(torch.ones(d_model))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class MambaBlock(nn.Module):
        def __init__(self, c: MambaConfig):
            super().__init__()
            self.config = c
            self.in_proj = nn.Linear(c.d_model, 2 * c.d_inner, bias=False)
            self.conv1d = nn.Conv1d(
                c.d_inner, c.d_inner, c.d_conv, groups=c.d_inner, padding=c.d_conv - 1
            )
            self.x_proj = nn.Linear(c.d_inner, c.dt_rank + 2 * c.d_state, bias=False)
            self.dt_proj = nn.Linear(c.dt_rank, c.d_inner, bias=True)
            self.A_log = nn.Parameter(torch.zeros(c.d_inner, c.d_state))
            self.D = nn.Parameter(torch.ones(c.d_inner))
            self.out_proj = nn.Linear(c.d_inner, c.d_model, bias=False)
            if c.bimamba:
                self.A_b_log = nn.Parameter(torch.zeros(c.d_inner, c.d_state))
                self.conv1d_b = nn.Conv1d(
                    c.d_inner, c.d_inner, c.d_conv, groups=c.d_inner, padding=c.d_conv - 1
                )
                self.x_proj_b = nn.Linear(c.d_inner, c.dt_rank + 2 * c.d_state, bias=False)
                self.dt_proj_b = nn.Linear(c.dt_rank, c.d_inner, bias=True)
                self.D_b = nn.Parameter(torch.ones(c.d_inner))

        def _scan(self, x, x_proj, dt_proj, a_log, d_vec):
            c = self.config
            a = -torch.exp(a_log.float())
            delta, b_m, c_m = torch.split(x_proj(x), [c.dt_rank, c.d_state, c.d_state], dim=-1)
            delta = F.softplus(dt_proj(delta))
            hs = _ssm_scan(
                torch.exp(delta.unsqueeze(-1) * a),
                delta.unsqueeze(-1) * b_m.unsqueeze(2) * x.unsqueeze(-1),
            )
            return (hs @ c_m.unsqueeze(-1)).squeeze(3) + d_vec.float() * x

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, length, _ = x.shape
            x, z = self.in_proj(x).chunk(2, dim=-1)
            x = F.silu(self.conv1d(x.transpose(1, 2))[:, :, :length].transpose(1, 2))
            y = self._scan(x, self.x_proj, self.dt_proj, self.A_log, self.D)
            if self.config.bimamba:
                # Upstream flips channels here and leaves conv1d_b unused.
                y_b = self._scan(
                    x.flip([-1]), self.x_proj_b, self.dt_proj_b, self.A_b_log, self.D_b
                )
                y = y + y_b.flip([-1])
            return self.out_proj(y * F.silu(z))

    class ResidualBlock(nn.Module):
        def __init__(self, c: MambaConfig):
            super().__init__()
            self.mixer, self.norm = MambaBlock(c), RMSNorm(c.d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mixer(self.norm(x)) + x

    class XCLIPDeMamba(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = XCLIPVisionModel(XCLIPVisionConfig(**XCLIP_CFG))
            self.mamba = ResidualBlock(MambaConfig(d_model=768))
            self.fc1 = nn.Linear((196 + 1) * 768, 1)
            self.fc_norm, self.fc_norm2 = nn.LayerNorm(196 * 768), nn.LayerNorm(768)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, _, h, w = x.shape
            out = self.encoder(pixel_values=x.view(b * t, 3, h, w), output_hidden_states=False)
            seq, c = out.last_hidden_state[:, 1:, :], out.last_hidden_state.shape[-1]
            global_feat = self.fc_norm2(out.pooler_output.reshape(b, t, -1).mean(1))
            # Preserve exact DeMamba training token layout (fusing_ratios=1)
            x_m = seq.view(b, t, 1, 14, 1, 14, c).permute(0, 2, 4, 1, 3, 5, 6).contiguous()
            feats = self.fc_norm(self.mamba(x_m.view(b * 196, t, c)).mean(1).view(b, -1))
            return self.fc1(torch.cat((global_feat, feats), dim=1))

    return XCLIPDeMamba()


class DeMambaDetector(BaseDetector):
    """GenVideo 2025 DeMamba spatiotemporal detector (pure-PyTorch XCLIP + Detail Mamba)."""

    name = "DeMamba_GenVideo25"
    family = "2025_SOTA"
    input_stream = "16"

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        weights_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        max_windows: int = 2,
        clip_scorer: Optional[ClipScorerFn] = None,
    ):
        self.checkpoint_path, self.weights_dir = checkpoint_path, weights_dir
        self._device, self.max_windows = device, max_windows
        self._clip_scorer, self._model = clip_scorer, None

    def load(self) -> None:
        if self._clip_scorer is not None or self._model is not None:
            return
        import torch

        ckpt = resolve_demamba_checkpoint(self.checkpoint_path, self.weights_dir)
        model = _build_xclip_demamba()
        raw = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = remap_demamba_state_dict(raw, model.state_dict().keys())
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith("position_ids")]
        if missing or unexpected:
            raise RuntimeError(
                f"DeMamba checkpoint {ckpt} mismatch (missing={missing[:5]}, "
                f"unexpected={unexpected[:5]})"
            )
        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.to(self._device).eval()

    def _score_windows(self, clips: np.ndarray) -> np.ndarray:
        if self._clip_scorer is not None:
            return np.asarray(self._clip_scorer(clips), dtype=np.float64).reshape(-1)
        self.load()
        import torch

        x = torch.from_numpy(clips).to(self._device)
        with torch.inference_mode():
            logits = self._model(x).float()[:, 0].cpu().numpy()
        return logits.astype(np.float64)

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        t0 = time.perf_counter()
        clips = preprocess_demamba_clips(frames, max_windows=self.max_windows)
        logits = self._score_windows(clips)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        latency = time.perf_counter() - t0
        return DetectorResult(
            model_name=self.name, family=self.family,
            fake_prob=float(np.mean(probs)), raw_score=float(np.mean(logits)),
            latency_s=latency,
            diagnostics={
                "num_windows": int(len(logits)),
                "window_logits": np.round(logits, 4).tolist(),
                "window_probs": np.round(probs, 4).tolist(),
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
