"""Social-media compression (H.264 CRF) and resolution robustness evaluation (FR-5)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from swe599_avatar.detectors.base import BaseDetector
from swe599_avatar.evaluation.benchmark import (
    _select_stream,
    compute_binary_metrics,
    create_detector,
    expand_model_keys,
)
from swe599_avatar.manifest import load_manifest
from swe599_avatar.preprocessing.face_crop import ClipCrops, load_clip_cache

DEFAULT_PERTURBATIONS = ("clean", "crf23", "crf32", "crf40", "downscale_2x", "downscale_3x")
PerturbFn = Callable[[np.ndarray, str], np.ndarray]


def _ffmpeg_h264_roundtrip(frames: np.ndarray, crf: int) -> np.ndarray:
    """Re-encode an RGB frame stack (T, H, W, 3) with real libx264 CRF and decode back."""
    arr = np.ascontiguousarray(frames, dtype=np.uint8)
    t, h, w, _ = arr.shape
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "clip.mp4"
        enc = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "8", "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
            str(mp4),
        ]
        subprocess.run(enc, input=arr.tobytes(), check=True)
        dec = [
            "ffmpeg", "-loglevel", "error", "-i", str(mp4),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        out = subprocess.run(dec, capture_output=True, check=True).stdout
    frame_bytes = h * w * 3
    n_dec = len(out) // frame_bytes
    if n_dec == 0:
        return arr.copy()
    decoded = np.frombuffer(out[: n_dec * frame_bytes], dtype=np.uint8).reshape(n_dec, h, w, 3)
    if n_dec >= t:
        return decoded[:t].copy()
    pad = np.repeat(decoded[-1:], t - n_dec, axis=0)
    return np.concatenate([decoded, pad], axis=0)


def _downscale_roundtrip(frames: np.ndarray, factor: int) -> np.ndarray:
    """Downscale RGB frames by integer factor then resize back to original HxW."""
    arr = np.asarray(frames, dtype=np.uint8)
    _, h, w, _ = arr.shape
    small_h, small_w = max(8, h // factor), max(8, w // factor)
    try:
        from PIL import Image

        out = []
        for fr in arr:
            img = Image.fromarray(fr)
            small = img.resize((small_w, small_h), Image.Resampling.BILINEAR)
            out.append(np.asarray(small.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8))
        return np.stack(out, axis=0)
    except ImportError:
        # Pure-NumPy fallback (block subsampling + nearest repeat)
        y_idx = np.linspace(0, h - 1, small_h).astype(int)
        x_idx = np.linspace(0, w - 1, small_w).astype(int)
        small = arr[:, y_idx][:, :, x_idx]
        ry = np.linspace(0, small_h - 1, h).astype(int)
        rx = np.linspace(0, small_w - 1, w).astype(int)
        return small[:, ry][:, :, rx].copy()


def perturb_frames(frames: np.ndarray, perturbation: str) -> np.ndarray:
    """Apply a named compression or resolution degradation to RGB frames (T, H, W, 3)."""
    key = perturbation.strip().lower()
    if key == "clean":
        return np.asarray(frames, dtype=np.uint8)
    if key.startswith("crf") and key[3:].isdigit():
        return _ffmpeg_h264_roundtrip(frames, crf=int(key[3:]))
    if key == "downscale_2x":
        return _downscale_roundtrip(frames, factor=2)
    if key == "downscale_3x":
        return _downscale_roundtrip(frames, factor=3)
    raise ValueError(f"Unsupported perturbation preset: {perturbation}")


def evaluate_robustness(
    manifest_path: str | Path,
    data_dir: str | Path,
    model_keys: Sequence[str] = ("d3_avatar", "restrav", "effort"),
    perturbations: Sequence[str] = DEFAULT_PERTURBATIONS,
    output_dir: Optional[str | Path] = None,
    clip_ids: Optional[Iterable[str]] = None,
    detectors: Optional[Sequence[BaseDetector]] = None,
    perturb_fn: Optional[PerturbFn] = None,
) -> pd.DataFrame:
    """Benchmark detector degradation across H.264 CRF and resolution perturbations."""
    df = load_manifest(manifest_path)
    if clip_ids is not None:
        wanted = {c.strip() for c in clip_ids if c.strip()}
        df = df[df["clip_id"].isin(wanted)].copy()

    root = Path(data_dir)
    crops_dir = root / "crops"
    out_dir = Path(output_dir) if output_dir else root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    available, crop_bank = [], {}
    for row in df.itertuples(index=False):
        cid = str(row.clip_id)
        npz = crops_dir / f"{cid}.npz"
        if npz.exists():
            crop_bank[cid] = load_clip_cache(npz)
            available.append(cid)
    eval_df = df[df["clip_id"].isin(available)].reset_index(drop=True)
    if eval_df.empty:
        raise FileNotFoundError(f"No cached NPZ crops found in {crops_dir}")

    active_dets = (
        list(detectors)
        if detectors is not None
        else [create_detector(k) for k in expand_model_keys(model_keys)]
    )
    apply_perturb = perturb_fn or perturb_frames
    y_true = (eval_df["label"] == "fake").astype(int).to_numpy()

    # Pre-perturb once per perturbation across streams needed by active detectors
    streams = {getattr(d, "input_stream", "32") for d in active_dets}
    perturbed_bank: Dict[str, Dict[str, ClipCrops]] = {}
    for pert in perturbations:
        p_map: Dict[str, ClipCrops] = {}
        for cid, crops in crop_bank.items():
            f2d = apply_perturb(crops.frames_2d, pert) if "2d" in streams else crops.frames_2d
            f16 = apply_perturb(crops.frames_16, pert) if "16" in streams else crops.frames_16
            f32 = apply_perturb(crops.frames_32, pert) if "32" in streams else crops.frames_32
            p_map[cid] = ClipCrops(
                frames_2d=f2d, frames_16=f16, frames_32=f32,
                mtcnn_hits=crops.mtcnn_hits, mtcnn_total=crops.mtcnn_total,
                total_video_frames=crops.total_video_frames,
            )
        perturbed_bank[pert] = p_map

    rows: List[Dict[str, object]] = []
    for det in active_dets:
        det.load()
        for pert in perturbations:
            probs, raws = [], []
            for row in eval_df.itertuples(index=False):
                cid = str(row.clip_id)
                res = det.predict_clip(_select_stream(perturbed_bank[pert][cid], det))
                probs.append(res.fake_prob)
                raws.append(res.raw_score)
            metrics = compute_binary_metrics(y_true, np.array(probs), np.array(raws))
            rows.append({
                "Perturbation": pert,
                "Model": det.name,
                "Family": det.family,
                "Clips": len(eval_df),
                **metrics,
            })
        det.unload()

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "robustness_summary.csv", index=False)
    return summary
