"""Confidence-prioritized MTCNN dual-stream face preprocessing and NPZ caching."""

from __future__ import annotations

import gc
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from swe599_avatar.ingestion.pipeline import clip_is_current
from swe599_avatar.manifest import load_manifest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class PreprocessConfig:
    img_size: int = 224
    face_margin: float = 0.25
    mtcnn_max_dim: int = 960
    conf_tol: float = 0.005
    num_frames_2d: int = 8
    num_frames_16: int = 16
    num_frames_32: int = 32
    stabilize_anchors: int = 5


@dataclass
class ClipCrops:
    frames_2d: np.ndarray
    frames_16: np.ndarray
    frames_32: np.ndarray
    mtcnn_hits: int
    mtcnn_total: int
    total_video_frames: int
    hits_16: int = 0
    hits_32: int = 0
    fps: float = 0.0
    fingerprint: str = ""


def crop_fingerprint(video_path: Path, row, cfg: PreprocessConfig) -> str:
    """Bind crops to exact video bytes, trim details and extractor settings."""
    key = ("v1", row.youtube_url, row.roi_crop, float(row.start_sec), float(row.end_sec), cfg)
    digest = hashlib.sha256(repr(key).encode())
    with video_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class PreprocessReport:
    processed: int = 0
    skipped: int = 0
    mtcnn_hits: int = 0
    mtcnn_total: int = 0
    failed: List[str] = field(default_factory=list)


def select_primary_face_box(
    boxes: Optional[Sequence[Sequence[float]]],
    probs: Optional[Sequence[Optional[float]]],
    conf_tol: float = 0.005,
) -> Optional[Box]:
    """Select the largest box within conf_tol of the highest MTCNN confidence."""
    if boxes is None or probs is None or len(boxes) == 0:
        return None
    valid = [(tuple(float(v) for v in b), float(p)) for b, p in zip(boxes, probs) if p is not None]
    if not valid:
        return None
    max_p = max(p for _, p in valid)
    top = [b for b, p in valid if p >= max_p - conf_tol]
    b = max(top, key=lambda x: max(1.0, (x[2] - x[0]) * (x[3] - x[1])))
    return (b[0], b[1], b[2], b[3])


def expand_and_clip_box(
    box: Box, frame_w: int, frame_h: int, margin: float = 0.25
) -> Tuple[int, int, int, int]:
    """Expand face box to a square crop with margin and clip to image bounds."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    nx1, ny1 = max(0, int(cx - side / 2.0)), max(0, int(cy - side / 2.0))
    nx2, ny2 = min(frame_w, int(cx + side / 2.0)), min(frame_h, int(cy + side / 2.0))
    return (nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2))


def stabilize_median_box(boxes: Sequence[Optional[Box]]) -> Optional[Box]:
    """Return element-wise median face box across anchor frames."""
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    m = np.median(np.asarray(valid, dtype=np.float64), axis=0)
    return (float(m[0]), float(m[1]), float(m[2]), float(m[3]))


def sample_stream_indices(
    total_frames: int, num_2d: int = 8, num_16: int = 16, num_32: int = 32
) -> Dict[str, List[int]]:
    """Compute deterministic 2D uniform and 3D centered frame index plans."""
    if total_frames <= 0:
        raise ValueError("Video must contain at least 1 frame")
    last = total_frames - 1
    idx_2d = np.linspace(0, last, num_2d, dtype=int).tolist()
    s16 = 2 if total_frames >= num_16 * 2 else 1
    st16 = max(0, (total_frames - num_16 * s16) // 2)
    idx_16 = [min(last, st16 + k * s16) for k in range(num_16)]
    if total_frames >= num_32:
        st32 = (total_frames - num_32) // 2
        idx_32 = list(range(st32, st32 + num_32))
    else:
        idx_32 = np.linspace(0, last, num_32, dtype=int).tolist()
    return {"2d": idx_2d, "16": idx_16, "32": idx_32}


def crop_and_resize_face(
    frame_rgb: np.ndarray, box: Optional[Box], out_size: int = 224, margin: float = 0.25
) -> np.ndarray:
    """Crop face region (or centered square fallback) and bicubic-resize."""
    pil_img = Image.fromarray(frame_rgb)
    w, h = pil_img.size
    if box is None:
        side = min(w, h)
        coords = ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)
    else:
        coords = expand_and_clip_box(box, w, h, margin=margin)
    return np.asarray(pil_img.crop(coords).resize((out_size, out_size), Image.Resampling.BICUBIC))


def save_clip_cache(path: Path, crops: ClipCrops) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, hits_16=crops.hits_16, hits_32=crops.hits_32, fps=crops.fps,
        fingerprint=crops.fingerprint,
        frames_2d=crops.frames_2d.astype(np.uint8),
        frames_16=crops.frames_16.astype(np.uint8),
        frames_32=crops.frames_32.astype(np.uint8),
        mtcnn_hits=np.int32(crops.mtcnn_hits),
        mtcnn_total=np.int32(crops.mtcnn_total),
        total_video_frames=np.int32(crops.total_video_frames),
    )
    tmp.replace(path)


def load_clip_cache(path: Path) -> ClipCrops:
    with np.load(path) as d:
        return ClipCrops(
            d["frames_2d"], d["frames_16"], d["frames_32"],
            int(d["mtcnn_hits"]), int(d["mtcnn_total"]), int(d["total_video_frames"]),
            int(d.get("hits_16", 0)), int(d.get("hits_32", 0)), float(d.get("fps", 0)),
            str(d.get("fingerprint", "")),
        )


def save_verification_grid(
    entries: Sequence[Tuple[str, str, str, np.ndarray]], out_path: Path, cols: int = 5
) -> None:
    """Save contact sheet of middle 2D face crops for visual verification."""
    if not entries:
        return
    rows = math.ceil(len(entries) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows))
    flat = np.atleast_1d(axes).ravel()
    for ax, (cid, label, gen, img) in zip(flat, entries):
        ax.imshow(img)
        color = "#1b7837" if label == "real" else "#b2182b"
        ax.set_title(f"{cid} | {label.upper()}\n{gen}", fontsize=8, fontweight="bold", color=color)
        ax.axis("off")
    for ax in flat[len(entries) :]:
        ax.axis("off")
    fig.suptitle("MTCNN Face Crops (224x224)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


class MTCNNVideoExtractor:
    """Lazy-loading OpenCV + facenet-pytorch MTCNN dual-stream clip extractor."""

    def __init__(self, cfg: PreprocessConfig = PreprocessConfig(), device: Optional[str] = None):
        self.cfg, self._device, self._mtcnn = cfg, device, None

    def _detect_box(self, frame_rgb: np.ndarray) -> Optional[Box]:
        if self._mtcnn is None:
            import torch
            from facenet_pytorch import MTCNN

            dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            orig_load = torch.load
            torch.load = lambda *a, **kw: orig_load(*a, **{**kw, "weights_only": False})
            try:
                self._mtcnn = MTCNN(keep_all=True, device=dev, post_process=False)
            finally:
                torch.load = orig_load
        pil = Image.fromarray(frame_rgb)
        scale = min(1.0, self.cfg.mtcnn_max_dim / max(pil.size))
        det = pil.resize((int(pil.width * scale), int(pil.height * scale))) if scale < 1.0 else pil
        boxes, probs = self._mtcnn.detect(det)
        box = select_primary_face_box(boxes, probs, conf_tol=self.cfg.conf_tol)
        return None if box is None else tuple(v / scale for v in box)  # type: ignore[return-value]

    def __call__(self, video_path: Path) -> ClipCrops:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_total = sum(1 for _ in iter(lambda: cap.grab(), False))
        cap.release()
        plans = sample_stream_indices(
            n_total, self.cfg.num_frames_2d, self.cfg.num_frames_16, self.cfg.num_frames_32
        )
        needed = set(plans["2d"] + plans["16"] + plans["32"])
        cap, grabbed, curr = cv2.VideoCapture(str(video_path)), {}, 0
        while curr <= max(needed) and cap.grab():
            if curr in needed:
                ok, bgr = cap.retrieve()
                if ok:
                    grabbed[curr] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            curr += 1
        cap.release()
        if not grabbed:
            raise RuntimeError(f"Failed to decode frames from {video_path}")
        keys = sorted(grabbed)
        get_f = lambda i: grabbed[i if i in grabbed else min(keys, key=lambda k: abs(k - i))]  # noqa: E731

        crops_2d, hits, sz, m = [], 0, self.cfg.img_size, self.cfg.face_margin
        for idx in plans["2d"]:
            box = self._detect_box(get_f(idx))
            hits += int(box is not None)
            crops_2d.append(crop_and_resize_face(get_f(idx), box, sz, m))

        temporal_hits = []

        def stabilized(indices: List[int]) -> np.ndarray:
            anc = np.linspace(0, len(indices) - 1, self.cfg.stabilize_anchors, dtype=int)
            boxes = [self._detect_box(get_f(indices[k])) for k in anc]
            temporal_hits.append(sum(box is not None for box in boxes))
            stable = stabilize_median_box(boxes)
            return np.stack([
                crop_and_resize_face(get_f(i), stable, self.cfg.img_size, self.cfg.face_margin)
                for i in indices
            ])

        res = ClipCrops(
            np.stack(crops_2d), stabilized(plans["16"]), stabilized(plans["32"]),
            hits, len(plans["2d"]), n_total, *temporal_hits, fps,
        )
        gc.collect()
        return res


def preprocess_manifest(
    manifest_path: str | Path,
    data_dir: str | Path,
    clip_ids: Optional[Iterable[str]] = None,
    overwrite: bool = False,
    cfg: PreprocessConfig = PreprocessConfig(),
    extractor: Optional[Callable[[Path], ClipCrops]] = None,
) -> PreprocessReport:
    """Run MTCNN dual-stream extraction for manifest clips and cache NPZ outputs."""
    df = load_manifest(manifest_path)
    if clip_ids is not None:
        df = df[df["clip_id"].isin({c.strip() for c in clip_ids if c.strip()})].copy()

    root, crops_dir = Path(data_dir), Path(data_dir) / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    run_extract = extractor or MTCNNVideoExtractor(cfg=cfg)
    report, grid_entries, rows_meta = PreprocessReport(), [], []

    temporal_grid = []
    for index, row in enumerate(df.itertuples(index=False), 1):
        cid = str(row.clip_id)
        if index == 1 or index % 5 == 0 or index == len(df):
            print(f"  MTCNN {index}/{len(df)} · {cid}", flush=True)
        cache_path = crops_dir / f"{cid}.npz"
        video_path = root / "clips" / str(row.label) / f"{cid}.mp4"
        try:
            if not clip_is_current(video_path, row):
                raise ValueError(f"Missing or stale clip {cid}. Restore bundle or run ingest.")
            fingerprint = crop_fingerprint(video_path, row, cfg)
            crops = load_clip_cache(cache_path) if cache_path.exists() and not overwrite else None
            if crops is not None and crops.fingerprint == fingerprint:
                report.skipped += 1
            else:
                crops = run_extract(video_path)
                crops.fingerprint = fingerprint
                save_clip_cache(cache_path, crops)
                report.processed += 1
            report.mtcnn_hits += crops.mtcnn_hits
            report.mtcnn_total += crops.mtcnn_total
            mid = crops.frames_2d[len(crops.frames_2d) // 2]
            grid_entries.append((cid, str(row.label), str(row.generator), mid))
            temporal_grid.append((cid, str(row.label), str(row.generator),
                                  crops.frames_32[len(crops.frames_32) // 2]))
            rows_meta.append({
                "fps": crops.fps, "anchors_per_stream": cfg.stabilize_anchors,
                "hits_16": crops.hits_16, "hits_32": crops.hits_32,
                "fingerprint": fingerprint,
                "clip_id": cid, "label": row.label, "generator": row.generator,
                "total_frames": crops.total_video_frames, "mtcnn_hits": crops.mtcnn_hits,
                "mtcnn_total": crops.mtcnn_total,
                "capture_rate": round(crops.mtcnn_hits / max(1, crops.mtcnn_total), 4),
            })
        except Exception as exc:
            report.failed.append(f"{cid}:{exc}")

    if rows_meta:
        pd.DataFrame(rows_meta).to_csv(crops_dir / "preprocessing_report.csv", index=False)
    if grid_entries:
        save_verification_grid(grid_entries, crops_dir / "mtcnn_verification_grid.png")
        save_verification_grid(temporal_grid, crops_dir / "temporal_32_grid.png")
    return report
