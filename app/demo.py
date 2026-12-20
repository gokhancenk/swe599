"""SWE 599 Interactive 2-Tab Gradio Demo (FR-7).

Tab 1 — Can YOU Beat the Detector?: Clean 1:1 Real vs. AI Twin challenge + Paired Twin Reveal.
Tab 2 — Live Forensic Pipeline: Labeled MP4 presets + optional upload -> MTCNN + 2025 SOTA.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIRS_JSON = REPO_ROOT / "app" / "demo_pairs.json"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "v4_roi_results"
PREVIEW_DIR = REPO_ROOT / "results" / "v3_final_results"
RF_KEY = "Fusion_SpatioTemporal_7D_CV_rf_Prob"
RF2_KEY = "Fusion_SpatioTemporal_2D_CV_rf_Prob"
LR2_KEY = "Fusion_SpatioTemporal_2D_CV_logreg_Prob"
DEFAULT_DATA_DIR = Path.home() / "Documents" / "swe599_data"

DISPLAY_MODELS: List[Tuple[str, str, str]] = [
    ("Fusion_SpatioTemporal_2D_CV_rf_Prob", "Fusion · 2D RF", "2025 Fusion"),
    ("Fusion_SpatioTemporal_7D_CV_rf_Prob", "Fusion · 7D RF", "2025 Fusion"),
    ("Fusion_SpatioTemporal_2D_CV_logreg_Prob", "Fusion · 2D LR", "2025 Fusion"),
    ("D3_Avatar_ICCV25_Prob", "D3 Avatar Polarity (ICCV'25)", "2025 Temporal"),
    ("Effort_FFPP_ICML25_Prob", "Effort FF++ SVD (ICML'25)", "2025 Spatial"),
    ("ReStraV_NeurIPS25_Prob", "ReStraV Curvature (NeurIPS'25)", "2025 Temporal"),
    ("VideoMAE_B_Prob", "VideoMAE-Base (Legacy 2024)", "Legacy 2024"),
    ("SigLIP2_2D_Prob", "SigLIP2 2D (Legacy 2024)", "Legacy 2024"),
]

_WARM_DETECTORS: Dict[str, Any] = {}


@dataclass(frozen=True)
class DemoClip:
    clip_id: str
    speaker_id: str
    speaker_name: str
    label: str
    generator: str
    twin_clip_id: str
    video_path: Optional[Path]
    scores: Dict[str, float]
    d3_diag: Dict[str, Any]
    rs_diag: Dict[str, Any]


def load_demo_bank(
    pairs_json: Path = DEFAULT_PAIRS_JSON,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, DemoClip]:
    """Load clean 1:1 twin pairs merged with precomputed benchmark & temporal diagnostics."""
    pairs = json.loads(Path(pairs_json).read_text(encoding="utf-8"))
    clip_csv = Path(results_dir) / "clip_level_results.csv"
    if not clip_csv.is_file():
        raise FileNotFoundError(f"Missing {clip_csv}. Pass --results-dir with benchmark results.")
    clip_df = pd.read_csv(clip_csv)
    oof_path = Path(results_dir) / "fusion_oof_predictions.csv"
    if oof_path.exists():
        oof_df = pd.read_csv(oof_path)
        extra = [c for c in oof_df.columns if c.endswith("_Prob") and c not in clip_df.columns]
        if extra:
            clip_df = clip_df.merge(
                oof_df[["clip_id", *extra]], on="clip_id", how="left", validate="1:1"
            )

    feat_path = Path(results_dir) / "temporal_features.json"
    diag = json.loads(feat_path.read_text(encoding="utf-8")) if feat_path.exists() else {}
    d3_map = diag.get("D3_Avatar_ICCV25") or diag.get("D3_ICCV25") or {}
    rs_map = diag.get("ReStraV_NeurIPS25") or {}

    by_id = {str(r["clip_id"]): r for r in clip_df.to_dict(orient="records")}
    bank: Dict[str, DemoClip] = {}
    for pair in pairs:
        rcid, fcid = str(pair["real_clip"]), str(pair["fake_clip"])
        if rcid not in by_id or fcid not in by_id:
            continue
        for cid, twin_id in ((rcid, fcid), (fcid, rcid)):
            row, lbl = by_id[cid], str(by_id[cid]["label"]).lower()
            face_vp = Path(data_dir) / "demo_faces" / f"{cid}.mp4"
            raw_vp = Path(data_dir) / "clips" / lbl / f"{cid}.mp4"
            vp = face_vp if face_vp.exists() else raw_vp
            sc = {
                k: float(v) for k, v in row.items() if k.endswith(("_Prob", "_Raw")) and pd.notna(v)
            }
            bank[cid] = DemoClip(
                cid,
                str(pair["speaker_id"]),
                str(pair["speaker_name"]),
                lbl,
                str(row["generator"]),
                twin_id,
                vp if vp.exists() else None,
                sc,
                d3_map.get(cid, {}),
                rs_map.get(cid, {}),
            )
    return bank


def build_detector_table(scores: Dict[str, float]) -> pd.DataFrame:
    """Format model scores into a clean comparison table for the Gradio UI."""
    rows = []
    for col, label, _ in DISPLAY_MODELS:
        if not np.isfinite(scores.get(col, np.nan)):
            continue
        if col in scores:
            p = float(scores[col])
            call = "AI Avatar" if p >= 0.50 else "Real Human"
            rows.append(
                {
                    "Detector": label,
                    "Score": round(p, 4),
                    "Threshold": 0.50,
                    "Call": call,
                }
            )
    return pd.DataFrame(rows)


def render_temporal_plot(
    d3_diag: Dict[str, Any], rs_diag: Dict[str, Any], title: str = "Temporal Trajectory"
):
    """Render a 2-panel D3 2nd-order acceleration & ReStraV turning-angle figure."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), dpi=130)
    d3_s = d3_diag.get("second_order_series") or []
    rs_s = rs_diag.get("turning_angles_deg") or []
    vol, curv = float(d3_diag.get("volatility") or 0), float(rs_diag.get("mean_curvature_deg") or 0)
    for ax, ser, col, tit in (
        (axes[0], d3_s, "#dc2626", f"D3 2nd-Order Accel (vol={vol:.3f})"),
        (axes[1], rs_s, "#2563eb", f"ReStraV Turning Angles (mean={curv:.1f}°)"),
    ):
        ax.plot(ser, color=col, lw=1.8, marker="o", ms=3)
        ax.set(title=tit, xlabel="Frame Step")
        ax.grid(alpha=0.25)
    axes[0].axhline(0.0, color="#64748b", ls="--", lw=0.8)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig


def evaluate_challenge_guess(
    clip_id: Optional[str], guess: str, bank: Dict[str, DemoClip]
) -> Tuple[str, pd.DataFrame, Any, Optional[str], str]:
    """Reveal ground truth, detector comparison, temporal plot, and paired twin clip."""
    if not clip_id or clip_id not in bank:
        return "Load a clip first using **Next Clip**.", pd.DataFrame(), None, None, ""
    clip = bank[clip_id]
    truth = "Real Human (Authentic)" if clip.label == "real" else f"AI Avatar ({clip.generator})"
    banner = "✅ **You got it right!**" if guess == clip.label else f"❌ **It was {truth}.**"
    vol = clip.d3_diag.get("volatility")
    md = (
        f"### {banner}\n"
        f"- **Ground Truth:** {truth} · Speaker: **{clip.speaker_name}** (`{clip.clip_id}`)"
    )
    if vol is not None:
        md += f"\n- **D3 Volatility:** `{vol:.3f}`"
    twin = bank.get(clip.twin_clip_id)
    twin_video = str(twin.video_path) if (twin and twin.video_path) else None
    twin_lbl = ""
    if twin:
        t_kind = "Real Human" if twin.label == "real" else f"AI ({twin.generator})"
        twin_lbl = f"👯 **Paired Twin ({twin.speaker_name}):** {t_kind} (`{twin.clip_id}`)"
    fig = render_temporal_plot(clip.d3_diag, clip.rs_diag, f"{clip.speaker_name} — {truth}")
    return md, build_detector_table(clip.scores), fig, twin_video, twin_lbl


def _extract_face_strip(video_path: Path) -> Tuple[Optional[np.ndarray], str]:
    """Build a 4-frame 224x224 preview strip via MTCNN, falling back to FFmpeg frames."""
    try:
        from swe599_avatar.preprocessing.face_crop import MTCNNVideoExtractor

        crops = MTCNNVideoExtractor()(video_path)
        idx = np.linspace(0, len(crops.frames_32) - 1, 4, dtype=int)
        strip = np.concatenate([crops.frames_32[i] for i in idx], axis=1)
        return strip, f"MTCNN Face Capture: {crops.mtcnn_hits}/{crops.mtcnn_total} 2D anchors"
    except Exception:
        try:
            cmd = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                "fps=1,scale=224:224:force_original_aspect_ratio=increase,crop=224:224",
                "-vframes",
                "4",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
            raw = subprocess.run(cmd, capture_output=True, check=True).stdout
            fbytes = 224 * 224 * 3
            n = len(raw) // fbytes
            if n > 0:
                arr = np.frombuffer(raw[: n * fbytes], dtype=np.uint8).reshape(n, 224, 224, 3)
                return np.concatenate(list(arr), axis=1), "Preview strip (FFmpeg CPU fallback)"
        except Exception:
            pass
        return None, "Cached T4 GPU diagnostics mode"


def fusion_verdict(scores):
    score = scores.get(RF_KEY)
    if score is None or not np.isfinite(score):
        return "Unavailable (missing fusion score)"
    call = "AI Avatar" if score >= 0.5 else "Real Human"
    return f"**{call}** (score {score:.3f})"


def predict_fusion_bundle(results_dir, diagnostics, effort, preset_id=None) -> Dict[str, float]:
    """Fit 2D RF, 7D RF, and 2D LR on full benchmark (or excluding preset's speaker fold)."""
    from swe599_avatar.fusion.pipeline import D3_SCALAR_KEYS, make_classifier

    df = pd.read_csv(results_dir / "clip_level_results.csv").set_index("clip_id")
    seed = 42
    if preset_id:
        folds = pd.read_csv(results_dir / "fusion_oof_predictions.csv").set_index("clip_id")
        fold = int(folds.at[preset_id, "fold"])
        df = df.loc[folds.loc[df.index, "fold"] != fold]
        if folds.at[preset_id, "speaker_id"] in set(df.speaker_id):
            raise ValueError("Speaker leakage in preset folds")
        seed += fold
    diag = json.loads((results_dir / "temporal_features.json").read_text())
    features = diag.get("D3_ICCV25") or diag["D3_Avatar_ICCV25"]
    y = df.label.eq("fake").astype(int).to_numpy()

    def vec7(d, e):
        return [float(d[key]) for key in D3_SCALAR_KEYS] + [float(e)]

    def vec2(d, e):
        return [float(d["volatility"]), float(e)]

    x7 = [vec7(features[c], e) for c, e in df.Effort_FFPP_ICML25_Raw.items()]
    x2 = [vec2(features[c], e) for c, e in df.Effort_FFPP_ICML25_Raw.items()]
    rf7 = make_classifier("rf", seed).fit(x7, y)
    rf2 = make_classifier("rf", seed).fit(x2, y)
    lr2 = make_classifier("logreg", seed).fit(x2, y)
    return {
        RF2_KEY: float(rf2.predict_proba([vec2(diagnostics, effort)])[0, 1]),
        RF_KEY: float(rf7.predict_proba([vec7(diagnostics, effort)])[0, 1]),
        LR2_KEY: float(lr2.predict_proba([vec2(diagnostics, effort)])[0, 1]),
    }


def predict_fusion(results_dir, diagnostics, effort, preset_id=None):
    """Fit 7D RF on all training clips for uploads, excluding the held-out fold for presets."""
    return predict_fusion_bundle(results_dir, diagnostics, effort, preset_id)[RF_KEY]


def _crop_video_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "swe599_demo_crops"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_crop_video(frames_rgb: np.ndarray, stem: str, fps: float = 15.0) -> Optional[str]:
    """Encode a (T, H, W, 3) RGB face crop sequence into a browser-playable H.264 MP4."""
    if frames_rgb is None or len(frames_rgb) == 0:
        return None
    h, w = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])
    out_path = _crop_video_dir() / f"{stem}_{int(time.time() * 1000)}.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, input=np.ascontiguousarray(frames_rgb, dtype=np.uint8).tobytes(),
                         capture_output=True)
    return str(out_path) if res.returncode == 0 and out_path.exists() else None


def _get_live_detector(key: str, factory, keep_warm: bool):
    """Reuse loaded detectors on CPU for responsive interactive demos."""
    if keep_warm and key in _WARM_DETECTORS:
        return _WARM_DETECTORS[key]
    det = factory()
    det.load()
    if keep_warm:
        _WARM_DETECTORS[key] = det
    return det


def _pipeline_status_md(stage: int, lines: List[str], header: str) -> str:
    steps = [
        "1. MTCNN face detection & stabilization",
        "2. D3 temporal acceleration (CLIP ViT-B/16)",
        "3. ReStraV-based curvature (DINOv2 ViT-S/14)",
        "4. Effort FF++ spatial SVD (CLIP ViT-L/14)",
        "5. Spatio-Temporal Fusion (2D RF, 7D RF, 2D LR)",
    ]
    bar = []
    for i, label in enumerate(steps, 1):
        icon = "✅" if i < stage else ("⏳" if i == stage else "⬜")
        bar.append(f"{icon} {label}")
    extra = ("\n\n" + "\n".join(lines)) if lines else ""
    return f"### {header}\n" + "\n".join(bar) + extra


def stream_live_pipeline(
    preset_choice: Optional[str],
    video_path: Optional[str],
    bank: Dict[str, DemoClip],
    preset_map: Dict[str, str],
    results_dir: Path = DEFAULT_RESULTS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
):
    """Stream live MTCNN -> D3 -> ReStraV -> Effort -> Fusion progress step-by-step."""
    cid = preset_map.get(preset_choice or "")
    clip = bank.get(cid) if cid else None
    raw_preset = (data_dir / "clips" / clip.label / f"{cid}.mp4") if clip else None
    vfile = Path(video_path) if video_path else raw_preset
    # Only treat as preset (held-out fold) if user did not replace the video with an external upload
    is_preset = bool(clip and raw_preset and vfile and vfile.name == raw_preset.name)
    active_cid = cid if is_preset else None

    if vfile is None or not vfile.exists():
        yield "Please select a preset MP4 or upload a video.", None, None, pd.DataFrame(), None
        return

    t_start = time.perf_counter()
    device_note = "CPU"
    try:
        import cv2  # noqa: F401
        import facenet_pytorch  # noqa: F401
        import torch
        import transformers  # noqa: F401

        from swe599_avatar.detectors.d3_iccv25 import D3Detector
        from swe599_avatar.detectors.effort_icml25 import EffortDetector
        from swe599_avatar.detectors.restrav_neurips25 import ReStraVDetector
        from swe599_avatar.preprocessing.face_crop import MTCNNVideoExtractor

        use_cuda = torch.cuda.is_available()
        device_note = "GPU (CUDA)" if use_cuda else "CPU"
    except ModuleNotFoundError as exc:
        strip, _ = _extract_face_strip(vfile)
        warn = (
            f"### ⚠️ Live Pipeline Dependency Missing (`{exc.name}`)\n"
            "Install `torch`, `transformers`, `gdown`, and `facenet-pytorch` in `.venv`."
        )
        yield warn, None, strip, pd.DataFrame(), None
        return

    keep_warm = not use_cuda
    notes: List[str] = []
    if is_preset and clip:
        notes.append(
            f"- **Input:** `{clip.clip_id}` ({clip.speaker_name} · `{clip.label.upper()} / "
            f"{clip.generator}`) · Running on **{device_note}**"
        )
    else:
        notes.append(f"- **Input:** `{vfile.name}` (Custom upload) · Running on **{device_note}**")

    title = "Running Live Forensic Pipeline…"
    # Stage 1: MTCNN
    yield _pipeline_status_md(1, notes, title), None, None, pd.DataFrame(), None
    t0 = time.perf_counter()
    extractor = _WARM_DETECTORS.get("mtcnn") if keep_warm else None
    if extractor is None:
        extractor = MTCNNVideoExtractor()
        if keep_warm:
            _WARM_DETECTORS["mtcnn"] = extractor
    crops = extractor(vfile)
    idx = np.linspace(0, len(crops.frames_32) - 1, 4, dtype=int)
    strip = np.concatenate([crops.frames_32[i] for i in idx], axis=1)
    crop_mp4 = _save_crop_video(crops.frames_32, vfile.stem)
    notes.append(
        f"- **MTCNN ({time.perf_counter() - t0:.1f}s):** "
        f"2D `{crops.mtcnn_hits}/{crops.mtcnn_total}`, "
        f"temporal `{crops.hits_32}/5` anchors → `32 × 224×224` stabilized face clip"
    )
    yield _pipeline_status_md(2, notes, title), crop_mp4, strip, pd.DataFrame(), None

    # Stage 2: D3
    t0 = time.perf_counter()
    d3_det = _get_live_detector("d3", lambda: D3Detector(polarity="avatar"), keep_warm)
    try:
        d3_r = d3_det.predict_clip(crops.frames_32)
    finally:
        if not keep_warm:
            d3_det.unload()
    scores: Dict[str, float] = {"D3_Avatar_ICCV25_Prob": d3_r.fake_prob}
    notes.append(f"- **D3 ({time.perf_counter() - t0:.1f}s):** volatility `{d3_r.raw_score:.3f}`")
    fig_d3 = render_temporal_plot(d3_r.diagnostics, {}, f"Live Trace: {vfile.name}")
    yield (
        _pipeline_status_md(3, notes, title),
        crop_mp4,
        strip,
        build_detector_table(scores),
        fig_d3,
    )

    # Stage 3: ReStraV
    t0 = time.perf_counter()
    rs_det = _get_live_detector("rs", lambda: ReStraVDetector(), keep_warm)
    try:
        rs_r = rs_det.predict_clip(crops.frames_32)
    finally:
        if not keep_warm:
            rs_det.unload()
    scores["ReStraV_NeurIPS25_Prob"] = rs_r.fake_prob
    notes.append(
        f"- **ReStraV ({time.perf_counter() - t0:.1f}s):** mean angle `{rs_r.raw_score:.1f}°`"
    )
    fig_both = render_temporal_plot(d3_r.diagnostics, rs_r.diagnostics, f"Live Trace: {vfile.name}")
    yield (
        _pipeline_status_md(4, notes, title),
        crop_mp4,
        strip,
        build_detector_table(scores),
        fig_both,
    )

    # Stage 4: Effort FF++
    t0 = time.perf_counter()
    weights_dir = data_dir / "weights"
    effort_det = _get_live_detector(
        "effort", lambda: EffortDetector(variant="ffpp", weights_dir=weights_dir), keep_warm
    )
    try:
        effort_r = effort_det.predict_clip(crops.frames_2d)
    finally:
        if not keep_warm:
            effort_det.unload()
    scores["Effort_FFPP_ICML25_Prob"] = effort_r.fake_prob
    notes.append(
        f"- **Effort FF++ ({time.perf_counter() - t0:.1f}s):** "
        f"face score `{effort_r.raw_score:.3f}`"
    )
    yield (
        _pipeline_status_md(5, notes, title),
        crop_mp4,
        strip,
        build_detector_table(scores),
        fig_both,
    )

    # Stage 5: Fusion (2D RF, 7D RF, 2D LR)
    t0 = time.perf_counter()
    fused = predict_fusion_bundle(results_dir, d3_r.diagnostics, effort_r.raw_score, active_cid)
    scores.update(fused)
    total_s = time.perf_counter() - t_start
    mode = "Held-out speaker fold" if active_cid else "Trained on full 83-clip benchmark"
    notes.append(f"- **Fusion ({time.perf_counter() - t0:.1f}s):** {mode} · Total `{total_s:.1f}s`")
    yield (
        _pipeline_status_md(6, notes, f"Analysis Complete ({total_s:.1f}s)"),
        crop_mp4,
        strip,
        build_detector_table(scores),
        fig_both,
    )


def build_playable_pairs(
    pairs_json: Path, bank: Dict[str, DemoClip]
) -> List[Tuple[str, str]]:
    """Return ordered (real_clip_id, fake_clip_id) pairs that have local videos."""
    pairs = json.loads(Path(pairs_json).read_text(encoding="utf-8"))
    out: List[Tuple[str, str]] = []
    for pair in pairs:
        rcid, fcid = str(pair["real_clip"]), str(pair["fake_clip"])
        if (
            rcid in bank
            and fcid in bank
            and bank[rcid].video_path is not None
            and bank[fcid].video_path is not None
        ):
            out.append((rcid, fcid))
    return out


def pick_speaker_clip(
    pair_idx: int,
    speaker_pairs: List[Tuple[str, str]],
    bank: Dict[str, DemoClip],
    seen: Optional[List[int]] = None,
):
    """Select real or AI twin with 50/50 probability for a given speaker index."""
    if not speaker_pairs:
        return None, [], None, "No local MP4 clips found.", pd.DataFrame(), None, None, ""
    idx = pair_idx % len(speaker_pairs)
    cid = random.choice(speaker_pairs[idx])
    updated_seen = list(seen or [])
    if idx not in updated_seen:
        updated_seen.append(idx)
    if len(updated_seen) >= len(speaker_pairs):
        updated_seen = [idx]
    msg = f"**Speaker {idx + 1}** — Watch the clip and choose **Real Human** or **AI Avatar**."
    return (
        cid,
        updated_seen,
        str(bank[cid].video_path),
        msg,
        pd.DataFrame(),
        None,
        None,
        "",
    )


def pick_next_unseen_speaker(
    speaker_pairs: List[Tuple[str, str]],
    bank: Dict[str, DemoClip],
    seen: Optional[List[int]] = None,
):
    """Pick a random speaker not yet visited in the current cycle."""
    if not speaker_pairs:
        return None, [], None, "No local MP4 clips found.", pd.DataFrame(), None, None, ""
    visited = set(seen or [])
    remaining = [i for i in range(len(speaker_pairs)) if i not in visited]
    if not remaining:
        remaining = list(range(len(speaker_pairs)))
        seen = []
    return pick_speaker_clip(random.choice(remaining), speaker_pairs, bank, seen)


def build_demo(
    pairs_json: Path = DEFAULT_PAIRS_JSON,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
):
    """Build the 2-Tab Gradio Blocks interface."""
    import gradio as gr

    if results_dir == DEFAULT_RESULTS_DIR and not results_dir.exists() and PREVIEW_DIR.exists():
        results_dir = PREVIEW_DIR
    bank = load_demo_bank(pairs_json=pairs_json, results_dir=results_dir, data_dir=data_dir)
    speaker_pairs = build_playable_pairs(pairs_json, bank)
    playable = [c.clip_id for c in bank.values() if c.video_path is not None]
    preset_map = {
        f"[{'REAL' if bank[c].label == 'real' else f'FAKE - {bank[c].generator}'}] "
        f"{bank[c].speaker_name} ({c})": c
        for c in sorted(playable)
    }
    preset_labels = list(preset_map.keys())

    init_cid = random.choice(speaker_pairs[0]) if speaker_pairs else None
    init_vid = str(bank[init_cid].video_path) if init_cid else None
    init_seen = [0] if speaker_pairs else []
    init_msg = (
        "**Speaker 1** — Watch the clip and choose **Real Human** or **AI Avatar**."
        if init_cid
        else "No local MP4 clips found."
    )
    with gr.Blocks(title="SWE 599 — AI Avatar Forensics Demo") as demo:
        gr.Markdown(
            "# SWE 599 — Commercial AI Avatar Forensics Demo\n"
            "Compare your guess with the detector. Scores at or above 0.50 indicate an avatar."
        )
        if results_dir.name == PREVIEW_DIR.name:
            gr.Markdown("**Preview · benchmark recorded before the six ROI corrections.**")
        with gr.Tabs():
            with gr.Tab("🎯 Can YOU Beat the Detector?"):
                cur_id = gr.State(init_cid)
                seen_state = gr.State(init_seen)
                gr.Markdown(
                    f"Pick a speaker (`1–{len(speaker_pairs)}`) — each click serves either their "
                    "real clip or AI twin with 50/50 probability."
                )
                speaker_btns = []
                cols_per_row = 8
                for start in range(0, len(speaker_pairs), cols_per_row):
                    with gr.Row():
                        for idx in range(start, min(start + cols_per_row, len(speaker_pairs))):
                            speaker_btns.append(
                                (
                                    idx,
                                    gr.Button(
                                        f"Speaker {idx + 1}",
                                        size="sm",
                                        min_width=95,
                                        variant="secondary",
                                    ),
                                )
                            )
                with gr.Row():
                    with gr.Column():
                        q_vid = gr.Video(
                            value=init_vid, interactive=False, label="Mystery Clip", height=320
                        )
                        with gr.Row():
                            b_real = gr.Button("👤 Real Human", variant="secondary")
                            b_fake = gr.Button("🤖 AI Avatar", variant="primary")
                            b_next = gr.Button("🎲 Random Speaker")
                        t_lbl = gr.Markdown("")
                        t_vid = gr.Video(label="👯 Paired Twin (Same Speaker)", height=260)
                    with gr.Column():
                        q_res = gr.Markdown(init_msg)
                        q_tbl = gr.Dataframe(label="Detector Comparison", interactive=False)
                        q_plt = gr.Plot(label="32-Frame Temporal Forensics")
                outs = [q_res, q_tbl, q_plt, t_vid, t_lbl]
                pick_outs = [cur_id, seen_state, q_vid, *outs]
                b_real.click(lambda c: evaluate_challenge_guess(c, "real", bank), [cur_id], outs)
                b_fake.click(lambda c: evaluate_challenge_guess(c, "fake", bank), [cur_id], outs)
                b_next.click(
                    lambda s: pick_next_unseen_speaker(speaker_pairs, bank, s),
                    [seen_state],
                    pick_outs,
                )
                for idx, btn in speaker_btns:
                    btn.click(
                        lambda s, i=idx: pick_speaker_clip(i, speaker_pairs, bank, s),
                        [seen_state],
                        pick_outs,
                    )
            with gr.Tab("🔬 Live Forensic Pipeline"):
                def _preset_video_path(choice: Optional[str]) -> Optional[str]:
                    cid = preset_map.get(choice or "")
                    if not cid or cid not in bank:
                        return None
                    raw = data_dir / "clips" / bank[cid].label / f"{cid}.mp4"
                    if raw.exists():
                        return str(raw)
                    return str(bank[cid].video_path) if bank[cid].video_path else None

                init_p = preset_labels[0] if preset_labels else None
                init_raw = _preset_video_path(init_p)
                with gr.Row():
                    with gr.Column():
                        p_drop = gr.Dropdown(
                            ["(Custom Upload)", *preset_labels],
                            value=init_p,
                            label="Preset MP4 (or choose Custom Upload)",
                        )
                        p_vid = gr.Video(
                            value=init_raw,
                            label="1. Input Video (Playable Preset or Upload MP4)",
                            height=250,
                        )
                        p_run = gr.Button("🔍 Run Live Pipeline", variant="primary")
                        p_crop_vid = gr.Video(
                            label="2. MTCNN Cropped Face Video (32 Stabilized Frames)",
                            interactive=False,
                            height=220,
                        )
                        p_img = gr.Image(label="3. MTCNN 4-Frame Face Strip (224×224)")
                    with gr.Column():
                        p_md = gr.Markdown(
                            "Select a preset MP4 or upload your own video, then click "
                            "**Run Live Pipeline**."
                        )
                        p_tbl = gr.Dataframe(label="4. Model Predictions", interactive=False)
                        p_plt = gr.Plot(label="5. Temporal Trajectory Diagnostics")
                def _run_live(pr, vid):
                    yield from stream_live_pipeline(
                        pr, vid, bank, preset_map, results_dir, data_dir
                    )

                p_drop.change(_preset_video_path, [p_drop], [p_vid])
                p_run.click(
                    _run_live,
                    [p_drop, p_vid],
                    [p_md, p_crop_vid, p_img, p_tbl, p_plt],
                )
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="SWE 599 Interactive Gradio Demo")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--pairs-json", type=Path, default=DEFAULT_PAIRS_JSON)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    allowed = [
        str((a.data_dir / name).resolve()) for name in ("clips", "demo_faces")
    ] + [str(_crop_video_dir().resolve())]
    build_demo(a.pairs_json, a.results_dir, a.data_dir).launch(
        server_port=a.port,
        share=a.share,
        allowed_paths=allowed,
    )


if __name__ == "__main__":
    main()
