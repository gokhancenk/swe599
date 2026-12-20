"""SWE 599 Interactive 2-Tab Gradio Demo (FR-7).

Tab 1 — Can YOU Beat the Detector?: Clean 1:1 Real vs. AI Twin challenge + Paired Twin Reveal.
Tab 2 — Live Forensic Pipeline: Labeled MP4 presets + optional upload -> MTCNN + 2025 SOTA.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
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
DEFAULT_DATA_DIR = Path.home() / "Documents" / "swe599_data"

DISPLAY_MODELS: List[Tuple[str, str, str]] = [
    ("Fusion_SpatioTemporal_7D_CV_rf_Prob", "Fusion · 7D RF", "2025 Fusion"),
    ("Fusion_SpatioTemporal_2D_CV_logreg_Prob", "Fusion · 2D LR", "2025 Fusion"),
    ("D3_Avatar_ICCV25_Prob", "D3 Avatar Polarity (ICCV'25)", "2025 Temporal"),
    ("Effort_FFPP_ICML25_Prob", "Effort FF++ SVD (ICML'25)", "2025 Spatial"),
    ("ReStraV_NeurIPS25_Prob", "ReStraV Curvature (NeurIPS'25)", "2025 Temporal"),
    ("VideoMAE_B_Prob", "VideoMAE-Base (Legacy 2024)", "Legacy 2024"),
    ("SigLIP2_2D_Prob", "SigLIP2 2D (Legacy 2024)", "Legacy 2024"),
]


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
    verdict = fusion_verdict(clip.scores)
    vol = clip.d3_diag.get("volatility")
    md = (
        f"### {banner}\n"
        f"- **Ground Truth:** {truth} · Speaker: **{clip.speaker_name}** (`{clip.clip_id}`)\n"
        f"- **7D RF (held-out speaker):** {verdict}"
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


def predict_fusion(results_dir, diagnostics, effort, preset_id=None):
    """Fit on all training clips for uploads, excluding the held-out fold for presets."""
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

    def vector(d, e):
        return [float(d[key]) for key in D3_SCALAR_KEYS] + [float(e)]

    x = [vector(features[c], e) for c, e in df.Effort_FFPP_ICML25_Raw.items()]
    model = make_classifier("rf", seed).fit(x, df.label.eq("fake").astype(int))
    return float(model.predict_proba([vector(diagnostics, effort)])[0, 1])


def analyze_live_video(
    preset_choice: Optional[str],
    uploaded_path: Optional[str],
    use_cached: bool,
    bank: Dict[str, DemoClip],
    preset_map: Dict[str, str],
    results_dir: Path = DEFAULT_RESULTS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[str, Optional[np.ndarray], pd.DataFrame, Any, Dict[str, Any]]:
    """Run live MTCNN + D3/ReStraV inference or fast precomputed lookup for preset clips."""
    cid = preset_map.get(preset_choice or "") if not uploaded_path else None
    clip = bank.get(cid) if cid else None
    vfile = Path(uploaded_path) if uploaded_path else (clip.video_path if clip else None)

    if use_cached and clip is not None:
        strip, note = _extract_face_strip(vfile) if (vfile and vfile.exists()) else (None, "Cached")
        md = (
            f"### Cached 7D RF · {fusion_verdict(clip.scores)}\n"
            f"- **Preset:** `{clip.clip_id}` — **{clip.speaker_name}** "
            f"(`{clip.label.upper()} / {clip.generator}`) · {note}"
        )
        rep = {
            "clip_id": clip.clip_id,
            "ground_truth": clip.label,
            "generator": clip.generator,
            "d3_volatility": clip.d3_diag.get("volatility"),
            "restrav_curvature_deg": clip.rs_diag.get("mean_curvature_deg"),
            "scores": {k: round(v, 4) for k, v in clip.scores.items() if k.endswith("_Prob")},
        }
        return (
            md,
            strip,
            build_detector_table(clip.scores),
            render_temporal_plot(clip.d3_diag, clip.rs_diag, f"Forensic Trace: {clip.clip_id}"),
            rep,
        )

    if clip:
        vfile = data_dir / "clips" / clip.label / f"{cid}.mp4"
    if vfile is None or not vfile.exists():
        return "Please select a preset MP4 or upload a video.", None, pd.DataFrame(), None, {}

    try:
        import cv2  # noqa: F401
        import facenet_pytorch  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        from swe599_avatar.detectors.d3_iccv25 import D3Detector
        from swe599_avatar.detectors.effort_icml25 import EffortDetector
        from swe599_avatar.detectors.restrav_neurips25 import ReStraVDetector
        from swe599_avatar.preprocessing.face_crop import MTCNNVideoExtractor
    except ModuleNotFoundError as exc:
        strip, _ = _extract_face_strip(vfile)
        warn = (
            f"### ⚠️ Live GPU Inference Unavailable Locally (`{exc.name}` not installed)\n"
            "- Keep **Use cached T4 diagnostics (instant)** checked on this CPU-only laptop, "
            "or launch `app/demo.py --share` on **Google Colab T4** for live custom-MP4 inference."
        )
        return warn, strip, pd.DataFrame(), None, {"error": f"missing_dependency:{exc.name}"}

    crops = MTCNNVideoExtractor()(vfile)
    idx = np.linspace(0, len(crops.frames_32) - 1, 4, dtype=int)
    strip = np.concatenate([crops.frames_32[i] for i in idx], axis=1)
    outs = {}
    for key, det, stream in (
        ("d3", D3Detector(polarity="avatar"), crops.frames_32),
        ("rs", ReStraVDetector(), crops.frames_32),
        ("effort", EffortDetector(variant="ffpp"), crops.frames_2d),
    ):
        try:
            det.load()
            outs[key] = det.predict_clip(stream)
        finally:
            det.unload()
    d3_r, rs_r, effort = outs["d3"], outs["rs"], outs["effort"]
    scores = {
        "D3_Avatar_ICCV25_Prob": d3_r.fake_prob,
        "ReStraV_NeurIPS25_Prob": rs_r.fake_prob,
        "Effort_FFPP_ICML25_Prob": effort.fake_prob,
    }
    scores[RF_KEY] = predict_fusion(results_dir, d3_r.diagnostics, effort.raw_score, cid)
    mode = "Held-out fold" if cid else "Upload · trained on the full benchmark"
    md = (
        f"### Live 7D RF · {fusion_verdict(scores)}\n"
        f"- {mode} · D3 `{d3_r.raw_score:.3f}` · ReStraV `{rs_r.raw_score:.1f}°`\n"
        f"- MTCNN hits · 2D {crops.mtcnn_hits}/{crops.mtcnn_total}, "
        f"temporal {crops.hits_32}/5"
    )
    rep = {"file": vfile.name, "d3_vol": round(d3_r.raw_score, 4), "scores": scores}
    fig = render_temporal_plot(d3_r.diagnostics, rs_r.diagnostics, f"Live: {vfile.name}")
    return md, strip, build_detector_table(scores), fig, rep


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
    playable = [c.clip_id for c in bank.values() if c.video_path is not None]
    preset_map = {
        f"[{'REAL' if bank[c].label == 'real' else f'FAKE - {bank[c].generator}'}] "
        f"{bank[c].speaker_name} ({c})": c
        for c in sorted(playable)
    }
    preset_labels = list(preset_map.keys())

    def pick_random(prev_id: Optional[str]):
        pool = [c for c in playable if c != prev_id] or playable
        if not pool:
            return None, None, "No local MP4 clips found.", pd.DataFrame(), None, None, ""
        cid = random.choice(pool)
        msg = "Watch the clip and choose **Real Human** or **AI Avatar**."
        return cid, str(bank[cid].video_path), msg, pd.DataFrame(), None, None, ""

    init_cid = playable[0] if playable else None
    init_vid = str(bank[init_cid].video_path) if init_cid else None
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
                with gr.Row():
                    with gr.Column():
                        q_vid = gr.Video(
                            value=init_vid, interactive=False, label="Mystery Clip", height=320
                        )
                        with gr.Row():
                            b_real = gr.Button("👤 Real Human", variant="secondary")
                            b_fake = gr.Button("🤖 AI Avatar", variant="primary")
                            b_next = gr.Button("🎲 Next Clip")
                        t_lbl = gr.Markdown("")
                        t_vid = gr.Video(label="👯 Paired Twin (Same Speaker)", height=260)
                    with gr.Column():
                        q_res = gr.Markdown("Watch the clip and make your guess!")
                        q_tbl = gr.Dataframe(label="Detector Comparison", interactive=False)
                        q_plt = gr.Plot(label="32-Frame Temporal Forensics")
                outs = [q_res, q_tbl, q_plt, t_vid, t_lbl]
                b_real.click(lambda c: evaluate_challenge_guess(c, "real", bank), [cur_id], outs)
                b_fake.click(lambda c: evaluate_challenge_guess(c, "fake", bank), [cur_id], outs)
                b_next.click(pick_random, [cur_id], [cur_id, q_vid, *outs])
            with gr.Tab("🔬 Live Forensic Pipeline"):
                with gr.Row():
                    with gr.Column():
                        init_p = preset_labels[0] if preset_labels else None
                        p_drop = gr.Dropdown(preset_labels, value=init_p, label="Preset MP4")
                        p_up = gr.Video(label="Or Upload Custom MP4 (optional)", height=240)
                        p_ch = gr.Checkbox(value=True, label="Use cached T4 diagnostics (instant)")
                        p_run = gr.Button("🔍 Analyze Video", variant="primary")
                        p_img = gr.Image(label="Face Preview Strip (4 Frames)")
                    with gr.Column():
                        p_md = gr.Markdown("Select a preset MP4 or upload a clip, then Analyze.")
                        p_tbl = gr.Dataframe(label="Model Predictions", interactive=False)
                        p_plt = gr.Plot(label="Temporal Trajectory Diagnostics")
                        p_js = gr.JSON(label="Forensic JSON Report")
                p_run.click(
                    lambda pr, up, ch: analyze_live_video(
                        pr, up, ch, bank, preset_map, results_dir, data_dir
                    ),
                    [p_drop, p_up, p_ch],
                    [p_md, p_img, p_tbl, p_plt, p_js],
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
    build_demo(a.pairs_json, a.results_dir, a.data_dir).launch(
        server_port=a.port,
        share=a.share,
        allowed_paths=[str((a.data_dir / name).resolve()) for name in ("clips", "demo_faces")],
    )


if __name__ == "__main__":
    main()
