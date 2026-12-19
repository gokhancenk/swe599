"""Publication-ready 300 DPI plotting utilities for SWE 599 report & poster (FR-6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#475569"]


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "legend.fontsize": 8.5, "figure.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25,
    })


def plot_roc_curves(
    clip_df: pd.DataFrame, out_path: Path, fusion_oof: Optional[pd.DataFrame] = None
) -> Path:
    """Plot ROC curves for benchmarked detectors and optional Fusion OOF predictions."""
    _style()
    y = (clip_df["label"] == "fake").astype(int).to_numpy()
    raw_cols = [c for c in clip_df.columns if c.endswith("_Raw")]
    curves: List[tuple[str, float, np.ndarray, np.ndarray]] = []
    for col in raw_cols:
        name = col[:-4]
        scores = clip_df[col].to_numpy(dtype=float)
        if np.all(np.isfinite(scores)) and len(np.unique(y)) == 2:
            fpr, tpr, _ = roc_curve(y, scores)
            curves.append((name, float(roc_auc_score(y, scores)), fpr, tpr))

    if fusion_oof is not None and "label" in fusion_oof.columns:
        fy = (fusion_oof["label"] == "fake").astype(int).to_numpy()
        for col in [c for c in fusion_oof.columns if c.startswith("Fusion_Temporal_")]:
            scores = fusion_oof[col].to_numpy(dtype=float)
            if np.all(np.isfinite(scores)) and len(np.unique(fy)) == 2:
                fpr, tpr, _ = roc_curve(fy, scores)
                curves.append((col, float(roc_auc_score(fy, scores)), fpr, tpr))

    curves.sort(key=lambda x: x[1], reverse=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for i, (name, auc, fpr, tpr) in enumerate(curves[:8]):
        lw = 2.6 if "Fusion" in name or "D3" in name else 1.7
        ax.plot(fpr, tpr, lw=lw, color=PALETTE[i % len(PALETTE)], label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves on Identity-Matched AI Avatars (N={len(clip_df)})")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_model_comparison(
    bench_df: pd.DataFrame, out_path: Path, fusion_df: Optional[pd.DataFrame] = None
) -> Path:
    """Horizontal bar comparison of ROC-AUC and F1@0.50 across all evaluated models."""
    _style()
    frames = [bench_df[["Model", "ROC_AUC", "F1@0.50"]].copy()]
    if fusion_df is not None and not fusion_df.empty:
        sub = fusion_df[fusion_df["Model"].str.contains("Fusion_Temporal|ReStraV_22D", na=False)]
        if not sub.empty:
            frames.append(sub[["Model", "ROC_AUC", "F1@0.50"]].copy())
    df = pd.concat(frames, ignore_index=True).drop_duplicates("Model")
    df = df.sort_values("ROC_AUC", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(df))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.0, max(4.2, 0.42 * len(df))))
    ax.barh(y_pos + h / 2, df["ROC_AUC"], height=h, color="#2563eb", label="ROC-AUC")
    ax.barh(y_pos - h / 2, df["F1@0.50"], height=h, color="#059669", label="F1@0.50")
    ax.axvline(0.5, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Model"])
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title("Model Benchmark: ROC-AUC vs. Calibrated F1@0.50")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_generator_breakdown(clip_df: pd.DataFrame, out_path: Path) -> Path:
    """Compare mean fake probability per commercial AI avatar generator."""
    _style()
    fake_df = clip_df[clip_df["label"] == "fake"].copy()
    prob_cols = [c for c in fake_df.columns if c.endswith("_Prob")]
    top_cols = prob_cols[:4]
    counts = fake_df["generator"].value_counts()
    gens = counts.index.tolist()
    if fake_df.empty or not top_cols:
        raise ValueError("Generator breakdown requires fake rows and *_Prob columns.")

    x = np.arange(len(gens))
    w = 0.78 / max(1, len(top_cols))
    fig, ax = plt.subplots(figsize=(max(7.5, 0.75 * len(gens)), 4.6))
    for i, col in enumerate(top_cols):
        means = [float(fake_df.loc[fake_df["generator"] == g, col].mean()) for g in gens]
        offset = (i - (len(top_cols) - 1) / 2) * w
        ax.bar(x + offset, means, width=w, color=PALETTE[i % len(PALETTE)], label=col[:-5])
    ax.axhline(0.5, color="k", ls="--", lw=0.9, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={counts[g]})" for g in gens], rotation=28, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean Predicted Fake Probability")
    ax.set_title("Detection Response Across Commercial AI Avatar Generators")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_temporal_distributions(
    clip_df: pd.DataFrame, features_json: Path, out_path: Path
) -> Path:
    """Two-panel Real vs. AI Avatar distribution for D3 volatility & ReStraV curvature."""
    _style()
    diag: Dict[str, Dict[str, Dict[str, object]]] = json.loads(
        features_json.read_text(encoding="utf-8")
    )
    d3_key = next((k for k in diag if "D3" in k), None)
    rs_key = next((k for k in diag if "ReStraV" in k), None)
    if not d3_key or not rs_key:
        raise ValueError("temporal_features.json must contain both D3 and ReStraV diagnostics.")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    specs = [
        (axes[0], d3_key, "volatility", "D3 2nd-Order Volatility (CLIP ViT-B/16)"),
        (axes[1], rs_key, "mean_angle", "ReStraV Mean Turning Angle (deg, DINOv2)"),
    ]
    for ax, mkey, fkey, title in specs:
        real_vals, fake_vals = [], []
        for row in clip_df.itertuples(index=False):
            rec = diag[mkey].get(str(row.clip_id), {})
            if fkey in rec:
                (fake_vals if row.label == "fake" else real_vals).append(float(rec[fkey]))
        bp = ax.boxplot(
            [real_vals, fake_vals], tick_labels=["Real Human", "AI Avatar"],
            patch_artist=True, widths=0.45,
        )
        for patch, color in zip(bp["boxes"], ["#059669", "#dc2626"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        for idx, (vals, color) in enumerate([(real_vals, "#059669"), (fake_vals, "#dc2626")], 1):
            jitter = np.linspace(-0.08, 0.08, len(vals)) if vals else []
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=16, alpha=0.75, color=color)
        ax.set_title(title)
    fig.suptitle("Temporal Trajectory Separation: Real Speakers vs. AI Digital Twins", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_robustness_curves(rob_df: pd.DataFrame, out_path: Path) -> Path:
    """Two-panel ROC-AUC degradation curves for H.264 CRF and resolution downscaling."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.1), sharey=True)
    panels = [
        (axes[0], ["clean", "crf23", "crf32", "crf40"], "H.264 Compression (CRF)"),
        (axes[1], ["clean", "downscale_2x", "downscale_3x"], "Resolution Downscaling"),
    ]
    models = rob_df["Model"].unique().tolist()
    for ax, order, title in panels:
        present = [p for p in order if p in set(rob_df["Perturbation"])]
        for i, m in enumerate(models):
            sub = rob_df[(rob_df["Model"] == m) & (rob_df["Perturbation"].isin(present))]
            vals = [float(sub.loc[sub["Perturbation"] == p, "ROC_AUC"].iloc[0]) for p in present]
            ax.plot(present, vals, marker="o", lw=2.0, color=PALETTE[i % len(PALETTE)], label=m)
        ax.axhline(0.5, color="k", ls="--", lw=0.9, alpha=0.5)
        ax.set_ylim(0.2, 1.02)
        ax.set_title(title)
        ax.set_ylabel("ROC-AUC")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_plots(
    results_dir: str | Path, output_dir: Optional[str | Path] = None
) -> List[Path]:
    """Generate all available 300 DPI publication figures from a benchmark outputs folder."""
    res_dir = Path(results_dir)
    out_dir = Path(output_dir) if output_dir else res_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    clip_csv = res_dir / "clip_level_results.csv"
    bench_csv = res_dir / "benchmark_summary.csv"
    fusion_csv = res_dir / "fusion_summary.csv"
    fusion_oof_csv = res_dir / "fusion_oof_predictions.csv"
    feat_json = res_dir / "temporal_features.json"
    rob_csv = res_dir / "robustness_summary.csv"

    clip_df = pd.read_csv(clip_csv) if clip_csv.exists() else None
    fusion_df = pd.read_csv(fusion_csv) if fusion_csv.exists() else None
    fusion_oof = pd.read_csv(fusion_oof_csv) if fusion_oof_csv.exists() else None

    if clip_df is not None:
        saved.append(plot_roc_curves(clip_df, out_dir / "fig1_roc_curves.png", fusion_oof))
        saved.append(plot_generator_breakdown(clip_df, out_dir / "fig3_generator_breakdown.png"))
        if feat_json.exists():
            saved.append(
                plot_temporal_distributions(
                    clip_df, feat_json, out_dir / "fig4_temporal_distributions.png"
                )
            )
    if bench_csv.exists():
        saved.append(
            plot_model_comparison(
                pd.read_csv(bench_csv), out_dir / "fig2_model_comparison.png", fusion_df
            )
        )
    if rob_csv.exists():
        rob_fig = out_dir / "fig5_robustness_degradation.png"
        saved.append(plot_robustness_curves(pd.read_csv(rob_csv), rob_fig))
    return saved
