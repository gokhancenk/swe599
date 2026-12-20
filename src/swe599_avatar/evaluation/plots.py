"""Publication figures and source tables for the identity-matched benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .statistics import D3, RF, aligned_scores, generator_auc, speaker_summary

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    RF: "Fusion 7D · RF",
    D3: "D3 · avatar",
    "Effort_FFPP_ICML25": "Effort · FF++",
    "ReStraV_NeurIPS25": "ReStraV",
    "VideoMAE_B": "VideoMAE-B",
    "DeMamba_GenVideo25": "DeMamba",
    "D3_ICCV25": "D3 · original",
    "Effort_GenImage_ICML25": "Effort · GenImage",
}
COLORS = ["#005b68", "#cf511c", "#4347a2", "#b58400", "#4581b4", "#a94278", "#60676f"]


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.axisbelow": True,
        }
    )


def _save(fig, path):
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _label(key):
    return LABELS.get(
        key, key.replace("Fusion_SpatioTemporal", "Fusion").replace("_CV_", " · ").replace("_", " ")
    )


def _selection(scores, count):
    return [k for k in list(LABELS)[:count] if k in scores] or list(scores)[:count]


def plot_roc_curves(frame, scores, path):
    y = frame.label.eq("fake")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    for i, key in enumerate(_selection(scores, 7)):
        s = scores[key]
        fpr, tpr, _ = roc_curve(y, s)
        precision, recall, _ = precision_recall_curve(y, s)
        style = dict(color=COLORS[i], lw=2.1 if i < 2 else 1.3)
        axes[0].plot(fpr, tpr, label=f"{_label(key)}   {roc_auc_score(y, s):.3f}", **style)
        axes[1].step(
            recall,
            precision,
            where="post",
            label=f"{_label(key)}   {average_precision_score(y, s):.3f}",
            **style,
        )
    axes[0].plot([0, 1], [0, 1], "--", color="#999999")
    axes[1].axhline(y.mean(), ls="--", color="#999999")
    axes[0].set(title="ROC · area under curve", xlabel="False positive rate", ylabel="Recall")
    axes[1].set(title="Precision–recall · average precision", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.02))
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2, frameon=False
        )
    fig.suptitle(f"Commercial avatar detection   /   {y.sum()} avatars, {(~y).sum()} real clips")
    return _save(fig, path)


def plot_model_comparison(summary, path):
    data = summary.sort_values("ROC_AUC")
    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.29 * len(data) + 1.3)))
    for i, (key, row) in enumerate(data.iterrows()):
        color = "#005b68" if "_CV_" in key else "#cf511c"
        if "CI_low" in data:
            ax.hlines(i, row.CI_low, row.CI_high, color=color, alpha=0.65, lw=2)
        ax.scatter(row.ROC_AUC, i, color=color, s=28)
        ax.text(1.02, i, f"{row.ROC_AUC:.3f}", va="center", fontsize=9)
    ax.axvline(0.5, ls="--", color="#64748b", lw=1)
    ax.set_yticks(range(len(data)), [_label(k) for k in data.index], fontsize=9)
    ax.set(xlim=(0, 1), xlabel="ROC-AUC", title="Detector performance")
    ax.plot([], [], "o", color="#005b68", label="Speaker-disjoint CV")
    ax.plot([], [], "o", color="#cf511c", label="Fixed detector")
    ax.legend(loc="lower right", fontsize=8)
    if "CI_low" in data:
        ax.set_title("ROC-AUC with 95% speaker bootstrap intervals")
    return _save(fig, path)


def plot_generator_breakdown(table, n_real, path):
    keys = _selection(table, 4)
    vals = table[keys].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.grid(False)
    ax.imshow(vals, cmap="BrBG", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(keys)), [_label(k) for k in keys])
    ax.set_yticks(range(len(table)), table.index)
    for (i, j), val in np.ndenumerate(vals):
        ax.text(
            j,
            i,
            f"{val:.3f}",
            ha="center",
            va="center",
            color="white" if abs(val - 0.5) > 0.30 else "#141e2c",
        )
    ax.set_title(f"Generator ROC-AUC against all {n_real} real clips", pad=12)
    ax.set_xlabel("Brown < 0.50   ·   Teal > 0.50   ·   Small groups are exploratory", labelpad=12)
    return _save(fig, path)


def plot_temporal_distributions(clip_df: pd.DataFrame, features_json: Path, out_path: Path) -> Path:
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
        (axes[1], rs_key, "mean_curvature_deg", "ReStraV Mean Turning Angle (deg, DINOv2)"),
    ]
    for ax, mkey, fkey, title in specs:
        real_vals, fake_vals = [], []
        for row in clip_df.itertuples(index=False):
            rec = diag[mkey].get(str(row.clip_id), {})
            if fkey in rec:
                (fake_vals if row.label == "fake" else real_vals).append(float(rec[fkey]))
        bp = ax.boxplot(
            [real_vals, fake_vals],
            showfliers=False,
            patch_artist=True,
            widths=0.45,
        )
        ax.set_xticks([1, 2], ["Real Human", "AI Avatar"])
        for patch, color in zip(bp["boxes"], ["#059669", "#dc2626"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        for idx, (vals, color) in enumerate([(real_vals, "#059669"), (fake_vals, "#dc2626")], 1):
            jitter = np.linspace(-0.08, 0.08, len(vals)) if vals else []
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=16, alpha=0.75, color=color)
        ax.set_title(title)
    fig.suptitle("Temporal Trajectory Separation: Real Speakers vs. AI Digital Twins", y=1.02)
    return _save(fig, out_path)


def generate_all_plots(
    results_dir: str | Path, output_dir: Optional[str | Path] = None
) -> List[Path]:
    _style()
    root = Path(results_dir)
    out = Path(output_dir) if output_dir else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(root / "clip_level_results.csv")
    oof_path = root / "fusion_oof_predictions.csv"
    oof = pd.read_csv(oof_path) if oof_path.exists() else None
    frame, scores = aligned_scores(clips, oof)
    if "speaker_id" in frame:
        summary = speaker_summary(frame, scores)
        summary.to_csv(out / "speaker_statistics.csv")
    else:
        summary = pd.read_csv(root / "benchmark_summary.csv").set_index("Model")
    table = generator_auc(frame, scores)
    table.to_csv(out / "generator_auc.csv")
    figs = [
        plot_roc_curves(frame, scores, out / "fig1_roc_curves.png"),
        plot_model_comparison(summary, out / "fig2_model_comparison.png"),
        plot_generator_breakdown(
            table, frame.label.eq("real").sum(), out / "fig3_generator_breakdown.png"
        ),
    ]
    features = root / "temporal_features.json"
    if features.exists():
        figs.append(
            plot_temporal_distributions(clips, features, out / "fig4_temporal_distributions.png")
        )
    return figs
