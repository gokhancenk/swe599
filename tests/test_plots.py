"""CPU unit tests for 300 DPI publication figure generation (FR-6)."""

import json
from pathlib import Path

import pandas as pd

from swe599_avatar.cli import main
from swe599_avatar.evaluation.plots import generate_all_plots


def _seed_outputs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"Model": "D3_ZeroShot_avatar", "Family": "2025", "ROC_AUC": 0.85, "F1@0.50": 0.72},
        {"Model": "Effort_FFPP_ICML25", "Family": "2025", "ROC_AUC": 0.70, "F1@0.50": 0.60},
    ]).to_csv(out_dir / "benchmark_summary.csv", index=False)
    pd.DataFrame([
        {"Model": "Fusion_Temporal_CV_logreg", "ROC_AUC": 0.88, "F1@0.50": 0.82},
    ]).to_csv(out_dir / "fusion_summary.csv", index=False)
    pd.DataFrame([
        {"clip_id": "c1", "label": "real", "generator": "Authentic",
         "D3_ZeroShot_avatar_Prob": 0.2, "D3_ZeroShot_avatar_Raw": 0.4},
        {"clip_id": "c2", "label": "fake", "generator": "HeyGen Avatar V",
         "D3_ZeroShot_avatar_Prob": 0.9, "D3_ZeroShot_avatar_Raw": 0.9},
        {"clip_id": "c3", "label": "real", "generator": "Authentic",
         "D3_ZeroShot_avatar_Prob": 0.3, "D3_ZeroShot_avatar_Raw": 0.5},
        {"clip_id": "c4", "label": "fake", "generator": "Synthesia",
         "D3_ZeroShot_avatar_Prob": 0.85, "D3_ZeroShot_avatar_Raw": 0.85},
    ]).to_csv(out_dir / "clip_level_results.csv", index=False)
    pd.DataFrame([
        {"clip_id": "c1", "label": "real", "Fusion_Temporal_CV_logreg": 0.15},
        {"clip_id": "c2", "label": "fake", "Fusion_Temporal_CV_logreg": 0.92},
        {"clip_id": "c3", "label": "real", "Fusion_Temporal_CV_logreg": 0.25},
        {"clip_id": "c4", "label": "fake", "Fusion_Temporal_CV_logreg": 0.88},
    ]).to_csv(out_dir / "fusion_oof_predictions.csv", index=False)
    (out_dir / "temporal_features.json").write_text(json.dumps({
        "D3_ZeroShot": {"c1": {"volatility": 0.4}, "c2": {"volatility": 0.9},
                        "c3": {"volatility": 0.5}, "c4": {"volatility": 0.8}},
        "ReStraV_ZeroShot": {"c1": {"mean_angle": 89.0}, "c2": {"mean_angle": 93.0},
                             "c3": {"mean_angle": 90.0}, "c4": {"mean_angle": 92.5}},
    }), encoding="utf-8")
    pd.DataFrame([
        {"Perturbation": p, "Model": "D3_ZeroShot_avatar", "ROC_AUC": auc}
        for p, auc in [("clean", 0.85), ("crf23", 0.84), ("crf32", 0.81), ("crf40", 0.76),
                       ("downscale_2x", 0.82), ("downscale_3x", 0.75)]
    ]).to_csv(out_dir / "robustness_summary.csv", index=False)


def test_generate_all_plots_and_cli(tmp_path: Path):
    _seed_outputs(tmp_path)
    figs = generate_all_plots(tmp_path)
    assert len(figs) == 5
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs)
    out_dir2 = tmp_path / "cli_figs"
    assert main(["plot", "--results-dir", str(tmp_path), "--output-dir", str(out_dir2)]) == 0
    assert len(list(out_dir2.glob("*.png"))) == 5
