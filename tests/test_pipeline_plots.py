"""CPU unit tests for 4-figure plotting and one-command run-all orchestration."""

import json
from pathlib import Path

import pandas as pd

from swe599_avatar.cli import build_parser, main
from swe599_avatar.evaluation.plots import generate_all_plots
from swe599_avatar.pipeline import run_full_pipeline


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
        {"clip_id": "c1", "label": "real", "Fusion_Temporal_CV_logreg_Prob": 0.15},
        {"clip_id": "c2", "label": "fake", "Fusion_Temporal_CV_logreg_Prob": 0.92},
        {"clip_id": "c3", "label": "real", "Fusion_Temporal_CV_logreg_Prob": 0.25},
        {"clip_id": "c4", "label": "fake", "Fusion_Temporal_CV_logreg_Prob": 0.88},
    ]).to_csv(out_dir / "fusion_oof_predictions.csv", index=False)
    (out_dir / "temporal_features.json").write_text(json.dumps({
        "D3_ICCV25": {"c1": {"volatility": 0.4}, "c2": {"volatility": 0.9},
                      "c3": {"volatility": 0.5}, "c4": {"volatility": 0.8}},
        "ReStraV_NeurIPS25": {"c1": {"mean_curvature_deg": 89.0},
                              "c2": {"mean_curvature_deg": 93.0},
                              "c3": {"mean_curvature_deg": 90.0},
                              "c4": {"mean_curvature_deg": 92.5}},
    }), encoding="utf-8")


def test_generate_4_plots_and_cli(tmp_path: Path):
    _seed_outputs(tmp_path)
    figs = generate_all_plots(tmp_path)
    assert len(figs) == 4
    assert all(p.with_suffix(".pdf").exists() for p in figs)
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs)
    out2 = tmp_path / "cli_figs"
    assert main(["plot", "--results-dir", str(tmp_path), "--output-dir", str(out2)]) == 0
    assert len(list(out2.glob("*.png"))) == 4


def test_run_full_pipeline_merges_classifiers_and_respects_skips(tmp_path: Path):
    calls = []

    def fake_fuse(**kw):
        clf = kw["classifier"]
        calls.append(f"fuse:{clf}")
        s = pd.DataFrame([{"Model": f"Fusion_Temporal_CV_{clf}", "ROC_AUC": 0.85, "F1@0.50": 0.8}])
        oof = pd.DataFrame({"clip_id": ["c1", "c2"], "label": ["real", "fake"],
                            f"Fusion_Temporal_CV_{clf}_Prob": [0.1, 0.9]})
        return s, oof

    res = run_full_pipeline(
        manifest_path=tmp_path / "m.csv", data_dir=tmp_path, output_dir=tmp_path / "out",
        classifiers=("logreg", "mlp"), skip_ingest=True, skip_preprocess=True,
        stages={
            "evaluate": lambda **kw: (calls.append("eval") or pd.DataFrame(), pd.DataFrame()),
            "fuse": fake_fuse,
            "plot": lambda **kw: calls.append("plot") or [],
        },
    )
    assert res["executed"] == ["evaluate", "fuse", "plot"]
    assert calls == ["eval", "fuse:logreg", "fuse:mlp", "plot"]
    merged = pd.read_csv(tmp_path / "out" / "fusion_summary.csv")
    assert set(merged["Model"]) == {"Fusion_Temporal_CV_logreg", "Fusion_Temporal_CV_mlp"}
    args = build_parser().parse_args(["run-all", "--data-dir", str(tmp_path), "--skip-ingest"])
    assert args.command == "run-all" and args.skip_ingest is True


def test_pipeline_stops_on_failed_stage(tmp_path):
    from types import SimpleNamespace

    import pytest

    for stage in ("ingest", "preprocess"):
        with pytest.raises(RuntimeError, match="missing"):
            run_full_pipeline(
                tmp_path / "manifest.csv", tmp_path, skip_ingest=stage == "preprocess",
                stages={stage: lambda **kw: SimpleNamespace(failed=["missing"])},
            )


def test_paired_statistics_and_alignment(tmp_path):
    import pytest

    from swe599_avatar.evaluation.statistics import (
        D3,
        aligned_scores,
        generator_auc,
        speaker_summary,
    )

    _seed_outputs(tmp_path)
    clips = pd.read_csv(tmp_path / "clip_level_results.csv")
    clips["speaker_id"] = ["a", "a", "b", "b"]
    clips[D3 + "_Raw"] = clips.D3_ZeroShot_avatar_Raw
    oof = pd.read_csv(tmp_path / "fusion_oof_predictions.csv").iloc[::-1]
    oof["fold"] = [1, 1, 0, 0]
    frame, scores = aligned_scores(clips, oof)
    stats = speaker_summary(frame, scores, repeats=100)
    assert stats.paired_wins.eq(2).all() and stats.CI_low.eq(1).all()
    assert stats.delta_vs_D3.eq(0).all()
    assert generator_auc(frame, scores).eq(1).all().all()
    oof.loc[0, "fold"] = 1
    with pytest.raises(ValueError, match="speaker folds"):
        aligned_scores(clips, oof)
