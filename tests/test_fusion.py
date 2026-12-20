"""CPU unit tests for Avatar Forensics Fusion and speaker-disjoint GroupKFold CV (FR-4)."""

import json
from pathlib import Path

import numpy as np
import pytest

from swe599_avatar.cli import main as cli_main
from swe599_avatar.detectors import compute_d3_features, compute_restrav_features
from swe599_avatar.fusion import (
    build_fusion_dataset,
    extract_frequency_features,
    run_fusion_benchmark,
    run_speaker_disjoint_cv,
)
from swe599_avatar.preprocessing.face_crop import ClipCrops, save_clip_cache


def test_extract_frequency_features_separates_smooth_and_highfreq():
    smooth = np.full((6, 32, 32, 3), 120, dtype=np.uint8)
    yy, xx = np.indices((32, 32))
    checker = (((yy + xx) % 2) * 200).astype(np.uint8)
    noisy = np.stack([np.repeat(checker[..., None], 3, axis=-1)] * 6, axis=0)

    f_smooth, f_noisy = extract_frequency_features(smooth), extract_frequency_features(noisy)
    assert f_smooth.shape == (5,) and np.all(np.isfinite(f_smooth))
    assert f_noisy[0] > f_smooth[0]
    with pytest.raises(ValueError):
        extract_frequency_features(np.zeros((1, 32, 32, 3), dtype=np.uint8))


def test_speaker_disjoint_cv_prevents_leakage_and_validates_inputs():
    rng = np.random.default_rng(7)
    groups = np.repeat([f"S0{i}" for i in range(1, 7)], 2)
    y = np.tile([0, 1], 6)
    X = rng.normal(loc=y[:, None] * 2.5, scale=0.4, size=(12, 4))

    for clf in ("logreg", "mlp", "rf"):
        probs, folds = run_speaker_disjoint_cv(X, y, groups, n_splits=5, classifier=clf)
        assert probs.shape == (12,) and np.all((probs >= 0.0) & (probs <= 1.0))
        for spk in np.unique(groups):
            assert len(set(folds[groups == spk])) == 1
        assert probs[y == 1].mean() > probs[y == 0].mean() + 0.4

    for bad in (
        {"groups": np.repeat(["S01"], 12)},
        {"y": np.zeros(12, dtype=int)},
        {"n_splits": 1},
        {"classifier": "unknown"},
        {"X": np.where(np.arange(48).reshape(12, 4) == 0, np.nan, X)},
    ):
        with pytest.raises(ValueError):
            run_speaker_disjoint_cv(**{**dict(X=X, y=y, groups=groups, n_splits=3), **bad})


def test_fusion_benchmark_and_cli_export_ablations_and_polarities(tmp_path: Path):
    rng = np.random.default_rng(42)
    hdr = "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url"
    rows, diag, data_dir = [hdr], {"D3_ICCV25": {}, "ReStraV_NeurIPS25": {}}, tmp_path / "drive"

    for spk_i in range(1, 7):
        for lbl, jitter in (("real", 0.05), ("fake", 0.90)):
            cid, gen = f"c{spk_i}_{lbl}", ("Authentic" if lbl == "real" else "HeyGen")
            rows.append(f"{cid},S0{spk_i},Spk{spk_i},{lbl},{gen},full,0,10,https://youtu.be/{cid}")
            base = np.hstack([np.arange(16, dtype=np.float64)[:, None], np.zeros((16, 7))])
            emb = base + rng.normal(0.0, jitter, size=base.shape)
            diag["D3_ICCV25"][cid] = compute_d3_features(emb)
            diag["ReStraV_NeurIPS25"][cid] = compute_restrav_features(emb)
            frames = rng.integers(0, 255, size=(8, 16, 16, 3), dtype=np.uint8)
            crops = ClipCrops(frames, np.repeat(frames, 2, 0), np.repeat(frames, 4, 0), 8, 8, 100)
            save_clip_cache(data_dir / "crops" / f"{cid}.npz", crops)

    manifest, out_dir = tmp_path / "manifest.csv", data_dir / "outputs"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_file = out_dir / "temporal_features.json"
    feat_file.write_text(json.dumps(diag), encoding="utf-8")
    clip_rows = [
        f"c{i}_{lbl},{0.15 if lbl == 'real' else 0.85}"
        for i in range(1, 7) for lbl in ("real", "fake")
    ]
    (out_dir / "clip_level_results.csv").write_text(
        "clip_id,Effort_FFPP_ICML25_Raw\n" + "\n".join(clip_rows) + "\n", encoding="utf-8"
    )

    summary, oof = run_fusion_benchmark(manifest, data_dir, n_splits=5, classifier="logreg")
    models = set(summary["Model"])
    assert {"D3_ZeroShot_t2v", "D3_ZeroShot_avatar", "ReStraV_ZeroShot"}.issubset(models)
    assert {
        "Fusion_Temporal_CV_logreg",
        "Fusion_SpatioTemporal_2D_CV_logreg",
        "Fusion_SpatioTemporal_7D_CV_logreg",
        "Fusion_Full_FFT_CV_logreg",
    }.issubset(models)
    auc_map = dict(zip(summary["Model"], summary["ROC_AUC"]))
    assert auc_map["D3_ZeroShot_avatar"] > auc_map["D3_ZeroShot_t2v"]
    assert len(oof) == 12 and (out_dir / "fusion_summary.csv").exists()
    assert (out_dir / "fusion_oof_predictions.csv").exists()
    rc = cli_main(["fuse", "--manifest", str(manifest), "--data-dir", str(data_dir), "--no-fft"])
    assert rc == 0

    bad_json = tmp_path / "empty.json"
    bad_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        build_fusion_dataset(manifest, bad_json)


def test_rf_balances_loss_after_uniform_bootstrap():
    from swe599_avatar.fusion import make_classifier

    X = np.ones((10, 2))
    y = np.array([0] * 8 + [1] * 2)
    model = make_classifier("rf", random_state=42).fit(X, y)
    # A constant feature gives one leaf. Its probability uses the weighted draw counts.
    expected = []
    for seed in np.random.RandomState(42).randint(2**31 - 1, size=100):
        positives = y[np.random.RandomState(seed).randint(10, size=10)].sum()
        expected.append(4 * positives / (10 + 3 * positives))
    assert model.predict_proba(X[:1])[0, 1] == pytest.approx(np.mean(expected))


def test_recorded_folds_replay_and_reject_leakage():
    groups = np.repeat(["a", "b", "c"], 2)
    labels = np.tile([0, 1], 3)
    folds = np.repeat([2, 0, 1], 2)
    args = (labels[:, None], labels, groups)
    _, replay = run_speaker_disjoint_cv(*args, n_splits=3, recorded_folds=folds)
    np.testing.assert_array_equal(replay, folds)
    with pytest.raises(ValueError, match="fold IDs"):
        run_speaker_disjoint_cv(*args, n_splits=3, recorded_folds=folds - 1)
    with pytest.raises(RuntimeError, match="leakage"):
        run_speaker_disjoint_cv(*args, n_splits=3, recorded_folds=np.tile([0, 1, 2], 2))
