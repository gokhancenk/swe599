"""CPU unit tests for 2025 SOTA temporal detectors: D3 (ICCV'25) & ReStraV (NeurIPS'25)."""

import numpy as np
import pytest

from swe599_avatar.detectors import (
    D3Detector,
    ReStraVDetector,
    compute_d3_features,
    compute_restrav_features,
)


def test_d3_distinguishes_overly_smooth_from_volatile_trajectories():
    # Constant-velocity linear trajectory => zero second-order acceleration => volatility == 0
    t = np.arange(16, dtype=np.float64)[:, None]
    smooth = np.hstack([t, np.zeros((16, 7))])
    smooth_feats = compute_d3_features(smooth)
    assert smooth_feats["volatility"] == pytest.approx(0.0, abs=1e-9)
    assert len(smooth_feats["second_order_series"]) == 14

    # Irregular natural motion => high second-order volatility
    rng = np.random.default_rng(42)
    volatile = smooth + rng.normal(0.0, 0.8, size=smooth.shape)
    vol_feats = compute_d3_features(volatile)
    assert vol_feats["volatility"] > 0.3

    det_smooth = D3Detector(encoder_fn=lambda _: smooth).predict_clip(np.zeros((16, 8, 8, 3)))
    det_vol = D3Detector(encoder_fn=lambda _: volatile).predict_clip(np.zeros((16, 8, 8, 3)))
    assert det_smooth.raw_score > det_vol.raw_score
    assert det_smooth.fake_prob > det_vol.fake_prob
    assert det_smooth.family == "2025_SOTA"

    # Avatar polarity inverts scoring: higher latent jitter => higher fake score
    dummy = np.zeros((16, 8, 8, 3))
    av_s = D3Detector(encoder_fn=lambda _: smooth, polarity="avatar").predict_clip(dummy)
    av_v = D3Detector(encoder_fn=lambda _: volatile, polarity="avatar").predict_clip(dummy)
    assert av_v.raw_score > av_s.raw_score and av_v.fake_prob > av_s.fake_prob
    assert av_v.model_name == "D3_Avatar_ICCV25"
    with pytest.raises(ValueError):
        D3Detector(polarity="invalid")


def test_restrav_straight_vs_zigzag_curvature_and_21d_descriptor():
    # Perfectly straight latent trajectory => 0 deg turning angles, straightness ~ 1.0
    t = np.arange(12, dtype=np.float64)[:, None]
    straight = np.hstack([t, np.zeros((12, 3))])
    f_straight = compute_restrav_features(straight)
    assert f_straight["mean_curvature_deg"] == pytest.approx(0.0, abs=1e-6)
    assert f_straight["straightness_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert len(f_straight["features_21d"]) == 21
    assert np.all(np.isfinite(f_straight["features_21d"]))

    # Alternating orthogonal zigzag => 90 deg turning angles
    zigzag = np.zeros((12, 2), dtype=np.float64)
    for i in range(1, 12):
        zigzag[i] = zigzag[i - 1] + (np.array([1.0, 0.0]) if i % 2 == 1 else np.array([0.0, 1.0]))
    f_zig = compute_restrav_features(zigzag)
    assert f_zig["mean_curvature_deg"] == pytest.approx(90.0, abs=1e-5)

    res_s = ReStraVDetector(encoder_fn=lambda _: straight).predict_clip(np.zeros((12, 8, 8, 3)))
    res_z = ReStraVDetector(encoder_fn=lambda _: zigzag).predict_clip(np.zeros((12, 8, 8, 3)))
    assert res_z.raw_score > res_s.raw_score
    assert res_z.fake_prob > res_s.fake_prob


def test_temporal_detectors_handle_short_and_static_edge_cases():
    with pytest.raises(ValueError):
        compute_d3_features(np.zeros((2, 8)))
    with pytest.raises(ValueError):
        compute_restrav_features(np.zeros((2, 8)))

    # Identical static frames must never produce NaNs
    static = np.ones((5, 8), dtype=np.float64)
    f_r = compute_restrav_features(static)
    f_d = compute_d3_features(static)
    assert len(f_r["features_21d"]) == 21
    assert np.all(np.isfinite(f_r["features_21d"]))
    assert np.isfinite(f_d["volatility"])
