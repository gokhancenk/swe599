"""CPU unit tests for Effort (ICML 2025 Oral) SVD orthogonal subspace detector."""

from pathlib import Path

import numpy as np
import pytest

from swe599_avatar.detectors.effort_icml25 import (
    CLIP_MEAN,
    CLIP_STD,
    EffortDetector,
    decompose_weight_svd,
    infer_svd_rank_from_state,
    normalize_effort_state_dict,
    preprocess_effort_frames,
    resolve_effort_checkpoint,
)
from swe599_avatar.evaluation.benchmark import create_detector, expand_model_keys


def test_effort_svd_decomposition_reconstructs_and_preserves_orthogonality():
    rng = np.random.default_rng(123)
    w = rng.normal(size=(16, 16))
    parts = decompose_weight_svd(w, rank=14)

    w_res = (parts["U_residual"] * parts["S_residual"]) @ parts["Vh_residual"]
    np.testing.assert_allclose(parts["weight_main"] + w_res, w, atol=1e-10)
    # Principal and residual subspaces must be mutually orthogonal
    np.testing.assert_allclose(parts["U_r"].T @ parts["U_residual"], 0.0, atol=1e-10)
    np.testing.assert_allclose(parts["Vh_r"] @ parts["Vh_residual"].T, 0.0, atol=1e-10)
    assert parts["S_residual"].shape == (2,)

    with pytest.raises(ValueError):
        decompose_weight_svd(w, rank=0)
    with pytest.raises(ValueError):
        decompose_weight_svd(w, rank=16)
    with pytest.raises(ValueError):
        decompose_weight_svd(np.ones(8), rank=2)


def test_effort_preprocessing_and_state_dict_helpers():
    frames = np.full((4, 224, 224, 3), 255, dtype=np.uint8)
    tensor = preprocess_effort_frames(frames)
    assert tensor.shape == (4, 3, 224, 224) and tensor.dtype == np.float32
    expected = (1.0 - CLIP_MEAN) / CLIP_STD
    np.testing.assert_allclose(tensor[0, :, 0, 0], expected, atol=1e-5)

    with pytest.raises(ValueError):
        preprocess_effort_frames(np.zeros((224, 224, 3), dtype=np.uint8))

    raw = {
        "state_dict": {
            "module.backbone.attn.q_proj.weight_main": np.zeros((1024, 1024)),
            "module.backbone.attn.q_proj.S_residual": np.zeros((4,)),
            "module.head.weight": np.zeros((2, 1024)),
        }
    }
    clean = normalize_effort_state_dict(raw)
    assert "head.weight" in clean
    assert infer_svd_rank_from_state(clean) == 1020


def test_effort_detector_scoring_registry_and_error_guards(tmp_path: Path):
    frames = np.zeros((8, 224, 224, 3), dtype=np.uint8)
    det = EffortDetector(
        variant="ffpp",
        frame_scorer=lambda x: np.linspace(0.2, 0.9, len(x)),
    )
    res = det.predict_clip(frames)
    assert res.model_name == "Effort_FFPP_ICML25"
    assert res.family == "2025_SOTA" and det.input_stream == "2d"
    assert res.fake_prob == pytest.approx(0.55, abs=1e-6)
    assert res.diagnostics["max_frame_prob"] == pytest.approx(0.9, abs=1e-6)
    assert len(res.diagnostics["per_frame_probs"]) == 8

    assert create_detector("effort").name == "Effort_FFPP_ICML25"
    assert create_detector("effort_genimage").name == "Effort_GenImage_ICML25"
    assert "effort" in expand_model_keys(["sota2025_all"])

    with pytest.raises(ValueError):
        EffortDetector(variant="invalid")
    with pytest.raises(FileNotFoundError):
        resolve_effort_checkpoint("ffpp", checkpoint_path=tmp_path / "missing.pth")
