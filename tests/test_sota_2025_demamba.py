"""CPU unit tests for DeMamba (GenVideo 2025) pure-PyTorch XCLIP + Mamba wrapper."""

from pathlib import Path

import numpy as np
import pytest

from swe599_avatar.detectors.demamba_genvideo25 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    DeMambaDetector,
    preprocess_demamba_clips,
    remap_demamba_state_dict,
    resolve_demamba_checkpoint,
)
from swe599_avatar.evaluation.benchmark import create_detector, expand_model_keys


def test_preprocess_demamba_clips_windowing_padding_and_normalization():
    # 16 frames -> 2 windows of 8 frames each: [0:8] and [8:16]
    frames16 = np.full((16, 224, 224, 3), 255, dtype=np.uint8)
    clips = preprocess_demamba_clips(frames16, max_windows=2)
    assert clips.shape == (2, 8, 3, 224, 224) and clips.dtype == np.float32
    expected = (255.0 - IMAGENET_MEAN) / IMAGENET_STD
    np.testing.assert_allclose(clips[0, 0, :, 0, 0], expected, atol=1e-5)

    # Short clip (< 8 frames) -> zero-padded to 1 window of 8 frames
    short = np.full((5, 224, 224, 3), 128, dtype=np.uint8)
    padded = preprocess_demamba_clips(short)
    assert padded.shape == (1, 8, 3, 224, 224)
    assert np.all(padded[0, 5:] == 0.0)

    with pytest.raises(ValueError):
        preprocess_demamba_clips(np.zeros((224, 224, 3), dtype=np.uint8))


def test_remap_demamba_state_dict_handles_dataparallel_and_transformers_v5():
    raw_v4 = {
        "model_state_dict": {
            "module.encoder.vision_model.embeddings.cls": 1,
            "module.fc1.weight": 2,
        }
    }
    # Transformers 5.x model keys drop .vision_model
    mapped_v5 = remap_demamba_state_dict(raw_v4, ["encoder.embeddings.cls", "fc1.weight"])
    assert set(mapped_v5) == {"encoder.embeddings.cls", "fc1.weight"}

    # Reverse direction: 5.x checkpoint into 4.x model keys
    raw_v5 = {"encoder.embeddings.cls": 1, "fc1.weight": 2}
    mapped_v4 = remap_demamba_state_dict(
        raw_v5, ["encoder.vision_model.embeddings.cls", "fc1.weight"]
    )
    assert set(mapped_v4) == {"encoder.vision_model.embeddings.cls", "fc1.weight"}


def test_demamba_detector_scoring_registry_and_missing_ckpt(tmp_path: Path):
    frames = np.zeros((16, 224, 224, 3), dtype=np.uint8)
    # 2 windows with logits [0.0, 2.0] -> probs [0.5, sigmoid(2.0)]
    det = DeMambaDetector(clip_scorer=lambda clips: np.array([0.0, 2.0][: len(clips)]))
    res = det.predict_clip(frames)
    assert res.model_name == "DeMamba_GenVideo25"
    assert res.family == "2025_SOTA" and det.input_stream == "16"
    expected_p = 0.5 * (0.5 + 1.0 / (1.0 + np.exp(-2.0)))
    assert res.fake_prob == pytest.approx(expected_p, abs=1e-5)
    assert res.raw_score == pytest.approx(1.0, abs=1e-6)
    assert res.diagnostics["num_windows"] == 2

    assert create_detector("demamba").name == "DeMamba_GenVideo25"
    assert "demamba" in expand_model_keys(["sota2025_all"])

    with pytest.raises(FileNotFoundError):
        resolve_demamba_checkpoint(checkpoint_path=tmp_path / "missing.pth")
