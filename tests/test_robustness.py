"""CPU unit tests for H.264 CRF and downscale robustness evaluation (FR-5)."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from swe599_avatar.detectors.base import BaseDetector, DetectorResult
from swe599_avatar.evaluation.robustness import evaluate_robustness, perturb_frames
from swe599_avatar.preprocessing.face_crop import ClipCrops, save_clip_cache


class _IntensityDetector(BaseDetector):
    name, family, input_stream = "DummyMean", "Test", "32"

    def load(self) -> None:
        pass

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        score = float(frames.mean() / 255.0)
        return DetectorResult(self.name, self.family, score, score, 0.001)


def test_perturb_frames_downscale_crf_and_invalid():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, size=(4, 32, 32, 3), dtype=np.uint8)
    assert np.array_equal(perturb_frames(frames, "clean"), frames)
    for preset in ("downscale_2x", "downscale_3x"):
        out = perturb_frames(frames, preset)
        assert out.shape == frames.shape and out.dtype == np.uint8
    if shutil.which("ffmpeg"):
        out_crf = perturb_frames(frames, "crf32")
        assert out_crf.shape == frames.shape and out_crf.dtype == np.uint8
    with pytest.raises(ValueError, match="Unsupported perturbation"):
        perturb_frames(frames, "unknown_mode")


def test_evaluate_robustness_exports_summary_csv(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url\n"
        "c1,S01,A,real,Authentic,full,0,8,https://youtu.be/aaaaaaaaaaa\n"
        "c2,S01,A,fake,HeyGen Avatar V,full,0,8,https://youtu.be/bbbbbbbbbbb\n"
        "c3,S02,B,real,Authentic,full,0,8,https://youtu.be/ccccccccccc\n"
        "c4,S02,B,fake,Synthesia,full,0,8,https://youtu.be/ddddddddddd\n",
        encoding="utf-8",
    )
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    for cid, val in [("c1", 40), ("c2", 210), ("c3", 60), ("c4", 200)]:
        arr = np.full((4, 24, 24, 3), val, dtype=np.uint8)
        save_clip_cache(crops_dir / f"{cid}.npz", ClipCrops(arr[:2], arr, arr, 4, 4, 30))

    out_dir = tmp_path / "outputs"
    rob = evaluate_robustness(
        manifest_path=manifest, data_dir=tmp_path,
        perturbations=("clean", "downscale_2x", "downscale_3x"),
        output_dir=out_dir, detectors=[_IntensityDetector()],
    )
    assert len(rob) == 3 and (rob["ROC_AUC"] == 1.0).all()
    assert (out_dir / "robustness_summary.csv").exists()
