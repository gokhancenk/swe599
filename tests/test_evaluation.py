"""CPU unit tests for legacy label resolution, binary metrics, and benchmark runner."""

import json
from pathlib import Path

import numpy as np
import pytest

from swe599_avatar.detectors import BaseDetector, DetectorResult
from swe599_avatar.detectors.legacy_hf import resolve_fake_indices
from swe599_avatar.evaluation import compute_binary_metrics, evaluate_manifest, expand_model_keys
from swe599_avatar.preprocessing.face_crop import ClipCrops, save_clip_cache


class _StubDetector(BaseDetector):
    name = "Stub_SOTA"
    family = "2025_SOTA"

    def predict_clip(self, frames: np.ndarray) -> DetectorResult:
        score = float(frames.mean() / 255.0)
        return DetectorResult(self.name, self.family, score, score, 0.01, {"mean": score})


def test_resolve_fake_indices_and_model_groups():
    assert resolve_fake_indices({0: "Fake", 1: "Real"}) == [0]
    assert resolve_fake_indices({"0": "real", "1": "Deepfake"}) == [1]
    assert resolve_fake_indices({0: "A", 1: "B"}) == [1]
    expanded = expand_model_keys(["sota2025", "d3", "legacy"])
    assert expanded[:2] == ["d3", "restrav"] and len(expanded) == 7
    assert len(expand_model_keys(["all"])) == 11


def test_compute_binary_metrics_perfect_separation():
    m = compute_binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["ROC_AUC"] == pytest.approx(1.0)
    assert m["Acc@0.50"] == 100.0 and m["F1@0.50"] == 1.0


def test_evaluate_manifest_exports_csv_and_diagnostics(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url\n"
        "c01,S01,A,real,Authentic,full,0,10,https://youtu.be/a\n"
        "c02,S01,A,fake,HeyGen,full,0,10,https://youtu.be/b\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "drive"
    for cid, val in (("c01", 30), ("c02", 220)):
        arr = np.full((8, 32, 32, 3), val, dtype=np.uint8)
        crops = ClipCrops(arr, np.repeat(arr, 2, axis=0), np.repeat(arr, 4, axis=0), 8, 8, 100)
        save_clip_cache(data_dir / "crops" / f"{cid}.npz", crops)

    summary, clip_df = evaluate_manifest(manifest, data_dir, detectors=[_StubDetector()])
    assert summary.loc[0, "ROC_AUC"] == pytest.approx(1.0)
    assert len(clip_df) == 2
    assert (data_dir / "outputs" / "benchmark_summary.csv").exists()
    diag = json.loads((data_dir / "outputs" / "temporal_features.json").read_text())
    assert "c02" in diag["Stub_SOTA"]

    (data_dir / "crops/c01.npz").unlink()
    with pytest.raises(FileNotFoundError, match="c01"):
        evaluate_manifest(manifest, data_dir, detectors=[_StubDetector()])
