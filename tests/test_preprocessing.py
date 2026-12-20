"""CPU unit tests for MTCNN geometry helpers, NPZ caching, and verification grid."""

from pathlib import Path

import numpy as np
import pytest

from swe599_avatar.preprocessing.face_crop import (
    ClipCrops,
    crop_and_resize_face,
    expand_and_clip_box,
    load_clip_cache,
    preprocess_manifest,
    sample_stream_indices,
    select_primary_face_box,
    stabilize_median_box,
)


def test_face_box_selection_expansion_and_stabilization():
    boxes = [[10, 10, 50, 50], [100, 100, 200, 200], [5, 5, 300, 300]]
    got = select_primary_face_box(boxes, [0.996, 0.994, 0.70], 0.005)
    assert got == (100.0, 100.0, 200.0, 200.0)
    assert select_primary_face_box(None, None) is None
    assert expand_and_clip_box((10.0, 10.0, 110.0, 110.0), 120, 120, 0.25) == (0, 0, 120, 120)
    med = stabilize_median_box([(10, 20, 50, 60), None, (14, 24, 54, 64), (12, 22, 52, 62)])
    assert med == (12.0, 22.0, 52.0, 62.0)


def test_stream_index_sampling_and_crop_output():
    plans = sample_stream_indices(total_frames=100, num_2d=8, num_16=16, num_32=32)
    assert len(plans["2d"]) == 8 and plans["2d"][0] == 0 and plans["2d"][-1] == 99
    assert len(plans["16"]) == 16 and len(plans["32"]) == 32
    assert plans["32"][-1] - plans["32"][0] == 31
    with pytest.raises(ValueError):
        sample_stream_indices(0)

    rgb = np.full((300, 400, 3), 128, dtype=np.uint8)
    assert crop_and_resize_face(rgb, (50.0, 40.0, 150.0, 140.0), 224).shape == (224, 224, 3)
    assert crop_and_resize_face(rgb, None, 224).shape == (224, 224, 3)


def test_preprocess_manifest_caches_npz_and_writes_grid(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url\n"
        "c01,S01,A,fake,HeyGen,full,0,10,https://youtu.be/abc\n"
        "c02,S01,A,real,Authentic,full,0,10,https://youtu.be/def\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "drive"
    for rel in ("clips/fake/c01.mp4", "clips/real/c02.mp4"):
        p = data_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    calls = []

    def mock_extractor(path: Path) -> ClipCrops:
        calls.append(path.name)
        return ClipCrops(
            np.zeros((8, 64, 64, 3), np.uint8),
            np.zeros((16, 64, 64, 3), np.uint8),
            np.zeros((32, 64, 64, 3), np.uint8),
            8, 8, 120,
        )

    rep1 = preprocess_manifest(manifest, data_dir, extractor=mock_extractor)
    assert rep1.processed == 2 and rep1.skipped == 0 and rep1.failed == []
    assert (data_dir / "crops" / "mtcnn_verification_grid.png").exists()
    assert load_clip_cache(data_dir / "crops" / "c01.npz").frames_32.shape == (32, 64, 64, 3)

    calls.clear()
    rep2 = preprocess_manifest(manifest, data_dir, extractor=mock_extractor)
    assert rep2.processed == 0 and rep2.skipped == 2 and calls == []
    assert (data_dir / "crops/temporal_32_grid.png").exists()
    (data_dir / "clips/fake/c01.mp4").write_bytes(b"new video")
    rep3 = preprocess_manifest(manifest, data_dir, extractor=mock_extractor)
    assert rep3.processed == 1 and calls == ["c01.mp4"]
    manifest.write_text(manifest.read_text().replace("Authentic,full", "Authentic,left"))
    rep4 = preprocess_manifest(manifest, data_dir, extractor=mock_extractor)
    assert rep4.processed == 1 and calls[-1] == "c02.mp4"
