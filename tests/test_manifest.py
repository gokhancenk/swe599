"""Unit tests for dataset manifest validation and CLI statistics."""

from pathlib import Path

import pytest

from swe599_avatar.cli import main
from swe599_avatar.manifest import find_unpaired_speakers, load_manifest, summarize_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_MANIFEST = REPO_ROOT / "data" / "manifest.csv"


def test_pilot_manifest_loads_and_is_balanced():
    df = load_manifest(PILOT_MANIFEST)
    stats = summarize_manifest(df)
    assert stats.total_clips == 20
    assert stats.fake_clips == 11
    assert stats.real_clips == 9
    assert stats.unique_speakers == 7
    assert stats.paired_speakers == 7
    assert find_unpaired_speakers(df) == []


def test_manifest_rejects_duplicate_ids(tmp_path: Path):
    csv_path = tmp_path / "dup.csv"
    csv_path.write_text(
        "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url\n"
        "v01,S01,A,fake,HeyGen,full,0,10,https://example.com/1\n"
        "v01,S01,A,real,Authentic,full,0,10,https://example.com/2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate clip_id"):
        load_manifest(csv_path)


def test_manifest_rejects_bad_timestamps(tmp_path: Path):
    csv_path = tmp_path / "bad_ts.csv"
    csv_path.write_text(
        "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url\n"
        "v01,S01,A,fake,HeyGen,full,15,10,https://example.com/1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="end_sec <= start_sec"):
        load_manifest(csv_path)


def test_cli_manifest_stats_runs(capsys):
    code = main(["manifest-stats", "--manifest", str(PILOT_MANIFEST)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Clips: 20 total" in out
    assert "Speakers: 7 unique" in out
