"""CPU unit tests for the manifest-driven video ingestion pipeline."""

from pathlib import Path
from typing import List, Sequence

import pytest

from swe599_avatar.cli import main
from swe599_avatar.ingestion import (
    build_ffmpeg_trim_command,
    extract_video_id,
    ingest_manifest,
    roi_crop_filter,
)


def _write_sample_manifest(path: Path) -> Path:
    path.write_text(
        "clip_id,speaker_id,speaker_name,label,generator,roi_crop,start_sec,end_sec,youtube_url\n"
        "c01,S01,Alice,fake,HeyGen,full,0,10,https://www.youtube.com/watch?v=abc123XYZ\n"
        "c02,S01,Alice,real,Authentic,left,12,20,https://www.youtube.com/watch?v=abc123XYZ\n"
        "c03,S02,Bob,fake,Synthesia,right,2,8,https://www.youtube.com/shorts/short99\n",
        encoding="utf-8",
    )
    return path


def test_extract_video_id_variants():
    assert extract_video_id("https://www.youtube.com/watch?v=lw3FyzZ-UNY") == "lw3FyzZ-UNY"
    assert extract_video_id("https://www.youtube.com/shorts/Fgah52tmGaI") == "Fgah52tmGaI"
    assert extract_video_id("https://youtu.be/XQbhuYlYSsg?t=10") == "XQbhuYlYSsg"
    assert len(extract_video_id("https://example.com/custom/video.mp4")) == 12


def test_roi_crop_filter_and_ffmpeg_cmd(tmp_path: Path):
    assert "min(1280" in (roi_crop_filter("full") or "")
    assert "crop=iw/2:ih:iw/2:0" in (roi_crop_filter("right") or "")
    with pytest.raises(ValueError, match="Unsupported roi_crop"):
        roi_crop_filter("diagonal")

    cmd = build_ffmpeg_trim_command(
        raw_path=tmp_path / "raw.mp4",
        clip_path=tmp_path / "clip.mp4",
        start_sec=1.5,
        end_sec=9.0,
        roi_crop="bottom",
    )
    assert "-an" in cmd and "-t" in cmd and cmd[cmd.index("-t") + 1] == "7.500"
    assert "-vf" in cmd and "crop=iw:ih/2:0:ih/2" in cmd[cmd.index("-vf") + 1]


def test_ingest_manifest_deduplicates_and_is_idempotent(tmp_path: Path):
    manifest = _write_sample_manifest(tmp_path / "manifest.csv")
    data_dir = tmp_path / "drive"
    executed: List[List[str]] = []

    def fake_runner(cmd: Sequence[str]) -> None:
        executed.append(list(cmd))
        out_path = Path(cmd[-2] if cmd[0] != "ffmpeg" else cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"mp4-stub")

    first = ingest_manifest(manifest, data_dir, runner=fake_runner)
    assert first.downloaded == 2  # 2 unique YouTube URLs for 3 clips
    assert first.trimmed == 3
    assert first.failed == []
    assert (data_dir / "clips" / "fake" / "c01.mp4").exists()
    assert (data_dir / "clips" / "real" / "c02.mp4").exists()

    executed.clear()
    second = ingest_manifest(manifest, data_dir, runner=fake_runner)
    assert second.downloaded == 0
    assert second.trimmed == 0
    assert second.skipped_raw == 2
    assert second.skipped_clips == 3
    assert executed == []


def test_cli_ingest_dry_run_and_clip_filter(tmp_path: Path, capsys):
    manifest = _write_sample_manifest(tmp_path / "manifest.csv")
    code = main(
        [
            "ingest",
            "--manifest",
            str(manifest),
            "--data-dir",
            str(tmp_path / "drive"),
            "--clips",
            "c01,c03",
            "--dry-run",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
    assert "downloaded=2, trimmed=2" in out


def test_fractional_roi_and_no_raw_download(tmp_path):
    manifest = _write_sample_manifest(tmp_path / "manifest.csv")
    manifest.write_text(manifest.read_text().replace("full", "box:0.3:0:0.75:0.8"))
    assert "crop=iw*0.450" in roi_crop_filter("box:0.3:0:0.75:0.8")
    for invalid in ("box:1:0:0:1", "box:0:0:1:2", "box:nan:0:1:1", "box:1"):
        with pytest.raises(ValueError):
            roi_crop_filter(invalid)
    out = tmp_path / "clips/fake/c01.mp4"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"cached")
    rep = ingest_manifest(manifest, tmp_path, ["c01"], dry_run=True)
    assert rep.skipped_clips == 0 and rep.downloaded == 1
    manifest.write_text(manifest.read_text().replace("box:0.3:0:0.75:0.8", "full"))
    rep = ingest_manifest(manifest, tmp_path, ["c01"], dry_run=True)
    assert rep.skipped_clips == 1 and rep.downloaded == 0


def test_bundle_roundtrip_and_reject_changed_manifest(tmp_path):
    from swe599_avatar.bundle import bundle

    manifest = _write_sample_manifest(tmp_path / "manifest.csv")
    archive = tmp_path / "clips.zip"
    for path in ("fake/c01", "real/c02", "fake/c03"):
        dest = tmp_path / f"clips/{path}.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"video")
    bundle(manifest, tmp_path, archive, pack=True)
    bundle(manifest, tmp_path / "restore", archive)
    assert (tmp_path / "restore/clips/real/c02.mp4").read_bytes() == b"video"
    manifest.write_text(manifest.read_text().replace("full", "left"))
    with pytest.raises(ValueError, match="manifest"):
        bundle(manifest, tmp_path / "restore", archive)
