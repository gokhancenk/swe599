"""Idempotent manifest-driven YouTube download and FFmpeg trim/ROI pipeline."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

from swe599_avatar.manifest import load_manifest, parse_roi_box

CommandRunner = Callable[[Sequence[str]], object]

_SCALE_CAP = (
    "scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))',"
    "scale=trunc(iw/2)*2:trunc(ih/2)*2"
)

_ROI_FILTERS = {
    "full": _SCALE_CAP,
    "left": f"crop=iw/2:ih:0:0,{_SCALE_CAP}",
    "right": f"crop=iw/2:ih:iw/2:0,{_SCALE_CAP}",
    "top": f"crop=iw:ih/2:0:0,{_SCALE_CAP}",
    "bottom": f"crop=iw:ih/2:0:ih/2,{_SCALE_CAP}",
}


@dataclass
class IngestionReport:
    downloaded: int = 0
    trimmed: int = 0
    skipped_raw: int = 0
    skipped_clips: int = 0
    failed: List[str] = field(default_factory=list)


def extract_video_id(url: str) -> str:
    """Derive a stable cache filename stem from a YouTube or generic video URL."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if "youtube.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return _sanitize_id(qs["v"][0])
        match = re.search(r"/(?:shorts|embed|live)/([A-Za-z0-9_-]+)", parsed.path)
        if match:
            return _sanitize_id(match.group(1))
    elif "youtu.be" in host:
        stem = parsed.path.strip("/").split("/")[0]
        if stem:
            return _sanitize_id(stem)
    return hashlib.sha1(url.strip().encode("utf-8")).hexdigest()[:12]


def _sanitize_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", raw_id)
    return cleaned or "video"


def roi_crop_filter(roi_crop: str) -> Optional[str]:
    """Return FFmpeg -vf crop expression for a validated ROI preset."""
    key = roi_crop.strip().lower()
    if key.startswith("box:"):
        x0, y0, x1, y1 = parse_roi_box(key)
        return f"crop=iw*{x1-x0:.10f}:ih*{y1-y0:.10f}:iw*{x0}:ih*{y0},{_SCALE_CAP}"
    if key not in _ROI_FILTERS:
        raise ValueError(f"Unsupported roi_crop preset: {roi_crop}")
    return _ROI_FILTERS[key]


def build_ytdlp_command(url: str, output_path: Path) -> List[str]:
    """Construct yt-dlp command capped at 1080p H.264/MP4 to avoid slow 4K AV1 decodes."""
    return [
        sys.executable,
        "-m",
        "yt_dlp",
        "--js-runtimes",
        "node",
        "-f",
        "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080][ext=mp4]/bv*[height<=1080]/bv*",
        "--merge-output-format",
        "mp4",
        "-o",
        str(output_path),
        url,
    ]


def build_ffmpeg_trim_command(
    raw_path: Path,
    clip_path: Path,
    start_sec: float,
    end_sec: float,
    roi_crop: str,
) -> List[str]:
    """Construct fast input-seeking FFmpeg command capped at 1280px visual-only H.264."""
    duration = max(0.1, float(end_sec) - float(start_sec))
    cmd: List[str] = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{float(start_sec):.3f}",
        "-i",
        str(raw_path),
        "-t",
        f"{duration:.3f}",
        "-an",
    ]
    vf = roi_crop_filter(roi_crop)
    if vf is not None:
        cmd.extend(["-vf", vf])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(clip_path),
        ]
    )
    return cmd


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), check=True, text=True)


def trim_key(row) -> str:
    return f"{row.youtube_url}|{row.roi_crop}|{float(row.start_sec)}|{float(row.end_sec)}"


def clip_is_current(path: Path, row) -> bool:
    if not path.is_file():
        return False
    marker = path.with_suffix(".trim")
    if marker.exists():
        return marker.read_text() == trim_key(row)
    # Legacy clips have no marker. None were cut with fractional boxes.
    return not row.roi_crop.startswith("box:")


def ingest_manifest(
    manifest_path: str | Path,
    data_dir: str | Path,
    clip_ids: Optional[Iterable[str]] = None,
    overwrite: bool = False,
    dry_run: bool = False,
    runner: Optional[CommandRunner] = None,
) -> IngestionReport:
    """Download unique source videos and trim standardized visual-only clips."""
    df = load_manifest(manifest_path)
    if clip_ids is not None:
        wanted = {cid.strip() for cid in clip_ids if cid.strip()}
        df = df[df["clip_id"].isin(wanted)].copy()

    root = Path(data_dir)
    raw_dir = root / "raw_videos"
    clips_dir = root / "clips"
    if not dry_run:
        raw_dir.mkdir(parents=True, exist_ok=True)
        (clips_dir / "real").mkdir(parents=True, exist_ok=True)
        (clips_dir / "fake").mkdir(parents=True, exist_ok=True)

    exec_cmd = runner or _default_runner
    report = IngestionReport()
    raw_paths: dict[str, Path] = {}

    if not overwrite:
        needed = [not clip_is_current(clips_dir / r.label / f"{r.clip_id}.mp4", r)
                  for r in df.itertuples()]
        report.skipped_clips = len(df) - sum(needed)
        pending = df.loc[needed]
        report.skipped_raw = df.youtube_url.nunique() - pending.youtube_url.nunique()
        df = pending
    for url in df["youtube_url"].drop_duplicates():
        vid = extract_video_id(str(url))
        raw_path = raw_dir / f"{vid}.mp4"
        raw_paths[str(url)] = raw_path
        if raw_path.exists() and not overwrite:
            report.skipped_raw += 1
            continue
        cmd = build_ytdlp_command(str(url), raw_path)
        if dry_run:
            report.downloaded += 1
            continue
        try:
            exec_cmd(cmd)
            report.downloaded += 1
        except Exception as exc:
            report.failed.append(f"download:{vid}:{exc}")

    total_clips = len(df)
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        clip_path = clips_dir / str(row.label) / f"{row.clip_id}.mp4"
        raw_path = raw_paths[str(row.youtube_url)]
        tmp_clip = clip_path.with_suffix(".tmp.mp4")
        cmd = build_ffmpeg_trim_command(
            raw_path=raw_path,
            clip_path=tmp_clip,
            start_sec=float(row.start_sec),
            end_sec=float(row.end_sec),
            roi_crop=str(row.roi_crop),
        )
        if dry_run:
            report.trimmed += 1
            continue
        if not raw_path.exists():
            report.failed.append(f"trim:{row.clip_id}:missing raw source {raw_path.name}")
            continue
        print(
            f"[{idx}/{total_clips}] Trimming {row.clip_id} "
            f"({row.start_sec}s->{row.end_sec}s, roi={row.roi_crop})...",
            flush=True,
        )
        try:
            exec_cmd(cmd)
            tmp_clip.replace(clip_path)
            clip_path.with_suffix(".trim").write_text(trim_key(row))
            report.trimmed += 1
        except Exception as exc:
            tmp_clip.unlink(missing_ok=True)
            report.failed.append(f"trim:{row.clip_id}:{exc}")

    return report
