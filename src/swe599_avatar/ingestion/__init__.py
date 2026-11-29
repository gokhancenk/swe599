"""Video ingestion utilities for downloading and standardizing dataset clips."""

from swe599_avatar.ingestion.pipeline import (
    IngestionReport,
    build_ffmpeg_trim_command,
    build_ytdlp_command,
    extract_video_id,
    ingest_manifest,
    roi_crop_filter,
)

__all__ = [
    "IngestionReport",
    "build_ffmpeg_trim_command",
    "build_ytdlp_command",
    "extract_video_id",
    "ingest_manifest",
    "roi_crop_filter",
]
