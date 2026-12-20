"""Manifest loading and validation for the identity-matched AI avatar dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

REQUIRED_COLUMNS = (
    "clip_id",
    "speaker_id",
    "speaker_name",
    "label",
    "generator",
    "roi_crop",
    "start_sec",
    "end_sec",
    "youtube_url",
)
VALID_LABELS = {"real", "fake"}
VALID_ROIS = {"full", "left", "right", "top", "bottom"}


def parse_roi_box(value: str) -> tuple[float, float, float, float]:
    """Parse normalized left, top, right and bottom bounds."""
    try:
        prefix, *parts = value.split(":")
        x0, y0, x1, y1 = map(float, parts)
        if prefix == "box" and 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1:
            return x0, y0, x1, y1
    except ValueError:
        pass
    raise ValueError(f"Invalid roi_crop: {value}")


@dataclass(frozen=True)
class ManifestSummary:
    total_clips: int
    real_clips: int
    fake_clips: int
    unique_speakers: int
    paired_speakers: int
    generators: Dict[str, int]


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load and validate a clip manifest CSV."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    if df["clip_id"].duplicated().any():
        dups = df.loc[df["clip_id"].duplicated(), "clip_id"].tolist()
        raise ValueError(f"Duplicate clip_id values found: {dups}")

    bad_labels = set(df["label"].astype(str).str.lower()) - VALID_LABELS
    if bad_labels:
        raise ValueError(f"Invalid label values: {sorted(bad_labels)}")

    bad_rois = set(df["roi_crop"].astype(str).str.lower()) - VALID_ROIS
    for roi in bad_rois:
        parse_roi_box(roi)

    if (df["end_sec"] <= df["start_sec"]).any():
        bad_ids = df.loc[df["end_sec"] <= df["start_sec"], "clip_id"].tolist()
        raise ValueError(f"Clips with end_sec <= start_sec: {bad_ids}")

    df = df.copy()
    df["label"] = df["label"].astype(str).str.lower()
    df["roi_crop"] = df["roi_crop"].astype(str).str.lower()
    df["duration_sec"] = df["end_sec"] - df["start_sec"]
    return df


def summarize_manifest(df: pd.DataFrame) -> ManifestSummary:
    """Compute class, speaker pairing, and generator statistics."""
    real_clips = int((df["label"] == "real").sum())
    fake_clips = int((df["label"] == "fake").sum())
    speaker_labels = df.groupby("speaker_id")["label"].nunique()
    paired_speakers = int((speaker_labels >= 2).sum())
    gen_counts = df.loc[df["label"] == "fake", "generator"].value_counts().to_dict()
    return ManifestSummary(
        total_clips=len(df),
        real_clips=real_clips,
        fake_clips=fake_clips,
        unique_speakers=int(df["speaker_id"].nunique()),
        paired_speakers=paired_speakers,
        generators={str(k): int(v) for k, v in gen_counts.items()},
    )


def find_unpaired_speakers(df: pd.DataFrame) -> List[str]:
    """Return speaker_ids that do not have both real and fake clips."""
    counts = df.groupby("speaker_id")["label"].nunique()
    return sorted(counts[counts < 2].index.astype(str).tolist())
