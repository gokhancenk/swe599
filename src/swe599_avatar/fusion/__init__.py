"""Avatar Forensics Fusion with Speaker-Disjoint GroupKFold CV (FR-4)."""

from swe599_avatar.fusion.pipeline import (
    D3_SCALAR_KEYS,
    FFT_FEATURE_NAMES,
    FusionDataset,
    build_fusion_dataset,
    extract_frequency_features,
    make_classifier,
    run_fusion_benchmark,
    run_speaker_disjoint_cv,
)

__all__ = [
    "D3_SCALAR_KEYS", "FFT_FEATURE_NAMES", "FusionDataset", "build_fusion_dataset",
    "extract_frequency_features", "make_classifier", "run_fusion_benchmark",
    "run_speaker_disjoint_cv",
]
