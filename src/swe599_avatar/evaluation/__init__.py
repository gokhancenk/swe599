"""Evaluation benchmark orchestration and metric computation."""

from swe599_avatar.evaluation.benchmark import (
    compute_binary_metrics,
    create_detector,
    evaluate_manifest,
    expand_model_keys,
)
from swe599_avatar.evaluation.plots import generate_all_plots
from swe599_avatar.evaluation.robustness import evaluate_robustness, perturb_frames

__all__ = [
    "compute_binary_metrics",
    "create_detector",
    "evaluate_manifest",
    "evaluate_robustness",
    "expand_model_keys",
    "generate_all_plots",
    "perturb_frames",
]
