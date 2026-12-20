"""Unified multi-model benchmark runner and binary metric calculation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from swe599_avatar.detectors import (
    BaseDetector,
    D3Detector,
    DeMambaDetector,
    EffortDetector,
    ReStraVDetector,
)
from swe599_avatar.detectors.legacy_hf import LEGACY_SPECS, LegacyHFDetector
from swe599_avatar.manifest import load_manifest
from swe599_avatar.preprocessing.face_crop import (
    ClipCrops,
    PreprocessConfig,
    crop_fingerprint,
    load_clip_cache,
)

FINAL_MODELS = ["d3", "d3_avatar", "restrav", "effort_ffpp", "effort_genimage", "demamba"]
MODEL_GROUPS: Dict[str, List[str]] = {
    "sota2025": ["d3", "restrav"],
    "sota2025_all": ["effort" if m == "effort_ffpp" else m for m in FINAL_MODELS],
    "legacy": list(LEGACY_SPECS.keys()),
    "all": [*FINAL_MODELS, *LEGACY_SPECS],
}


def expand_model_keys(keys: Sequence[str]) -> List[str]:
    """Expand shorthand groups (sota2025, legacy, all) preserving order without duplicates."""
    seen, out = set(), []
    for raw in keys:
        k = raw.strip().lower()
        expanded = MODEL_GROUPS.get(k, [k])
        for item in expanded:
            canonical = "effort_ffpp" if item == "effort" else item
            if canonical not in seen:
                seen.add(canonical)
                out.append(item)
    return out


def create_detector(key: str) -> BaseDetector:
    """Instantiate a registered detector by short key."""
    k = key.strip().lower()
    if k == "d3":
        return D3Detector(polarity="t2v")
    if k == "d3_avatar":
        return D3Detector(polarity="avatar")
    if k == "restrav":
        return ReStraVDetector()
    if k in {"effort", "effort_ffpp"}:
        return EffortDetector(variant="ffpp")
    if k == "effort_genimage":
        return EffortDetector(variant="genimage")
    if k == "effort_chameleon":
        return EffortDetector(variant="chameleon")
    if k == "demamba":
        return DeMambaDetector()
    if k in LEGACY_SPECS:
        return LegacyHFDetector(LEGACY_SPECS[k])
    raise ValueError(f"Unknown detector key: {key}")


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    raw_scores: Optional[np.ndarray] = None,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute default-threshold, ROC-AUC, and Youden-optimal binary metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    s = p if raw_scores is None else np.asarray(raw_scores, dtype=np.float64)
    preds = (p >= threshold).astype(int)

    has_both = len(np.unique(y)) == 2
    if has_both:
        auc = float(roc_auc_score(y, s))
        fpr, tpr, thr = roc_curve(y, s)
        best_idx = int(np.argmax(tpr - fpr))
        opt_thr = float(thr[best_idx])
        opt_preds = (s >= opt_thr).astype(int)
        acc_opt = float(accuracy_score(y, opt_preds) * 100.0)
        f1_opt = float(f1_score(y, opt_preds, zero_division=0))
    else:
        auc, opt_thr, acc_opt, f1_opt = float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "Acc@0.50": round(float(accuracy_score(y, preds) * 100.0), 1),
        "Prec@0.50": round(float(precision_score(y, preds, zero_division=0)), 3),
        "Rec@0.50": round(float(recall_score(y, preds, zero_division=0)), 3),
        "F1@0.50": round(float(f1_score(y, preds, zero_division=0)), 3),
        "ROC_AUC": round(auc, 4) if np.isfinite(auc) else float("nan"),
        "Real_MeanScore": round(float(s[y == 0].mean()), 4) if np.any(y == 0) else float("nan"),
        "Fake_MeanScore": round(float(s[y == 1].mean()), 4) if np.any(y == 1) else float("nan"),
        "Opt_Thr": round(opt_thr, 4) if np.isfinite(opt_thr) else float("nan"),
        "Acc@Opt": round(acc_opt, 1) if np.isfinite(acc_opt) else float("nan"),
        "F1@Opt": round(f1_opt, 3) if np.isfinite(f1_opt) else float("nan"),
    }


def _select_stream(crops: ClipCrops, det: BaseDetector) -> np.ndarray:
    stream = getattr(det, "input_stream", "32")
    if stream == "2d":
        return crops.frames_2d
    if stream == "16":
        return crops.frames_16
    return crops.frames_32


def evaluate_manifest(
    manifest_path: str | Path,
    data_dir: str | Path,
    model_keys: Sequence[str] = ("sota2025",),
    output_dir: Optional[str | Path] = None,
    clip_ids: Optional[Iterable[str]] = None,
    detectors: Optional[Sequence[BaseDetector]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run detectors sequentially over cached NPZ crops and export summary + diagnostics."""
    df = load_manifest(manifest_path)
    if clip_ids is not None:
        df = df[df["clip_id"].isin({c.strip() for c in clip_ids if c.strip()})].copy()

    root = Path(data_dir)
    crops_dir = root / "crops"
    out_dir = Path(output_dir) if output_dir else root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    available_rows, crop_bank = [], {}
    for row in df.itertuples(index=False):
        cid = str(row.clip_id)
        npz = crops_dir / f"{cid}.npz"
        if npz.exists():
            crop_bank[cid] = load_clip_cache(npz)
            video = root / "clips" / row.label / f"{cid}.mp4"
            if video.exists():
                expected = crop_fingerprint(video, row, PreprocessConfig())
                if crop_bank[cid].fingerprint != expected:
                    raise ValueError(f"Stale crop cache for {cid}. Run preprocess first.")
            available_rows.append(cid)
    missing = set(df.clip_id) - set(available_rows)
    if missing:
        raise FileNotFoundError(f"Missing crop caches: {sorted(missing)}")
    eval_df = df[df["clip_id"].isin(available_rows)].reset_index(drop=True)
    if eval_df.empty:
        raise FileNotFoundError(f"No cached NPZ crops found in {crops_dir}")

    active_dets = (
        list(detectors)
        if detectors is not None
        else [create_detector(k) for k in expand_model_keys(model_keys)]
    )
    y_true = (eval_df["label"] == "fake").astype(int).to_numpy()
    summary_rows: List[Dict[str, object]] = []
    diagnostics_store: Dict[str, Dict[str, object]] = {}

    for index, det in enumerate(active_dets, 1):
        print(f"  Detector {index}/{len(active_dets)} · {det.name} · loading", flush=True)
        det.load()
        probs, raws, lats = [], [], []
        diagnostics_store[det.name] = {}
        for row in eval_df.itertuples(index=False):
            cid = str(row.clip_id)
            res = det.predict_clip(_select_stream(crop_bank[cid], det))
            probs.append(res.fake_prob)
            raws.append(res.raw_score)
            lats.append(res.latency_s)
            if res.diagnostics:
                diagnostics_store[det.name][cid] = res.diagnostics
        det.unload()
        print(f"  {det.name} · {len(probs)} clips complete", flush=True)

        eval_df[f"{det.name}_Prob"] = probs
        eval_df[f"{det.name}_Raw"] = raws
        metrics = compute_binary_metrics(y_true, np.array(probs), np.array(raws))
        summary_rows.append(
            {
                "Model": det.name,
                "Family": det.family,
                "Clips": len(eval_df),
                **metrics,
                "Latency_s": round(float(np.mean(lats)), 3),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    eval_df.to_csv(out_dir / "clip_level_results.csv", index=False)
    with open(out_dir / "temporal_features.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics_store, f)
    return summary_df, eval_df
