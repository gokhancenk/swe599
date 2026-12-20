"""Idempotent one-command pipeline orchestrator (swe599 run-all) for Colab T4 & local runs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from swe599_avatar.evaluation import evaluate_manifest, generate_all_plots
from swe599_avatar.fusion import run_fusion_benchmark
from swe599_avatar.ingestion import ingest_manifest
from swe599_avatar.preprocessing import preprocess_manifest

DEFAULT_EVAL_MODELS = ("d3", "d3_avatar", "restrav", "effort_ffpp", "effort_genimage", "demamba")
DEFAULT_CLASSIFIERS = ("logreg", "mlp", "rf")


def run_full_pipeline(
    manifest_path: str | Path,
    data_dir: str | Path,
    output_dir: Optional[str | Path] = None,
    models: Sequence[str] = DEFAULT_EVAL_MODELS,
    classifiers: Sequence[str] = DEFAULT_CLASSIFIERS,
    n_splits: int = 5,
    include_fft: bool = True,
    skip_ingest: bool = False,
    skip_preprocess: bool = False,
    skip_evaluate: bool = False,
    skip_fuse: bool = False,
    skip_plot: bool = False,
    stages: Optional[Dict[str, Callable[..., Any]]] = None,
) -> Dict[str, Any]:
    """Run ingest -> preprocess -> evaluate -> multi-classifier fusion -> 300 DPI plots."""
    root = Path(data_dir)
    out_dir = Path(output_dir) if output_dir else root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SWE599_WEIGHTS_DIR", str(root / "weights"))

    fn_ingest = (stages or {}).get("ingest", ingest_manifest)
    fn_pre = (stages or {}).get("preprocess", preprocess_manifest)
    fn_eval = (stages or {}).get("evaluate", evaluate_manifest)
    fn_fuse = (stages or {}).get("fuse", run_fusion_benchmark)
    fn_plot = (stages or {}).get("plot", generate_all_plots)

    results: Dict[str, Any] = {"output_dir": str(out_dir), "executed": []}

    if not skip_ingest:
        print("[1/5] Ingesting missing clips...", flush=True)
        results["ingest"] = fn_ingest(manifest_path=manifest_path, data_dir=root)
        if results["ingest"].failed:
            raise RuntimeError(f"Ingestion failed: {results['ingest'].failed}")
        results["executed"].append("ingest")

    if not skip_preprocess:
        print("[2/5] Extracting missing MTCNN face crops...", flush=True)
        results["preprocess"] = fn_pre(manifest_path=manifest_path, data_dir=root)
        if results["preprocess"].failed:
            raise RuntimeError(f"Preprocessing failed: {results['preprocess'].failed}")
        results["executed"].append("preprocess")

    if not skip_evaluate:
        print(f"[3/5] Evaluating detectors: {', '.join(models)}", flush=True)
        summary_df, _ = fn_eval(
            manifest_path=manifest_path, data_dir=root, model_keys=list(models), output_dir=out_dir
        )
        results["evaluate"] = summary_df
        results["executed"].append("evaluate")

    if not skip_fuse:
        print(f"[4/5] Running Speaker-Disjoint {n_splits}-Fold Fusion CV...", flush=True)
        feat_path = out_dir / "temporal_features.json"
        summaries: List[pd.DataFrame] = []
        merged_oof: Optional[pd.DataFrame] = None
        for clf in classifiers:
            s_df, oof_df = fn_fuse(
                manifest_path=manifest_path, data_dir=root, features_json=feat_path,
                output_dir=out_dir, n_splits=n_splits, classifier=clf, include_fft=include_fft,
            )
            summaries.append(s_df)
            if merged_oof is None:
                merged_oof = oof_df.copy()
            else:
                for key in ("clip_id", "label", "speaker_id", "fold"):
                    if key in merged_oof and not merged_oof[key].equals(oof_df[key]):
                        raise ValueError(f"Classifier output mismatch: {key}")
                new_cols = [c for c in oof_df.columns if c not in merged_oof.columns]
                for col in new_cols:
                    merged_oof[col] = oof_df[col].to_numpy()
        if summaries:
            combined = pd.concat(summaries, ignore_index=True).drop_duplicates("Model")
            combined.to_csv(out_dir / "fusion_summary.csv", index=False)
            results["fuse"] = combined
        if merged_oof is not None:
            merged_oof.to_csv(out_dir / "fusion_oof_predictions.csv", index=False)
        results["executed"].append("fuse")

    if not skip_plot:
        print("[5/5] Generating 300 DPI report & poster figures...", flush=True)
        results["figures"] = fn_plot(results_dir=out_dir, output_dir=out_dir / "figures")
        results["executed"].append("plot")

    return results
