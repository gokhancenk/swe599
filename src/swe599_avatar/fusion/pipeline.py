"""Avatar Forensics Fusion with Speaker-Disjoint GroupKFold CV (FR-4)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, PredefinedSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from swe599_avatar.evaluation.benchmark import compute_binary_metrics
from swe599_avatar.manifest import load_manifest
from swe599_avatar.preprocessing.face_crop import load_clip_cache

D3_SCALAR_KEYS = (
    "volatility", "vec_volatility", "rel_volatility",
    "mean_first_order", "std_first_order", "mean_second_order_abs",
)
FFT_FEATURE_NAMES = (
    "fft_high_ratio_mean", "fft_high_ratio_std",
    "fft_mid_ratio_mean", "fft_log_high_mean", "pixel_diff_std",
)
VALID_CLASSIFIERS = ("logreg", "mlp", "rf")


@dataclass(frozen=True)
class FusionDataset:
    """Aligned clip metadata, feature blocks, and zero-shot reference scores."""

    meta: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    blocks: Dict[str, np.ndarray]
    d3_volatility: np.ndarray
    restrav_curvature: np.ndarray


def extract_frequency_features(frames: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Extract 5 lightweight 2D FFT spectral and pixel-jitter cues from face frames (T,H,W,3)."""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[0] < 2 or arr.shape[-1] != 3:
        raise ValueError(f"Expected frames of shape (T>=2, H, W, 3), got {arr.shape}")
    if arr.max() > 1.0:
        arr = arr / 255.0

    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    centered = gray - gray.mean(axis=(1, 2), keepdims=True)
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered), axes=(1, 2))) ** 2

    _, h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    rad = np.sqrt(((yy - h / 2.0) / (h / 2.0)) ** 2 + ((xx - w / 2.0) / (w / 2.0)) ** 2)
    non_dc, mid_m, high_m = rad > 0.05, (rad > 0.20) & (rad <= 0.50), rad > 0.50

    total_e = power[:, non_dc].sum(axis=1) + eps
    high_r = power[:, high_m].sum(axis=1) / total_e
    mid_r = power[:, mid_m].sum(axis=1) / total_e
    log_h = np.log1p(power[:, high_m].mean(axis=1))
    fdiff = np.mean(np.abs(np.diff(gray, axis=0)), axis=(1, 2))
    return np.array(
        [high_r.mean(), high_r.std(), mid_r.mean(), log_h.mean(), fdiff.std()], dtype=np.float64
    )


def build_fusion_dataset(
    manifest_path: str | Path,
    features_json: str | Path,
    crops_dir: Optional[str | Path] = None,
    include_fft: bool = True,
    clip_results_csv: Optional[str | Path] = None,
) -> FusionDataset:
    """Align manifest metadata with temporal_features.json and optional spatial/FFT cues."""
    df = load_manifest(manifest_path)
    with open(features_json, encoding="utf-8") as f:
        diag = json.load(f)

    d3_map = diag.get("D3_ICCV25") or diag.get("D3_Avatar_ICCV25") or {}
    rs_map = diag.get("ReStraV_NeurIPS25") or {}
    if not d3_map or not rs_map:
        raise ValueError("temporal_features.json must contain D3_ICCV25 and ReStraV_NeurIPS25")

    rows, d3_rows, rs_rows, fft_rows, d3_vols, curvs = [], [], [], [], [], []
    crops_path = Path(crops_dir) if crops_dir is not None else None
    all_have_crops = include_fft and crops_path is not None
    if all_have_crops and not crops_path.exists():
        raise FileNotFoundError("FFT requires crop caches. Use --no-fft to omit this ablation.")

    for row in df.itertuples(index=False):
        cid = str(row.clip_id)
        if cid not in d3_map or cid not in rs_map:
            raise ValueError(f"Missing temporal features for {cid}")
        d3_d, rs_d = d3_map[cid], rs_map[cid]
        rows.append({"clip_id": cid, "speaker_id": str(row.speaker_id),
                     "label": str(row.label), "generator": str(row.generator)})
        d3_rows.append([float(d3_d[k]) for k in D3_SCALAR_KEYS])
        rs_rows.append([*map(float, rs_d["features_21d"]), float(rs_d["straightness_ratio"])])
        d3_vols.append(float(d3_d["volatility"]))
        curvs.append(float(rs_d["mean_curvature_deg"]))
        if all_have_crops and crops_path is not None:
            npz = crops_path / f"{cid}.npz"
            if npz.exists():
                fft_rows.append(extract_frequency_features(load_clip_cache(npz).frames_32))
            else:
                raise FileNotFoundError(f"Missing FFT crop cache: {npz}")

    if not rows:
        raise ValueError("No overlapping clips found between manifest and temporal_features.json")
    meta = pd.DataFrame(rows)
    blocks: Dict[str, np.ndarray] = {
        "restrav": np.asarray(rs_rows, dtype=np.float64),
        "d3": np.asarray(d3_rows, dtype=np.float64),
    }
    if all_have_crops and len(fft_rows) == len(rows):
        blocks["fft"] = np.asarray(fft_rows, dtype=np.float64)
    if clip_results_csv is not None and Path(clip_results_csv).exists():
        cdf = pd.read_csv(clip_results_csv)
        for col in ("label", "speaker_id", "roi_crop", "start_sec", "end_sec", "youtube_url"):
            if col in cdf and not (cdf.set_index("clip_id")[col].reindex(df.clip_id).to_numpy()
                                   == df[col].to_numpy()).all():
                raise ValueError(f"Stale clip results: {col} differs from manifest")
        if "clip_id" in cdf.columns and "Effort_FFPP_ICML25_Raw" in cdf.columns:
            eff_map = dict(zip(cdf["clip_id"].astype(str), cdf["Effort_FFPP_ICML25_Raw"]))
            if all(r["clip_id"] in eff_map for r in rows):
                eff_vals = np.array([float(eff_map[r["clip_id"]]) for r in rows], dtype=np.float64)
                if np.all(np.isfinite(eff_vals)):
                    blocks["effort"] = eff_vals[:, None]
    return FusionDataset(
        meta=meta, y=(meta["label"] == "fake").astype(int).to_numpy(),
        groups=meta["speaker_id"].astype(str).to_numpy(), blocks=blocks,
        d3_volatility=np.asarray(d3_vols, dtype=np.float64),
        restrav_curvature=np.asarray(curvs, dtype=np.float64),
    )


class UniformBootstrapForest:
    """Reproduce the Colab RF with uniform draws and balanced tree loss.

    Explicit sampling keeps class weights from changing the draw probabilities
    across sklearn versions. Fit each tree on bootstrap counts times class weight.
    """

    def __init__(self, random_state: int):
        self.random_state = random_state

    def fit(self, X, y):
        weights = compute_sample_weight("balanced", y)
        seeds = np.random.RandomState(self.random_state).randint(np.iinfo(np.int32).max, size=100)
        self.trees_ = []
        for seed in seeds:
            indices = np.random.RandomState(seed).randint(len(y), size=len(y))
            counts = np.bincount(indices, minlength=len(y))
            tree = DecisionTreeClassifier(max_features="sqrt", max_depth=4, random_state=seed)
            self.trees_.append(tree.fit(X, y, sample_weight=counts * weights))
        return self

    def predict_proba(self, X):
        return np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)


def make_classifier(kind: str = "logreg", random_state: int = 42):
    """Create a leak-free sklearn estimator (with in-fold scaling where required)."""
    k = kind.strip().lower()
    if k == "logreg":
        clf = LogisticRegression(
            C=0.5, max_iter=1000, class_weight="balanced", random_state=random_state
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if k == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=1.0, solver="lbfgs",
            max_iter=5000, random_state=random_state,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if k == "rf":
        return UniformBootstrapForest(random_state)
    raise ValueError(f"Unknown classifier '{kind}'; expected one of {VALID_CLASSIFIERS}")


def run_speaker_disjoint_cv(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray,
    n_splits: int = 5, classifier: str = "logreg", random_state: int = 42,
    recorded_folds: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run strict GroupKFold CV grouped by speaker_id, returning (oof_probs, fold_ids)."""
    X_arr, y_arr = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int)
    g_arr = np.asarray(groups, dtype=str)
    if X_arr.ndim != 2 or len(X_arr) != len(y_arr) or len(y_arr) != len(g_arr):
        raise ValueError("Mismatched shapes among X, y, and speaker groups")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Fusion feature matrix contains non-finite values")
    if n_splits < 2 or len(np.unique(y_arr)) < 2 or len(np.unique(g_arr)) < 2:
        raise ValueError("Require n_splits>=2, both classes, and >=2 unique speakers")

    k = min(n_splits, len(np.unique(g_arr)))
    oof_probs, fold_ids = np.zeros(len(y_arr), dtype=np.float64), np.full(len(y_arr), -1, dtype=int)
    if recorded_folds is None:
        splits = GroupKFold(n_splits=k).split(X_arr, y_arr, g_arr)
    else:
        folds = np.asarray(recorded_folds)
        if folds.shape != y_arr.shape or not np.array_equal(np.unique(folds), np.arange(k)):
            raise ValueError("Recorded fold IDs must cover all clips and all folds")
        splits = PredefinedSplit(folds).split()
    for fold_idx, (tr, te) in enumerate(splits):
        if not set(g_arr[tr]).isdisjoint(set(g_arr[te])):
            raise RuntimeError("Speaker leakage detected between training and validation folds")
        fold_ids[te] = fold_idx
        if len(np.unique(y_arr[tr])) < 2:
            oof_probs[te] = float(y_arr[tr][0])
            continue
        model = make_classifier(classifier, random_state=random_state + fold_idx)
        model.fit(X_arr[tr], y_arr[tr])
        oof_probs[te] = model.predict_proba(X_arr[te])[:, 1]
    return oof_probs, fold_ids


def run_fusion_benchmark(
    manifest_path: str | Path, data_dir: str | Path,
    features_json: Optional[str | Path] = None, output_dir: Optional[str | Path] = None,
    n_splits: int = 5, classifier: str = "logreg", include_fft: bool = True, random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run zero-shot polarity baselines and speaker-disjoint fusion ablations."""
    root = Path(data_dir)
    out_dir = Path(output_dir) if output_dir else root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = Path(features_json) if features_json else root / "outputs/temporal_features.json"
    clip_csv = feat_path.parent / "clip_level_results.csv"

    ds = build_fusion_dataset(
        manifest_path, feat_path, root / "crops" if include_fft else None,
        include_fft=include_fft, clip_results_csv=clip_csv if clip_csv.exists() else None,
    )
    oof_df, summary_rows = ds.meta.copy(), []
    n_spk = int(len(np.unique(ds.groups)))
    eff_folds = min(n_splits, n_spk)

    # Replay the original GroupKFold assignment, including ties between equal-sized groups.
    fold_path = Path(manifest_path).with_suffix(".folds.csv")
    recorded = None
    if n_splits == 5 and fold_path.exists():
        mapping = pd.read_csv(fold_path, dtype={"speaker_id": str}).set_index("speaker_id")
        if not mapping.index.is_unique or set(mapping.index) != set(ds.groups):
            raise ValueError(f"Speaker IDs disagree with {fold_path}")
        recorded = mapping.loc[ds.groups, "fold"].to_numpy()

    def _rec(name: str, fam: str, probs: np.ndarray, raw: np.ndarray, d: int, k: int) -> None:
        oof_df[f"{name}_Prob"] = probs
        m = compute_binary_metrics(ds.y, probs, raw)
        summary_rows.append({"Model": name, "Family": fam, "Features": d,
                             "Clips": len(ds.y), "Speakers": n_spk, "Folds": k, **m})

    vol, curv = ds.d3_volatility, ds.restrav_curvature
    _rec("D3_ZeroShot_t2v", "2025_SOTA_ZeroShot", 1.0 / (1.0 + vol), -vol, 1, 0)
    _rec("D3_ZeroShot_avatar", "2025_SOTA_ZeroShot", vol / (1.0 + vol), vol, 1, 0)
    _rec("ReStraV_ZeroShot", "2025_SOTA_ZeroShot", np.clip(curv / 180.0, 0.0, 1.0), curv, 1, 0)

    ablations: List[tuple[str, np.ndarray]] = [
        ("ReStraV_22D_CV", ds.blocks["restrav"]),
        ("D3_Dynamics_CV", ds.blocks["d3"]),
        ("Fusion_Temporal_CV", np.hstack([ds.blocks["restrav"], ds.blocks["d3"]])),
    ]
    if "effort" in ds.blocks:
        st_2d = np.hstack([ds.d3_volatility[:, None], ds.blocks["effort"]])
        st_7d = np.hstack([ds.blocks["d3"], ds.blocks["effort"]])
        ablations.append(("Fusion_SpatioTemporal_2D_CV", st_2d))
        ablations.append(("Fusion_SpatioTemporal_7D_CV", st_7d))
    if "fft" in ds.blocks:
        full_x = np.hstack([ds.blocks["restrav"], ds.blocks["d3"], ds.blocks["fft"]])
        ablations.append(("Fusion_Full_FFT_CV", full_x))

    for model_name, X_mat in ablations:
        probs, fold_ids = run_speaker_disjoint_cv(
            X_mat, ds.y, ds.groups, n_splits=n_splits,
            classifier=classifier, random_state=random_state, recorded_folds=recorded,
        )
        if "fold" not in oof_df.columns:
            oof_df["fold"] = fold_ids
        _rec(f"{model_name}_{classifier}", "Avatar_Fusion_CV", probs, probs, X_mat.shape[1],
             eff_folds)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "fusion_summary.csv", index=False)
    oof_df.to_csv(out_dir / "fusion_oof_predictions.csv", index=False)
    return summary_df, oof_df
