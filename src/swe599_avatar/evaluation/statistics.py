"""Descriptive inference on fixed clip scores, resampling whole speakers together."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

D3 = "D3_Avatar_ICCV25"
RF = "Fusion_SpatioTemporal_7D_CV_rf"


def aligned_scores(clips, oof=None):
    frame = clips.set_index("clip_id")
    if not frame.index.is_unique:
        raise ValueError("Duplicate clip IDs in benchmark")
    scores = frame.filter(regex="_Raw$").rename(columns=lambda k: k[:-4])
    if oof is not None:
        other = oof.set_index("clip_id")
        if not other.index.is_unique or set(other.index) != set(frame.index):
            raise ValueError("Inconsistent clip IDs in benchmark and fusion")
        other = other.loc[frame.index]
        for key in ("label", "speaker_id", "generator"):
            if key in frame and key in other and not frame[key].equals(other[key]):
                raise ValueError(f"Fusion {key} mismatch")
        if "fold" in other and "speaker_id" in frame:
            if other.fold.isna().any() or other.fold.groupby(frame.speaker_id).nunique().max() > 1:
                raise ValueError("Invalid speaker folds")
        for col in other:
            if col.endswith("_Prob") and "_CV_" in col:
                scores[col[:-5]] = other[col]
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing or non-finite scores")
    return frame, scores


def speaker_summary(frame, scores, repeats=10000, seed=42):
    """Percentile intervals conditional on the fitted models and their saved predictions."""
    ids, names = pd.factorize(frame.speaker_id)
    if min(ids) < 0 or len(names) < 2:
        raise ValueError("Require valid speaker IDs and at least two speakers")
    y = frame.label.eq("fake").to_numpy()
    n = len(names)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), repeats)
    pos, neg = counts[:, ids[y]], counts[:, ids[~y]]
    denom = pos.sum(1) * neg.sum(1)
    valid = denom > 0
    rows, samples = [], {}
    for key, series in scores.items():
        values = series.to_numpy()
        diff = values[y, None] - values[~y]
        wins = (diff > 0) + 0.5 * (diff == 0)
        estimates = ((pos @ wins) * neg).sum(1)[valid] / denom[valid]
        samples[key] = estimates
        lo, hi = np.quantile(estimates, [0.025, 0.975])
        pairs = series.groupby([frame.speaker_id, frame.label]).mean().unstack().dropna()
        delta = pairs.fake - pairs.real
        rows.append(
            dict(
                Model=key,
                ROC_AUC=wins.mean(),
                CI_low=lo,
                CI_high=hi,
                paired_speakers=len(delta),
                paired_wins=int((delta > 0).sum()),
                Wilcoxon_p=wilcoxon(delta).pvalue if delta.ne(0).any() else 1.0,
            )
        )
    result = pd.DataFrame(rows).set_index("Model")
    if D3 in samples:
        for key, estimates in samples.items():
            result.loc[key, "delta_vs_D3"] = result.at[key, "ROC_AUC"] - result.at[D3, "ROC_AUC"]
            lo, hi = np.quantile(estimates - samples[D3], [0.025, 0.975])
            result.loc[key, "delta_low"] = lo
            result.loc[key, "delta_high"] = hi
    return result


def generator_auc(frame, scores):
    """Compare each fake subset against the same pool of authentic clips."""

    def family(name):
        if name.startswith("HeyGen"):
            return "HeyGen"
        if "Seedance" in name:
            return "Seedance 2.5"
        return name if name in {"Higgsfield", "Synthesia", "VEED AI"} else "Other"

    fake = frame.label.eq("fake")
    groups = frame.generator[fake].map(family)
    rows = {}
    for name, count in groups.value_counts().items():
        idx = frame.index[~fake].append(groups.index[groups == name])
        rows[f"{name}  (n={count})"] = {
            col: roc_auc_score(fake.loc[idx], vals.loc[idx]) for col, vals in scores.items()
        }
    return pd.DataFrame.from_dict(rows, orient="index")
