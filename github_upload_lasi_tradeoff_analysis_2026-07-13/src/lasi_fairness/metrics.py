from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd


def _as_arrays(y_true, y_score, sample_weight=None):
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    mask = np.isfinite(y) & np.isfinite(s)
    if sample_weight is None:
        w = np.ones(mask.sum(), dtype=float)
    else:
        ww = np.asarray(sample_weight, dtype=float)
        mask = mask & np.isfinite(ww) & (ww > 0)
        w = ww[mask]
    return y[mask].astype(int), s[mask], w


def weighted_quantile(values, quantile, sample_weight=None):
    values = np.asarray(values, dtype=float)
    if sample_weight is None:
        return float(np.quantile(values, quantile))
    weights = np.asarray(sample_weight, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[mask]
    weights = weights[mask]
    if len(values) == 0:
        return np.nan
    sorter = np.argsort(values)
    values = values[sorter]
    weights = weights[sorter]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return float(np.interp(quantile, cumulative, values))


def binary_threshold_metrics(y_true, y_score, threshold=0.5, sample_weight=None) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        fbeta_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y, s, w = _as_arrays(y_true, y_score, sample_weight)
    if len(np.unique(y)) < 2:
        return {
            "n": len(y),
            "threshold": threshold,
            "prevalence": float(np.average(y, weights=w)) if len(y) else np.nan,
        }

    y_pred = (s >= threshold).astype(int)
    tp = float(w[(y == 1) & (y_pred == 1)].sum())
    fp = float(w[(y == 0) & (y_pred == 1)].sum())
    tn = float(w[(y == 0) & (y_pred == 0)].sum())
    fn = float(w[(y == 1) & (y_pred == 0)].sum())
    eps = 1e-12
    clipped = np.clip(s, eps, 1 - eps)
    return {
        "n": int(len(y)),
        "weighted_n": float(w.sum()),
        "threshold": float(threshold),
        "prevalence": float(np.average(y, weights=w)),
        "auroc": float(roc_auc_score(y, s, sample_weight=w)),
        "pr_auc": float(average_precision_score(y, s, sample_weight=w)),
        "brier": float(brier_score_loss(y, s, sample_weight=w)),
        "log_loss": float(log_loss(y, clipped, sample_weight=w, labels=[0, 1])),
        "sensitivity": tp / (tp + fn + eps),
        "specificity": tn / (tn + fp + eps),
        "ppv": tp / (tp + fp + eps),
        "npv": tn / (tn + fn + eps),
        "f1": float(f1_score(y, y_pred, sample_weight=w, zero_division=0)),
        "f2": float(fbeta_score(y, y_pred, beta=2, sample_weight=w, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred, sample_weight=w)),
        "selection_rate": float(np.average(y_pred, weights=w)),
        "tp_weighted": tp,
        "fp_weighted": fp,
        "tn_weighted": tn,
        "fn_weighted": fn,
        "precision_sklearn": float(precision_score(y, y_pred, sample_weight=w, zero_division=0)),
        "recall_sklearn": float(recall_score(y, y_pred, sample_weight=w, zero_division=0)),
    }


def calibration_summary(y_true, y_score, sample_weight=None, n_bins=10) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss

    y, s, w = _as_arrays(y_true, y_score, sample_weight)
    eps = 1e-6
    out = {
        "brier": float(brier_score_loss(y, s, sample_weight=w)) if len(np.unique(y)) == 2 else np.nan,
        "ece": expected_calibration_error(y, s, w, n_bins=n_bins),
        "calibration_intercept": np.nan,
        "calibration_slope": np.nan,
    }
    if len(np.unique(y)) < 2:
        return out
    logits = np.log(np.clip(s, eps, 1 - eps) / np.clip(1 - s, eps, 1 - eps)).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
        lr.fit(logits, y, sample_weight=w)
        out["calibration_intercept"] = float(lr.intercept_[0])
        out["calibration_slope"] = float(lr.coef_[0][0])
    except Exception:
        pass
    return out


def expected_calibration_error(y_true, y_score, sample_weight=None, n_bins=10) -> float:
    y, s, w = _as_arrays(y_true, y_score, sample_weight)
    bins = np.linspace(0, 1, n_bins + 1)
    total_w = w.sum()
    if total_w <= 0:
        return np.nan
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1:
            mask = (s >= lo) & (s <= hi)
        else:
            mask = (s >= lo) & (s < hi)
        if not mask.any():
            continue
        bin_w = w[mask].sum()
        observed = np.average(y[mask], weights=w[mask])
        predicted = np.average(s[mask], weights=w[mask])
        ece += (bin_w / total_w) * abs(observed - predicted)
    return float(ece)


def select_thresholds(y_true, y_score, sample_weight=None, sensitivity_targets=(0.7, 0.8), top_risk_fractions=(0.05, 0.1, 0.2)) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_curve, roc_curve

    y, s, w = _as_arrays(y_true, y_score, sample_weight)
    rows = [{"label": "legacy_0.5", "threshold": 0.5}]
    if len(np.unique(y)) < 2:
        return pd.DataFrame(rows)

    fpr, tpr, roc_thresholds = roc_curve(y, s, sample_weight=w)
    finite = np.isfinite(roc_thresholds)
    if finite.any():
        j = tpr[finite] - fpr[finite]
        rows.append({"label": "youden_validation", "threshold": float(roc_thresholds[finite][np.argmax(j)])})
        for target in sensitivity_targets:
            ok = finite & (tpr >= target)
            if ok.any():
                idx = np.where(ok)[0][np.argmin(fpr[ok])]
                rows.append({"label": f"sensitivity_{target:.2f}_validation", "threshold": float(roc_thresholds[idx])})

    precision, recall, pr_thresholds = precision_recall_curve(y, s, sample_weight=w)
    if len(pr_thresholds):
        f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
        rows.append({"label": "f1_validation", "threshold": float(pr_thresholds[np.nanargmax(f1)])})
        f2 = 5 * precision[:-1] * recall[:-1] / np.clip(4 * precision[:-1] + recall[:-1], 1e-12, None)
        rows.append({"label": "f2_validation", "threshold": float(pr_thresholds[np.nanargmax(f2)])})

    for frac in top_risk_fractions:
        rows.append({"label": f"top_{int(frac * 100)}pct_validation", "threshold": weighted_quantile(s, 1 - frac, w)})

    thresholds = pd.DataFrame(rows).dropna()
    thresholds["threshold"] = thresholds["threshold"].clip(0, 1)
    thresholds = thresholds.drop_duplicates(["label", "threshold"])
    return thresholds.reset_index(drop=True)


def decision_curve(y_true, y_score, sample_weight=None, thresholds=None) -> pd.DataFrame:
    y, s, w = _as_arrays(y_true, y_score, sample_weight)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.5, 50)
    rows = []
    total_w = w.sum()
    prevalence = np.average(y, weights=w) if total_w else np.nan
    for pt in thresholds:
        pred = s >= pt
        tp = w[(y == 1) & pred].sum()
        fp = w[(y == 0) & pred].sum()
        nb = (tp / total_w) - (fp / total_w) * (pt / (1 - pt))
        treat_all = prevalence - (1 - prevalence) * (pt / (1 - pt))
        rows.append(
            {
                "threshold_probability": float(pt),
                "net_benefit_model": float(nb),
                "net_benefit_treat_all": float(treat_all),
                "net_benefit_treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def fdr_bh(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values for an array-like of p-values."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty_like(pv)
    out[order] = adjusted
    q[valid] = out
    return q


def bootstrap_samples(
    data: pd.DataFrame,
    n_boot: int = 1000,
    random_state: int = 20260510,
    cluster_col: str | None = None,
):
    """Yield bootstrap samples; use cluster resampling when a cluster column is available."""
    rng = np.random.default_rng(random_state)
    work = data.reset_index(drop=True)
    if cluster_col and cluster_col in work.columns:
        clusters = work[cluster_col].dropna().unique()
        if len(clusters) > 1:
            grouped_indices = work.groupby(cluster_col, dropna=True).indices
            missing_idx = np.flatnonzero(work[cluster_col].isna().to_numpy())
            for _ in range(n_boot):
                sampled_clusters = rng.choice(clusters, size=len(clusters), replace=True)
                index_parts = [grouped_indices[c] for c in sampled_clusters]
                if len(missing_idx):
                    index_parts.append(rng.choice(missing_idx, size=len(missing_idx), replace=True))
                sampled_positions = np.concatenate(index_parts)
                yield work.iloc[sampled_positions]
            return

    n = len(work)
    for _ in range(n_boot):
        yield work.iloc[rng.integers(0, n, size=n)]


def bootstrap_ci(
    data: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], dict],
    n_boot: int = 1000,
    random_state: int = 20260510,
    cluster_col: str | None = None,
) -> pd.DataFrame:
    rows = []
    for i, sample in enumerate(bootstrap_samples(data, n_boot=n_boot, random_state=random_state, cluster_col=cluster_col)):
        try:
            row = metric_fn(sample)
            row["bootstrap_id"] = i
            rows.append(row)
        except Exception:
            continue
    draws = pd.DataFrame(rows)
    if draws.empty:
        return draws
    metric_cols = [c for c in draws.columns if c != "bootstrap_id" and pd.api.types.is_numeric_dtype(draws[c])]
    summary = []
    for col in metric_cols:
        vals = draws[col].replace([math.inf, -math.inf], np.nan).dropna()
        if vals.empty:
            continue
        summary.append(
            {
                "metric": col,
                "estimate_boot_mean": float(vals.mean()),
                "ci_low": float(vals.quantile(0.025)),
                "ci_high": float(vals.quantile(0.975)),
                "n_boot_success": int(vals.shape[0]),
            }
        )
    return pd.DataFrame(summary)
