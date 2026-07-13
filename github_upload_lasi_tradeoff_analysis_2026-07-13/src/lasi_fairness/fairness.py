from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import binary_threshold_metrics, bootstrap_samples, calibration_summary, fdr_bh


def add_intersectional_group(df: pd.DataFrame, cols: list[str], name: str | None = None) -> pd.DataFrame:
    out = df.copy()
    if name is None:
        name = "x".join(cols)
    parts = []
    for col in cols:
        if col not in out.columns:
            raise KeyError(f"Missing intersectional group column: {col}")
        parts.append(out[col].astype("string").fillna("Missing"))
    out[name] = parts[0]
    for part in parts[1:]:
        out[name] = out[name] + " | " + part
    return out


def group_metric_table(
    pred_df: pd.DataFrame,
    group_col: str,
    score_col: str = "score_calibrated",
    threshold: float = 0.5,
    min_n: int = 100,
    min_events: int = 10,
) -> pd.DataFrame:
    rows = []
    for level, sub in pred_df.groupby(group_col, dropna=False):
        y = sub["y_true"]
        fallback_weight = pd.Series(np.ones(len(sub)), index=sub.index)
        w = pd.to_numeric(sub.get("sample_weight", fallback_weight), errors="coerce").fillna(0)
        events = int((y == 1).sum())
        row = {
            "group": group_col,
            "level": str(level),
            "n": int(len(sub)),
            "events": events,
            "weighted_n": float(w.sum()),
            "weighted_events": float(w[y == 1].sum()),
            "stable_reporting": bool(len(sub) >= min_n and events >= min_events),
        }
        if len(sub) >= 2 and y.nunique() == 2:
            row.update(binary_threshold_metrics(y, sub[score_col], threshold=threshold, sample_weight=sub["sample_weight"]))
            row.update({f"cal_{k}": v for k, v in calibration_summary(y, sub[score_col], sub["sample_weight"]).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def fairness_gaps(group_metrics: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    if metrics is None:
        metrics = ["auroc", "pr_auc", "sensitivity", "specificity", "ppv", "selection_rate", "cal_ece", "cal_brier"]
    rows = []
    for group, sub in group_metrics.groupby("group"):
        stable = sub[sub.get("stable_reporting", True).astype(bool)].copy()
        for metric in metrics:
            if metric not in stable.columns:
                continue
            vals = pd.to_numeric(stable[metric], errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "gap_max_minus_min": float(vals.max() - vals.min()),
                    "worst_level": stable.loc[pd.to_numeric(stable[metric], errors="coerce").idxmin(), "level"],
                    "best_level": stable.loc[pd.to_numeric(stable[metric], errors="coerce").idxmax(), "level"],
                    "n_levels": int(vals.shape[0]),
                }
            )
    return pd.DataFrame(rows)


def audit_prediction_fairness(
    pred_df: pd.DataFrame,
    group_cols: list[str],
    threshold: float,
    score_col: str = "score_calibrated",
    min_n: int = 100,
    min_events: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = []
    for group_col in group_cols:
        if group_col not in pred_df.columns:
            continue
        tables.append(
            group_metric_table(
                pred_df,
                group_col=group_col,
                score_col=score_col,
                threshold=threshold,
                min_n=min_n,
                min_events=min_events,
            )
        )
    group_metrics = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return group_metrics, fairness_gaps(group_metrics) if not group_metrics.empty else pd.DataFrame()


def bootstrap_fairness_gaps(
    pred_df: pd.DataFrame,
    group_cols: list[str],
    threshold: float,
    score_col: str = "score_calibrated",
    min_n: int = 100,
    min_events: int = 10,
    n_boot: int = 1000,
    random_state: int = 20260510,
    cluster_col: str | None = "hhid",
) -> pd.DataFrame:
    """Bootstrap max-minus-min subgroup fairness gaps for predefined groups/metrics."""
    _, point_gaps = audit_prediction_fairness(
        pred_df,
        group_cols=group_cols,
        threshold=threshold,
        score_col=score_col,
        min_n=min_n,
        min_events=min_events,
    )
    if point_gaps.empty:
        return point_gaps

    draw_rows = []
    for boot_id, sample in enumerate(
        bootstrap_samples(pred_df, n_boot=n_boot, random_state=random_state, cluster_col=cluster_col)
    ):
        _, gaps = audit_prediction_fairness(
            sample,
            group_cols=group_cols,
            threshold=threshold,
            score_col=score_col,
            min_n=min_n,
            min_events=min_events,
        )
        if gaps.empty:
            continue
        gaps = gaps[["group", "metric", "gap_max_minus_min"]].copy()
        gaps["bootstrap_id"] = boot_id
        draw_rows.append(gaps)

    if not draw_rows:
        return point_gaps

    draws = pd.concat(draw_rows, ignore_index=True)
    rows = []
    for _, point in point_gaps.iterrows():
        mask = (draws["group"] == point["group"]) & (draws["metric"] == point["metric"])
        vals = pd.to_numeric(draws.loc[mask, "gap_max_minus_min"], errors="coerce").dropna()
        if vals.empty:
            continue
                                                                                                     
        p_positive = float((1 + (vals <= 1e-12).sum()) / (len(vals) + 1))
        rows.append(
            {
                **point.to_dict(),
                "estimate": float(point["gap_max_minus_min"]),
                "estimate_boot_mean": float(vals.mean()),
                "ci_low": float(vals.quantile(0.025)),
                "ci_high": float(vals.quantile(0.975)),
                "p_positive_gap": p_positive,
                "n_boot_success": int(len(vals)),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_positive_gap_bh"] = fdr_bh(out["p_positive_gap"])
    return out
