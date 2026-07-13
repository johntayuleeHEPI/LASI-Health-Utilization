from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def save_calibration_plot(pred_df: pd.DataFrame, output_path: str | Path, score_col: str = "score_calibrated", n_bins: int = 10, title: str | None = None):
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pred_df[["y_true", score_col, "sample_weight"]].dropna().copy()
    df["bin"] = pd.qcut(df[score_col].rank(method="first"), q=n_bins, duplicates="drop")
    grouped = df.groupby("bin", observed=False).apply(
        lambda g: pd.Series(
            {
                "predicted": np.average(g[score_col], weights=g["sample_weight"]),
                "observed": np.average(g["y_true"], weights=g["sample_weight"]),
            }
        )
    )
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="0.5", linestyle="--", linewidth=1)
    ax.plot(grouped["predicted"], grouped["observed"], marker="o")
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed risk")
    ax.set_xlim(0, max(0.05, grouped["predicted"].max() * 1.1))
    ax.set_ylim(0, max(0.05, grouped["observed"].max() * 1.1))
    ax.set_title(title or "Calibration")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_fairness_gap_plot(gaps: pd.DataFrame, output_path: str | Path, title: str | None = None):
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if gaps.empty:
        return
    plot_df = gaps.pivot_table(index="group", columns="metric", values="gap_max_minus_min", aggfunc="first")
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(plot_df))))
    sns.heatmap(plot_df, annot=True, fmt=".3f", cmap="viridis", ax=ax)
    ax.set_title(title or "Fairness gaps")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_threshold_tradeoff_plot(metrics_df: pd.DataFrame, output_path: str | Path, title: str | None = None):
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ["sensitivity", "ppv", "specificity", "f1", "f2"]:
        if metric in metrics_df.columns:
            ax.plot(metrics_df["threshold"], metrics_df[metric], marker="o", label=metric)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 1)
    ax.set_title(title or "Threshold tradeoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
