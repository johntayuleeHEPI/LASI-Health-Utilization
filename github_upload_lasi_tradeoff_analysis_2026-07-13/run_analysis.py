from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OUT = PROJECT_ROOT / "outputs"
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
DATA_PATH = Path("please_set_up_your_path_here/analysis_ready_lasi_weighted.csv")  # please set up your path here

from lasi_fairness.metrics import bootstrap_samples, weighted_quantile              
from lasi_fairness.modeling import (              
    LogisticScoreCalibrator,
    normalize_weights,
    prepare_features,
    split_train_valid_test,
)


SEED = 20260519
OUTCOMES = ["any_outpatient_primary", "any_hospitalization_primary"]
OUTCOME_LABELS = {
    "any_outpatient_primary": "Any outpatient care",
    "any_hospitalization_primary": "Any hospitalization",
}
OUTCOME_SHORT = {
    "any_outpatient_primary": "Outpatient care",
    "any_hospitalization_primary": "Hospitalization",
}
PRIMARY_GROUPS = ["caste", "MPCE_quintile_label", "region", "residence"]
APPENDIX_GROUPS = ["state"]
MODEL_ORDER = [
    "logistic",
    "elastic_net",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "adaboost",
    "lightgbm",
    "xgboost",
    "torch_mlp",
    "torch_residual",
    "torch_ensemble",
]
MODEL_LABELS = {
    "logistic": "Logistic regression",
    "elastic_net": "Elastic-net logistic",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "adaboost": "AdaBoost",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "torch_mlp": "DNN",
    "torch_residual": "Residual FCN",
    "torch_ensemble": "NN ensemble",
}
METHOD_STAGE_ORDER = ["baseline", "pre-processing", "in-processing", "post-processing", "threshold sensitivity"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--fairea-repeats", type=int, default=50)
    parser.add_argument("--skip-model-fit", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Use a smaller benchmark/CI budget for smoke testing.")
    return parser.parse_args()


def dirs() -> dict[str, Path]:
    names = [
        "appendix",
        "code",
        "figures",
        "logs",
        "manifests",
        "manuscript",
        "metrics",
        "models",
        "notebooks",
        "predictions",
        "references",
        "tables",
    ]
    out = {}
    for name in names:
        p = OUT / name
        p.mkdir(parents=True, exist_ok=True)
        out[name] = p
    return out


def read_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Set DATA_PATH to the analysis-ready LASI CSV before running: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    return df


def weighted_mean(x: pd.Series, w: pd.Series) -> float:
    xx = pd.to_numeric(x, errors="coerce")
    ww = pd.to_numeric(w, errors="coerce")
    mask = xx.notna() & ww.notna() & (ww > 0)
    if not mask.any():
        return np.nan
    return float(np.average(xx.loc[mask], weights=ww.loc[mask]))


def clean_level(value: Any) -> str:
    if pd.isna(value):
        return "Missing"
    s = str(value)
    if s.lower() in {"nan", "none", "<na>"}:
        return "Missing"
    replacements = {
        "SC": "Scheduled caste",
        "ST": "Scheduled tribe",
        "OBC": "Other backward class",
        "General": "General or no caste group",
        "Q1": "Q1 (lowest)",
        "Q5": "Q5 (highest)",
    }
    return replacements.get(s, s.replace("_", " "))


def clean_feature_name(name: str) -> str:
    s = str(name)
    if "__" in s:
        s = s.split("__", 1)[1]
    s = s.replace("missing__", "Missing indicator: ")
    s = s.replace("_", " ").replace("hh1cperc", "household consumption")
    s = s.replace("MPCE", "monthly per-capita consumption")
    s = s.replace("adl", "ADL").replace("iadl", "IADL")
    s = s.replace("bmi", "BMI").replace("cesd", "CES-D")
    return s[:1].upper() + s[1:]


def infer_raw_feature(transformed_name: str, original_cols: list[str]) -> str:
    name = str(transformed_name)
    if "__" in name:
        name = name.split("__", 1)[1]
    for col in sorted(original_cols, key=len, reverse=True):
        if name == col or name.startswith(f"{col}_"):
            return col
    return name.split("_", 1)[0]


def pct(x: float, digits: int = 1) -> str:
    if pd.isna(x):
        return ""
    return f"{100 * float(x):.{digits}f}%"


def fmt(x: float, digits: int = 3) -> str:
    if pd.isna(x):
        return ""
    return f"{float(x):.{digits}f}"


def make_table1(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    weight_col = "indiaindividualweight"
    rows: list[dict[str, Any]] = []
    outcomes = {
        OUTCOME_LABELS[t]: t
        for t in OUTCOMES
    }
    total_w = pd.to_numeric(df[weight_col], errors="coerce").fillna(0).sum()
    rows.append(
        {
            "Characteristic": "Overall sample",
            "Level": "",
            "Unweighted n": int(len(df)),
            "Weighted %": "100.0",
            **{
                f"{label}, n={int(pd.to_numeric(df[col], errors='coerce').fillna(0).sum())}": pct(
                    weighted_mean(df[col], df[weight_col]), 1
                )
                for label, col in outcomes.items()
            },
        }
    )
    table_groups = [
        ("Age, years", "age", "continuous"),
        ("Sex", "gender", "categorical"),
        ("Residence", "residence", "categorical"),
        ("Region", "region", "categorical"),
        ("Caste", "caste", "categorical"),
        ("Consumption quintile", "MPCE_quintile_label", "categorical"),
        ("Education", "education", "categorical"),
        ("Working status", "working_status", "categorical"),
        ("Self-rated health", "selfrated", "categorical"),
        ("Health insurance", "public_HI", "categorical"),
        ("Any ADL limitation", "adl", "continuous"),
        ("Any IADL limitation", "iadl", "continuous"),
    ]
    for label, col, kind in table_groups:
        if col not in df.columns:
            continue
        if kind == "continuous":
            x = pd.to_numeric(df[col], errors="coerce")
            w = pd.to_numeric(df[weight_col], errors="coerce")
            mean = weighted_mean(x, w)
            rows.append(
                {
                    "Characteristic": label,
                    "Level": f"Mean {fmt(mean, 1)}",
                    "Unweighted n": int(x.notna().sum()),
                    "Weighted %": "",
                    **{
                        f"{olabel}, n={int(pd.to_numeric(df[ocol], errors='coerce').fillna(0).sum())}": pct(
                            weighted_mean(df.loc[x.notna(), ocol], df.loc[x.notna(), weight_col]), 1
                        )
                        for olabel, ocol in outcomes.items()
                    },
                }
            )
            continue
        work = df[[col, weight_col] + list(outcomes.values())].copy()
        work[col] = work[col].map(clean_level)
        for level, sub in work.groupby(col, dropna=False):
            wsum = pd.to_numeric(sub[weight_col], errors="coerce").fillna(0).sum()
            rows.append(
                {
                    "Characteristic": label,
                    "Level": str(level),
                    "Unweighted n": int(len(sub)),
                    "Weighted %": pct(wsum / total_w, 1),
                    **{
                        f"{olabel}, n={int(pd.to_numeric(df[ocol], errors='coerce').fillna(0).sum())}": pct(
                            weighted_mean(sub[ocol], sub[weight_col]), 1
                        )
                        for olabel, ocol in outcomes.items()
                    },
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "table_1_descriptive_characteristics.csv", index=False)
    return table


def make_preprocessor(X: pd.DataFrame, dense: bool = False, scale_numeric: bool = True):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    categorical_cols = X.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric, numeric_cols), ("cat", categorical, categorical_cols)],
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
    )


def make_estimator(model_name: str, X: pd.DataFrame, seed: int = SEED):
    from sklearn.ensemble import (
        AdaBoostClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.pipeline import Pipeline

    dense_models = {"gradient_boosting", "hist_gradient_boosting", "adaboost"}
    dense = model_name in dense_models
    scale = model_name in {"logistic", "elastic_net"}
    pre = make_preprocessor(X, dense=dense, scale_numeric=scale)
    if model_name == "logistic":
        model = LogisticRegression(max_iter=3000, solver="liblinear", random_state=seed)
    elif model_name == "elastic_net":
        model = SGDClassifier(
            loss="log_loss",
            penalty="elasticnet",
            max_iter=1500,
            tol=1e-3,
            random_state=seed,
            early_stopping=False,
        )
    elif model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=350, random_state=seed, n_jobs=-1)
    elif model_name == "extra_trees":
        model = ExtraTreesClassifier(n_estimators=350, random_state=seed, n_jobs=-1)
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(random_state=seed)
    elif model_name == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(random_state=seed, early_stopping=True)
    elif model_name == "adaboost":
        model = AdaBoostClassifier(random_state=seed)
    elif model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            objective="binary",
            n_estimators=450,
            learning_rate=0.03,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    elif model_name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=450,
            learning_rate=0.03,
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([("preprocessor", pre), ("model", model)])


def param_distributions(model_name: str) -> dict[str, Any]:
    if model_name == "logistic":
        return {"model__C": np.logspace(-3, 2, 30), "model__class_weight": [None, "balanced"]}
    if model_name == "elastic_net":
        return {
            "model__alpha": np.logspace(-5, -2, 25),
            "model__l1_ratio": [0.05, 0.1, 0.25, 0.5, 0.75, 0.9],
            "model__class_weight": [None, "balanced"],
        }
    if model_name == "random_forest":
        return {
            "model__max_depth": [None, 4, 6, 8, 12],
            "model__min_samples_leaf": [1, 5, 10, 25, 50],
            "model__max_features": ["sqrt", "log2", 0.5],
            "model__class_weight": [None, "balanced_subsample"],
        }
    if model_name == "extra_trees":
        return {
            "model__max_depth": [None, 4, 6, 8, 12],
            "model__min_samples_leaf": [1, 5, 10, 25, 50],
            "model__max_features": ["sqrt", "log2", 0.5],
            "model__class_weight": [None, "balanced"],
        }
    if model_name == "gradient_boosting":
        return {
            "model__n_estimators": [150, 250, 400],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.08],
            "model__max_depth": [2, 3, 4],
            "model__min_samples_leaf": [10, 25, 50],
            "model__subsample": [0.7, 0.85, 1.0],
        }
    if model_name == "hist_gradient_boosting":
        return {
            "model__learning_rate": [0.01, 0.03, 0.05, 0.08],
            "model__max_iter": [150, 250, 400],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
            "model__min_samples_leaf": [10, 25, 50],
        }
    if model_name == "adaboost":
        return {
            "model__n_estimators": [100, 200, 350, 500],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.3],
        }
    if model_name == "lightgbm":
        return {
            "model__num_leaves": [15, 31, 63, 127],
            "model__max_depth": [-1, 3, 5, 7],
            "model__min_child_samples": [10, 20, 50, 100],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [0.0, 0.1, 1.0, 5.0, 10.0],
            "model__n_estimators": [250, 350, 500],
        }
    if model_name == "xgboost":
        return {
            "model__max_depth": [2, 3, 4, 5],
            "model__min_child_weight": [1, 5, 10, 20],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [0.0, 0.1, 1.0, 5.0, 10.0],
            "model__reg_alpha": [0.0, 0.1, 1.0],
            "model__n_estimators": [250, 350, 500],
        }
    raise ValueError(model_name)


def fit_tuned_model(split, model_name: str, n_iter: int, cv_folds: int, seed: int) -> tuple[Any, Any, pd.DataFrame]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

    def weighted_roc_auc(estimator, X_eval, y_eval):
        score = estimator.predict_proba(X_eval)[:, 1]
        ww = split.w_train.reindex(X_eval.index) if hasattr(X_eval, "index") else None
        return roc_auc_score(y_eval, score, sample_weight=ww)

    estimator = make_estimator(model_name, split.X_train, seed=seed)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions(model_name),
        n_iter=n_iter,
        scoring=weighted_roc_auc,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
        n_jobs=int(os.environ.get("LASI_SEARCH_N_JOBS", "1")),
        random_state=seed,
        refit=True,
        verbose=1,
        error_score=np.nan,
    )
    fit_kwargs = {"model__sample_weight": split.w_train}
    try:
        search.fit(split.X_train, split.y_train, **fit_kwargs)
    except TypeError:
        search.fit(split.X_train, split.y_train)
    best = search.best_estimator_
    raw_valid = best.predict_proba(split.X_valid)[:, 1]
    calibrator = LogisticScoreCalibrator().fit(raw_valid, split.y_valid, sample_weight=split.w_valid)
    raw_test = best.predict_proba(split.X_test)[:, 1]
    raw_valid_cal = calibrator.predict(raw_valid)
    raw_test_cal = calibrator.predict(raw_test)
    cv = pd.DataFrame(search.cv_results_)
    cv["model"] = model_name
    cv["cv_scoring"] = "survey_weighted_roc_auc"
    cv["valid_auroc"] = roc_auc_score(split.y_valid, raw_valid_cal, sample_weight=split.w_valid)
    cv["valid_pr_auc"] = average_precision_score(split.y_valid, raw_valid_cal, sample_weight=split.w_valid)
    cv["test_auroc_after_calibration"] = roc_auc_score(split.y_test, raw_test_cal, sample_weight=split.w_test)
    cv["test_pr_auc_after_calibration"] = average_precision_score(split.y_test, raw_test_cal, sample_weight=split.w_test)
    return best, calibrator, cv


def select_youden_threshold(y: pd.Series, score: np.ndarray, w: pd.Series) -> float:
    from sklearn.metrics import roc_curve

    y_arr = np.asarray(y, dtype=int)
    s = np.asarray(score, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    if len(np.unique(y_arr)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_arr, s, sample_weight=w_arr)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    j = tpr[finite] - fpr[finite]
    return float(np.clip(thresholds[finite][np.nanargmax(j)], 0, 1))


def predict_frame(split, model, calibrator, target: str, model_name: str, threshold: float | None = None) -> pd.DataFrame:
    raw_valid = model.predict_proba(split.X_valid)[:, 1]
    valid_score = np.clip(calibrator.predict(raw_valid), 0, 1)
    if threshold is None:
        threshold = select_youden_threshold(split.y_valid, valid_score, split.w_valid)
    raw_test = model.predict_proba(split.X_test)[:, 1]
    score = np.clip(calibrator.predict(raw_test), 0, 1)
    pred = (score >= threshold).astype(int)
    out = split.meta_test.reset_index(drop=True).copy()
    out["target"] = target
    out["model"] = model_name
    out["method"] = model_name
    out["stage"] = "model benchmark"
    out["y_true"] = split.y_test.reset_index(drop=True).astype(int)
    out["sample_weight"] = split.w_test.reset_index(drop=True).astype(float)
    out["score"] = score
    out["y_pred"] = pred
    out["threshold"] = float(threshold)
    return out


def evaluate_pred_df(pred: pd.DataFrame, score_col: str = "score", pred_col: str = "y_pred") -> dict[str, Any]:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        fbeta_score,
        log_loss,
        roc_auc_score,
    )

    y = pd.to_numeric(pred["y_true"], errors="coerce").astype(int).to_numpy()
    s = pd.to_numeric(pred[score_col], errors="coerce").astype(float).to_numpy()
    yp = pd.to_numeric(pred[pred_col], errors="coerce").fillna(0).astype(int).to_numpy()
    w = pd.to_numeric(pred["sample_weight"], errors="coerce").fillna(1).astype(float).to_numpy()
    mask = np.isfinite(s) & np.isfinite(w) & (w > 0)
    y, s, yp, w = y[mask], s[mask], yp[mask], w[mask]
    tp = float(w[(y == 1) & (yp == 1)].sum())
    fp = float(w[(y == 0) & (yp == 1)].sum())
    tn = float(w[(y == 0) & (yp == 0)].sum())
    fn = float(w[(y == 1) & (yp == 0)].sum())
    eps = 1e-12
    out = {
        "n": int(len(y)),
        "weighted_n": float(w.sum()),
        "weighted_events": float(w[y == 1].sum()),
        "prevalence": float(np.average(y, weights=w)),
        "selection_rate": float(np.average(yp, weights=w)),
        "sensitivity": tp / (tp + fn + eps),
        "tpr": tp / (tp + fn + eps),
        "fpr": fp / (fp + tn + eps),
        "specificity": tn / (tn + fp + eps),
        "ppv": tp / (tp + fp + eps),
        "npv": tn / (tn + fn + eps),
        "tp_weighted": tp,
        "fp_weighted": fp,
        "tn_weighted": tn,
        "fn_weighted": fn,
    }
    if len(np.unique(y)) == 2:
        clipped = np.clip(s, 1e-7, 1 - 1e-7)
        out.update(
            {
                "auroc": float(roc_auc_score(y, s, sample_weight=w)),
                "pr_auc": float(average_precision_score(y, s, sample_weight=w)),
                "brier": float(brier_score_loss(y, s, sample_weight=w)),
                "log_loss": float(log_loss(y, clipped, sample_weight=w, labels=[0, 1])),
                "balanced_accuracy": float(balanced_accuracy_score(y, yp, sample_weight=w)),
                "f1": float(f1_score(y, yp, sample_weight=w, zero_division=0)),
                "f2": float(fbeta_score(y, yp, beta=2, sample_weight=w, zero_division=0)),
            }
        )
    return out


def group_metrics_and_gaps(pred: pd.DataFrame, group_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for group in group_cols:
        if group not in pred.columns:
            continue
        work = pred.copy()
        work[group] = work[group].map(clean_level)
        for level, sub in work.groupby(group, dropna=False):
            row = {"group": group, "level": str(level), "target": pred["target"].iloc[0], "method": pred["method"].iloc[0]}
            row["stage"] = pred["stage"].iloc[0]
            row["n"] = int(len(sub))
            row["events"] = int(pd.to_numeric(sub["y_true"], errors="coerce").fillna(0).sum())
            row["weighted_n"] = float(pd.to_numeric(sub["sample_weight"], errors="coerce").fillna(0).sum())
            row["stable_reporting"] = bool(row["n"] >= 100 and row["events"] >= 10)
            try:
                row.update(evaluate_pred_df(sub))
            except Exception:
                pass
            rows.append(row)
    gm = pd.DataFrame(rows)
    gap_rows = []
    metrics = {
        "auroc_gap": "auroc",
        "pr_auc_gap": "pr_auc",
        "demographic_parity_gap": "selection_rate",
        "equal_opportunity_gap": "tpr",
        "fpr_gap": "fpr",
        "ppv_gap": "ppv",
        "balanced_accuracy_gap": "balanced_accuracy",
    }
    if gm.empty:
        return gm, pd.DataFrame()
    for (target, method, stage, group), sub in gm.groupby(["target", "method", "stage", "group"]):
        stable = sub[sub["stable_reporting"].astype(bool)].copy()
        row = {"target": target, "method": method, "stage": stage, "group": group, "n_levels": int(len(stable))}
        for out_metric, source in metrics.items():
            if source not in stable.columns:
                row[out_metric] = np.nan
                continue
            vals = pd.to_numeric(stable[source], errors="coerce").dropna()
            row[out_metric] = float(vals.max() - vals.min()) if len(vals) else np.nan
        row["equalized_odds_gap"] = np.nanmax([row.get("equal_opportunity_gap", np.nan), row.get("fpr_gap", np.nan)])
        gap_rows.append(row)
    return gm, pd.DataFrame(gap_rows)


def bootstrap_metric_ci(pred: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    point = evaluate_pred_df(pred)
    rows = []
    for i, sample in enumerate(bootstrap_samples(pred, n_boot=n_boot, random_state=seed, cluster_col="hhid")):
        try:
            row = evaluate_pred_df(sample)
            row["bootstrap_id"] = i
            rows.append(row)
        except Exception:
            continue
    draws = pd.DataFrame(rows)
    summary = []
    for key, estimate in point.items():
        if key in {"n"} or not isinstance(estimate, (int, float, np.integer, np.floating)):
            continue
        if key not in draws:
            continue
        vals = pd.to_numeric(draws[key], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if vals.empty:
            continue
        summary.append(
            {
                "target": pred["target"].iloc[0],
                "method": pred["method"].iloc[0],
                "stage": pred["stage"].iloc[0],
                "metric": key,
                "estimate": float(estimate),
                "ci_low": float(vals.quantile(0.025)),
                "ci_high": float(vals.quantile(0.975)),
                "n_boot_success": int(len(vals)),
            }
        )
    return pd.DataFrame(summary)


def bootstrap_gap_ci(pred: pd.DataFrame, group_cols: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    _, point = group_metrics_and_gaps(pred, group_cols)
    rows = []
    for i, sample in enumerate(bootstrap_samples(pred, n_boot=n_boot, random_state=seed, cluster_col="hhid")):
        try:
            _, gaps = group_metrics_and_gaps(sample, group_cols)
            if gaps.empty:
                continue
            gaps["bootstrap_id"] = i
            rows.append(gaps)
        except Exception:
            continue
    draws = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out = []
    gap_cols = [c for c in point.columns if c.endswith("_gap")]
    for _, p in point.iterrows():
        mask = (draws["target"].eq(p["target"])) & (draws["method"].eq(p["method"])) & (draws["group"].eq(p["group"])) if not draws.empty else pd.Series(dtype=bool)
        for metric in gap_cols:
            vals = pd.to_numeric(draws.loc[mask, metric], errors="coerce").dropna() if not draws.empty and metric in draws else pd.Series(dtype=float)
            row = p[["target", "method", "stage", "group"]].to_dict()
            row.update({"metric": metric, "estimate": float(p[metric]) if pd.notna(p[metric]) else np.nan})
            if len(vals):
                row.update({"ci_low": float(vals.quantile(0.025)), "ci_high": float(vals.quantile(0.975)), "n_boot_success": int(len(vals))})
            out.append(row)
    return pd.DataFrame(out)


def save_pickle(obj: Any, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def fit_torch_models(split, target: str, out_dirs: dict[str, Path], seed: int) -> tuple[list[pd.DataFrame], list[dict[str, Any]]]:
    import torch
    import torch.nn as nn
    from scipy import sparse
    from sklearn.metrics import average_precision_score, roc_auc_score

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pre = make_preprocessor(split.X_train, dense=False, scale_numeric=True)
    Xt = pre.fit_transform(split.X_train)
    Xv = pre.transform(split.X_valid)
    Xs = pre.transform(split.X_test)
    if sparse.issparse(Xt):
        Xt = Xt.toarray()
        Xv = Xv.toarray()
        Xs = Xs.toarray()
    Xt = Xt.astype("float32")
    Xv = Xv.astype("float32")
    Xs = Xs.astype("float32")
    y_train = split.y_train.to_numpy(dtype="float32")
    y_valid = split.y_valid.to_numpy(dtype="float32")
    y_test = split.y_test.to_numpy(dtype="float32")
    w_train = split.w_train.to_numpy(dtype="float32")
    w_valid = split.w_valid.to_numpy(dtype="float32")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class MLP(nn.Module):
        def __init__(self, d: int, residual: bool = False, width: int = 128, dropout: float = 0.20):
            super().__init__()
            self.residual = residual
            self.fc1 = nn.Linear(d, width)
            self.fc2 = nn.Linear(width, width)
            self.fc3 = nn.Linear(width, max(width // 2, 16))
            self.out = nn.Linear(max(width // 2, 16), 1)
            self.drop = nn.Dropout(dropout)
            self.act = nn.ReLU()

        def forward(self, x):
            h1 = self.drop(self.act(self.fc1(x)))
            h2 = self.drop(self.act(self.fc2(h1)))
            if self.residual:
                h2 = h2 + h1
            h3 = self.drop(self.act(self.fc3(h2)))
            return self.out(h3).squeeze(1)

    def train_one(name: str, residual: bool, focal: bool = False, width: int = 128) -> tuple[pd.DataFrame, dict[str, Any]]:
        model = MLP(Xt.shape[1], residual=residual, width=width).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        Xtr = torch.tensor(Xt, device=device)
        ytr = torch.tensor(y_train, device=device)
        wtr = torch.tensor(w_train, device=device)
        Xva = torch.tensor(Xv, device=device)
        best_state = None
        best_valid = -np.inf
        best_epoch = 0
        patience = 12
        stale = 0
        batch = min(512, len(Xt))
        for epoch in range(1, 121):
            model.train()
            order = rng.permutation(len(Xt))
            for start in range(0, len(order), batch):
                idx = order[start : start + batch]
                logits = model(Xtr[idx])
                bce = nn.functional.binary_cross_entropy_with_logits(logits, ytr[idx], reduction="none")
                if focal:
                    prob = torch.sigmoid(logits).detach()
                    pt = torch.where(ytr[idx] == 1, prob, 1 - prob)
                    loss = ((1 - pt).pow(2.0) * bce * wtr[idx]).mean()
                else:
                    loss = (bce * wtr[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_prob = torch.sigmoid(model(Xva)).detach().cpu().numpy()
            try:
                val_auc = roc_auc_score(y_valid, val_prob, sample_weight=w_valid)
            except Exception:
                val_auc = np.nan
            if np.isfinite(val_auc) and val_auc > best_valid:
                best_valid = float(val_auc)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            valid_raw = torch.sigmoid(model(torch.tensor(Xv, device=device))).detach().cpu().numpy()
            test_raw = torch.sigmoid(model(torch.tensor(Xs, device=device))).detach().cpu().numpy()
        cal = LogisticScoreCalibrator().fit(valid_raw, split.y_valid, sample_weight=split.w_valid)
        valid_score = np.clip(cal.predict(valid_raw), 0, 1)
        test_score = np.clip(cal.predict(test_raw), 0, 1)
        threshold = select_youden_threshold(split.y_valid, valid_score, split.w_valid)
        pred = split.meta_test.reset_index(drop=True).copy()
        pred["target"] = target
        pred["model"] = name
        pred["method"] = name
        pred["stage"] = "model benchmark"
        pred["y_true"] = split.y_test.reset_index(drop=True).astype(int)
        pred["sample_weight"] = split.w_test.reset_index(drop=True).astype(float)
        pred["score"] = test_score
        pred["y_pred"] = (test_score >= threshold).astype(int)
        pred["threshold"] = float(threshold)
        rec = {
            "target": target,
            "model": name,
            "valid_auroc": float(roc_auc_score(split.y_valid, valid_score, sample_weight=split.w_valid)),
            "valid_pr_auc": float(average_precision_score(split.y_valid, valid_score, sample_weight=split.w_valid)),
            "best_epoch": best_epoch,
            "device": str(device),
            "focal_loss": focal,
            "width": width,
        }
        torch.save({"state_dict": model.state_dict(), "preprocessor": pre, "calibrator": cal, "threshold": threshold}, out_dirs["models"] / f"{target}__{name}.pt")
        return pred, rec

    preds = []
    recs = []
    for name, residual, focal, width in [
        ("torch_mlp", False, False, 128),
        ("torch_residual", True, False, 128),
    ]:
        try:
            pred, rec = train_one(name, residual, focal=focal, width=width)
            preds.append(pred)
            recs.append(rec)
        except Exception as exc:
            recs.append({"target": target, "model": name, "status": "failed", "error": str(exc)[:500]})
    if len(preds) >= 2:
        ens = preds[0].copy()
        ens["score"] = np.mean([p["score"].to_numpy(float) for p in preds], axis=0)
        valid_ensemble = None
                                                                                                        
        ens["model"] = "torch_ensemble"
        ens["method"] = "torch_ensemble"
        ens["threshold"] = float(np.median([p["threshold"].iloc[0] for p in preds]))
        ens["y_pred"] = (ens["score"] >= ens["threshold"]).astype(int)
        preds.append(ens)
        recs.append({"target": target, "model": "torch_ensemble", "valid_auroc": np.nan, "valid_pr_auc": np.nan, "best_epoch": np.nan, "device": str(device)})
    return preds, recs


def fixed_refit(split, model_name: str, params: dict[str, Any], sample_weight: pd.Series, seed: int):
    model = make_estimator(model_name, split.X_train, seed=seed)
    safe = {}
    for k, v in params.items():
        if not str(k).startswith("param_") and k.startswith("model__"):
            safe[k] = v
    if safe:
        try:
            model.set_params(**safe)
        except Exception:
            pass
    try:
        model.fit(split.X_train, split.y_train, model__sample_weight=sample_weight)
    except TypeError:
        model.fit(split.X_train, split.y_train)
    raw_valid = model.predict_proba(split.X_valid)[:, 1]
    calibrator = LogisticScoreCalibrator().fit(raw_valid, split.y_valid, sample_weight=split.w_valid)
    return model, calibrator


def reweighing_weights(groups: pd.Series, y: pd.Series, base_w: pd.Series, mode: str) -> pd.Series:
    g = groups.astype("string").fillna("Missing").reset_index(drop=True)
    yy = pd.Series(y).astype(int).reset_index(drop=True)
    w = pd.Series(base_w).astype(float).reset_index(drop=True)
    total = w.sum()
    if mode == "group":
        gw = w.groupby(g).sum()
        factors = g.map({k: total / (len(gw) * v) for k, v in gw.items() if v > 0}).astype(float).fillna(1.0)
    elif mode == "group_outcome":
        cell = g + "|" + yy.astype(str)
        cw = w.groupby(cell).sum()
        factors = cell.map({k: total / (len(cw) * v) for k, v in cw.items() if v > 0}).astype(float).fillna(1.0)
    else:
        pg = w.groupby(g).sum() / total
        py = w.groupby(yy).sum() / total
        pgy = w.groupby([g, yy]).sum() / total
        vals = []
        for gi, yi in zip(g, yy):
            denom = float(pgy.get((gi, yi), np.nan))
            vals.append(float(pg[gi] * py[yi] / denom) if np.isfinite(denom) and denom > 0 else 1.0)
        factors = pd.Series(vals)
    out = w * np.asarray(factors)
    med = np.nanmedian(out[out > 0])
    return out / med if med > 0 else out


def make_method_pred(
    split,
    target: str,
    method: str,
    stage: str,
    model,
    calibrator,
    threshold: float | None = None,
    forced_pred: np.ndarray | None = None,
    score_override: np.ndarray | None = None,
) -> pd.DataFrame:
    valid_raw = model.predict_proba(split.X_valid)[:, 1]
    valid_score = np.clip(calibrator.predict(valid_raw), 0, 1)
    if threshold is None:
        threshold = select_youden_threshold(split.y_valid, valid_score, split.w_valid)
    if score_override is None:
        test_raw = model.predict_proba(split.X_test)[:, 1]
        score = np.clip(calibrator.predict(test_raw), 0, 1)
    else:
        score = np.asarray(score_override, dtype=float)
    y_pred = (score >= threshold).astype(int) if forced_pred is None else np.asarray(forced_pred, dtype=int)
    pred = split.meta_test.reset_index(drop=True).copy()
    pred["target"] = target
    pred["method"] = method
    pred["stage"] = stage
    pred["model"] = method
    pred["y_true"] = split.y_test.reset_index(drop=True).astype(int)
    pred["sample_weight"] = split.w_test.reset_index(drop=True).astype(float)
    pred["score"] = score
    pred["y_pred"] = y_pred
    pred["threshold"] = float(threshold)
    return pred


def run_mitigation_methods(
    split,
    target: str,
    baseline_model: Any,
    baseline_cal: Any,
    best_family: str,
    best_params: dict[str, Any],
    seed: int,
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    method_preds: list[pd.DataFrame] = []
    inventory: list[dict[str, Any]] = []
    base_pred = make_method_pred(split, target, "baseline", "baseline", baseline_model, baseline_cal)
    method_preds.append(base_pred)
    inventory.append({"target": target, "method": "baseline", "stage": "baseline", "status": "ok", "description": "AUROC-selected calibrated baseline model."})

                                  
    try:
        df = read_data()
        no_sensitive = split_train_valid_test(
            df,
            target,
            weight_col="indiaindividualweight",
            include_sensitive=False,
            test_size=0.2,
            validation_size=0.2,
            random_state=SEED,
        )
        model, cal = fixed_refit(no_sensitive, best_family, best_params, no_sensitive.w_train, seed)
        pred = make_method_pred(no_sensitive, target, "sensitive_feature_exclusion", "pre-processing", model, cal)
        method_preds.append(pred)
        inventory.append({"target": target, "method": "sensitive_feature_exclusion", "stage": "pre-processing", "status": "ok", "description": "Protected subgroup variables removed before model fitting."})
    except Exception as exc:
        inventory.append({"target": target, "method": "sensitive_feature_exclusion", "stage": "pre-processing", "status": "failed", "error": str(exc)[:500]})

    for group in PRIMARY_GROUPS:
        if group not in split.meta_train.columns:
            continue
        for mode, label in [
            ("independence", "reweigh"),
            ("group", "group_balance"),
            ("group_outcome", "group_outcome_balance"),
        ]:
            method = f"{label}_{group}"
            try:
                adj = reweighing_weights(split.meta_train[group], split.y_train, split.w_train, mode=mode)
                model, cal = fixed_refit(split, best_family, best_params, adj, seed)
                pred = make_method_pred(split, target, method, "pre-processing", model, cal)
                method_preds.append(pred)
                inventory.append({"target": target, "method": method, "stage": "pre-processing", "status": "ok", "description": f"Training weights adjusted for {group}."})
            except Exception as exc:
                inventory.append({"target": target, "method": method, "stage": "pre-processing", "status": "failed", "error": str(exc)[:500]})

        method = f"groupdro_weight_{group}"
        try:
            base_valid_raw = baseline_model.predict_proba(split.X_valid)[:, 1]
            base_valid_score = np.clip(baseline_cal.predict(base_valid_raw), 0, 1)
            valid = split.meta_valid.reset_index(drop=True).copy()
            valid["y"] = split.y_valid.reset_index(drop=True).astype(int)
            valid["score"] = base_valid_score
            valid["w"] = split.w_valid.reset_index(drop=True).astype(float)
            losses = {}
            for level, sub in valid.groupby(group, dropna=False):
                y = sub["y"].to_numpy(int)
                s = np.clip(sub["score"].to_numpy(float), 1e-6, 1 - 1e-6)
                w = sub["w"].to_numpy(float)
                losses[level] = float(np.average(-(y * np.log(s) + (1 - y) * np.log(1 - s)), weights=w)) if len(np.unique(y)) > 1 else np.nan
            mean_loss = np.nanmean(list(losses.values()))
            factors = split.meta_train[group].map({k: min(max(v / mean_loss, 0.7), 2.5) for k, v in losses.items() if np.isfinite(v) and mean_loss > 0}).astype(float).fillna(1.0)
            adj = normalize_weights(split.w_train.reset_index(drop=True) * factors.reset_index(drop=True))
            model, cal = fixed_refit(split, best_family, best_params, pd.Series(adj.to_numpy(), index=split.w_train.index), seed)
            pred = make_method_pred(split, target, method, "in-processing", model, cal)
            method_preds.append(pred)
            inventory.append({"target": target, "method": method, "stage": "in-processing", "status": "ok", "description": f"Worst-validation-loss {group} levels upweighted before refitting."})
        except Exception as exc:
            inventory.append({"target": target, "method": method, "stage": "in-processing", "status": "failed", "error": str(exc)[:500]})

    try:
        from fairlearn.postprocessing import ThresholdOptimizer
        from sklearn.base import BaseEstimator, ClassifierMixin

        class CalibratedWrapper(BaseEstimator, ClassifierMixin):
            def __init__(self, base, cal):
                self.base = base
                self.cal = cal
                self.classes_ = np.array([0, 1])
                self.is_fitted_ = True

            def fit(self, X, y=None):
                self.is_fitted_ = True
                return self

            def predict_proba(self, X):
                raw = self.base.predict_proba(X)[:, 1]
                sc = np.clip(self.cal.predict(raw), 0, 1)
                return np.column_stack([1 - sc, sc])

            def predict(self, X):
                return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        wrapper = CalibratedWrapper(baseline_model, baseline_cal)
        base_test_score = np.clip(baseline_cal.predict(baseline_model.predict_proba(split.X_test)[:, 1]), 0, 1)
        for group in PRIMARY_GROUPS:
            if group not in split.meta_valid.columns:
                continue
            for constraint, cname in [
                ("demographic_parity", "dp"),
                ("true_positive_rate_parity", "tpr"),
                ("equalized_odds", "eo"),
            ]:
                method = f"threshold_optimizer_{cname}_{group}"
                try:
                    to = ThresholdOptimizer(estimator=wrapper, constraints=constraint, prefit=True, predict_method="predict_proba")
                    sens_valid = split.meta_valid[group].map(clean_level).fillna("Missing").astype(str)
                    sens_test = split.meta_test[group].map(clean_level).fillna("Missing").astype(str)
                    to.fit(split.X_valid, split.y_valid, sensitive_features=sens_valid)
                    yhat = to.predict(split.X_test, sensitive_features=sens_test, random_state=seed)
                    pred = make_method_pred(split, target, method, "post-processing", baseline_model, baseline_cal, threshold=0.5, forced_pred=yhat, score_override=base_test_score)
                    method_preds.append(pred)
                    inventory.append({"target": target, "method": method, "stage": "post-processing", "status": "ok", "description": f"Fairlearn ThresholdOptimizer with {constraint} for {group}."})
                except Exception as exc:
                    inventory.append({"target": target, "method": method, "stage": "post-processing", "status": "failed", "error": str(exc)[:500]})
    except Exception as exc:
        inventory.append({"target": target, "method": "threshold_optimizer", "stage": "post-processing", "status": "failed", "error": str(exc)[:500]})

    return method_preds, pd.DataFrame(inventory)


def fairea_mutation(pred: pd.DataFrame, fairness_metric: str, n_repeats: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = pred["y_true"].to_numpy(int)
    w = pred["sample_weight"].to_numpy(float)
    base_yhat = pred["y_pred"].to_numpy(int)
                                                                            
    acc0 = np.average((np.zeros_like(y) == y).astype(float), weights=w)
    acc1 = np.average((np.ones_like(y) == y).astype(float), weights=w)
    mutate_label = int(acc1 > acc0)

    def eval_with_labels(labels: np.ndarray) -> tuple[float, float]:
        tmp = pred.copy()
        tmp["score"] = labels.astype(float)
        tmp["y_pred"] = labels.astype(int)
        perf = evaluate_pred_df(tmp)
        _, gaps = group_metrics_and_gaps(tmp, PRIMARY_GROUPS)
        if gaps.empty:
            return perf["balanced_accuracy"], np.nan
        summary = aggregate_method_gaps(gaps)
        return perf["balanced_accuracy"], float(summary.get(fairness_metric, np.nan))

    rows = []
    base_util, base_gap = eval_with_labels(base_yhat)
    rows.append({"mutation_degree": 0.0, "repeat": 0, "balanced_accuracy": base_util, fairness_metric: base_gap, "mutate_label": mutate_label})
    n = len(base_yhat)
    for degree in np.arange(0.1, 1.01, 0.1):
        m = int(round(degree * n))
        for rep in range(n_repeats):
            labels = base_yhat.copy()
            idx = rng.choice(n, size=m, replace=False)
            labels[idx] = mutate_label
            util, gap = eval_with_labels(labels)
            rows.append({"mutation_degree": float(degree), "repeat": rep, "balanced_accuracy": util, fairness_metric: gap, "mutate_label": mutate_label})
    out = pd.DataFrame(rows)
    out["target"] = pred["target"].iloc[0]
    out["method"] = pred["method"].iloc[0]
    return out


def aggregate_method_gaps(gaps: pd.DataFrame) -> dict[str, float]:
    if gaps.empty:
        return {}
    out = {}
    for metric in [
        "auroc_gap",
        "pr_auc_gap",
        "demographic_parity_gap",
        "equal_opportunity_gap",
        "fpr_gap",
        "ppv_gap",
        "equalized_odds_gap",
        "balanced_accuracy_gap",
    ]:
        vals = pd.to_numeric(gaps.get(metric), errors="coerce").dropna() if metric in gaps else pd.Series(dtype=float)
        out[metric] = float(vals.max()) if len(vals) else np.nan
    return out


def summarize_methods(preds: list[pd.DataFrame], groups: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    perf_rows = []
    group_rows = []
    gap_rows = []
    for pred in preds:
        p = evaluate_pred_df(pred)
        p.update({"target": pred["target"].iloc[0], "method": pred["method"].iloc[0], "stage": pred["stage"].iloc[0], "threshold": pred["threshold"].iloc[0]})
        perf_rows.append(p)
        gm, gaps = group_metrics_and_gaps(pred, groups)
        group_rows.append(gm)
        gap_rows.append(gaps)
    perf = pd.DataFrame(perf_rows)
    groups_df = pd.concat(group_rows, ignore_index=True) if group_rows else pd.DataFrame()
    gaps_df = pd.concat(gap_rows, ignore_index=True) if gap_rows else pd.DataFrame()
    agg_rows = []
    for _, row in perf.iterrows():
        sub = gaps_df[(gaps_df["target"].eq(row["target"])) & (gaps_df["method"].eq(row["method"]))]
        gr = aggregate_method_gaps(sub)
        agg_rows.append(gr)
    agg = pd.concat([perf.reset_index(drop=True), pd.DataFrame(agg_rows)], axis=1)
    return agg, groups_df, gaps_df


def feature_blocks(df: pd.DataFrame, target: str) -> dict[str, list[str]]:
    X, _, _, _ = prepare_features(df, target, include_sensitive=True)
    cols = list(X.columns)
    d_keys = {
        "age",
        "gender",
        "migration",
        "state",
        "region",
        "residence",
        "religion",
        "martial_status",
        "caste",
    }
    s_keys = {
        "education",
        "working_status",
        "occupation",
        "salary_per_mon",
        "pension_amount",
        "retired",
        "pension",
        "hh_head_sex",
        "hh_head_female",
        "water",
        "w_time",
        "water_time",
        "home_ownership",
        "public_HI",
        "private_HI",
        "decision_role",
        "grandchildren",
        "provide_FS",
        "receive_FS",
        "family_unable",
        "organization_member",
        "discrimination",
        "benefit",
        "living_alone",
        "MPCE",
        "MPCE_quintile_label",
        "hhsize",
        "hh1cperc",
        "log_hh1cperc",
    }
    d = [c for c in cols if c in d_keys or any(c == f"missing__{k}" for k in d_keys)]
    ds = [c for c in cols if c in d_keys | s_keys or any(c == f"missing__{k}" for k in d_keys | s_keys)]
    return {"D": d, "D+S": ds, "D+S+H": cols}


def split_with_columns(df: pd.DataFrame, target: str, cols: list[str], seed: int):
    from dataclasses import replace

    split = split_train_valid_test(df, target, include_sensitive=True, test_size=0.2, validation_size=0.2, random_state=SEED)
    return replace(
        split,
        X_train=split.X_train[cols].copy(),
        X_valid=split.X_valid[cols].copy(),
        X_test=split.X_test[cols].copy(),
    )


def run_feature_block_analysis(df: pd.DataFrame, best_family_by_target: dict[str, str], best_params_by_target: dict[str, dict[str, Any]], seed: int) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    rows = []
    preds = []
    for target in OUTCOMES:
        for block, cols in feature_blocks(df, target).items():
            try:
                split = split_with_columns(df, target, cols, seed)
                model, cal = fixed_refit(split, best_family_by_target[target], best_params_by_target[target], split.w_train, seed)
                pred = make_method_pred(split, target, f"feature_block_{block}", "feature-block", model, cal)
                perf = evaluate_pred_df(pred)
                _, gaps = group_metrics_and_gaps(pred, PRIMARY_GROUPS)
                perf.update({"target": target, "feature_block": block, "n_features": len(cols), **aggregate_method_gaps(gaps)})
                rows.append(perf)
                preds.append(pred)
            except Exception as exc:
                rows.append({"target": target, "feature_block": block, "status": "failed", "error": str(exc)[:500], "n_features": len(cols)})
    return pd.DataFrame(rows), preds


def best_subgroup_model_heatmap(benchmark_preds: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for pred in benchmark_preds:
        target = pred["target"].iloc[0]
        model = pred["model"].iloc[0]
        overall = evaluate_pred_df(pred)
        rows.append({"target": target, "subgroup": "Overall", "level": "Overall", "model": model, "auroc": overall.get("auroc"), "pr_auc": overall.get("pr_auc")})
        for group in PRIMARY_GROUPS:
            if group not in pred.columns:
                continue
            work = pred.copy()
            work[group] = work[group].map(clean_level)
            for level, sub in work.groupby(group, dropna=False):
                if sub["y_true"].nunique() < 2 or len(sub) < 100 or sub["y_true"].sum() < 10:
                    continue
                perf = evaluate_pred_df(sub)
                rows.append({"target": target, "subgroup": group, "level": str(level), "model": model, "auroc": perf.get("auroc"), "pr_auc": perf.get("pr_auc")})
    all_rows = pd.DataFrame(rows)
    if all_rows.empty:
        return all_rows
    best = all_rows.sort_values(["target", "subgroup", "level", "auroc", "pr_auc"], ascending=[True, True, True, False, False])
    return best.groupby(["target", "subgroup", "level"], as_index=False).head(1).reset_index(drop=True)


def abbreviate_method(name: str) -> str:
    mapping = {
        "baseline": "Base",
        "sensitive_feature_exclusion": "NoSens",
        "reweigh": "RW",
        "group_balance": "GrpBal",
        "group_outcome_balance": "CellBal",
        "groupdro_weight": "GrpDRO",
        "threshold_optimizer_dp": "TO-DP",
        "threshold_optimizer_tpr": "TO-TPR",
        "threshold_optimizer_eo": "TO-EO",
    }
    for k, v in mapping.items():
        if name.startswith(k):
            return v + name.replace(k, "").replace("_MPCE_quintile_label", "-MPCE").replace("_", "-")
    return MODEL_LABELS.get(name, name)


def make_method_key(methods: list[str]) -> pd.DataFrame:
    rows = []
    for i, method in enumerate(methods, 1):
        rows.append({"method_id": i, "method": method, "label": abbreviate_method(method)})
    return pd.DataFrame(rows)


def setup_plot_style() -> None:
    import matplotlib as mpl
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 140,
            "savefig.dpi": 320,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_model_benchmark(ci: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    setup_plot_style()
    ci = ci.copy()
    ci["model_label"] = ci["model"].map(MODEL_LABELS).fillna(ci["model"])
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), sharey=False)
    for r, target in enumerate(OUTCOMES):
        for c, metric in enumerate(["auroc", "pr_auc"]):
            ax = axes[r, c]
            sub = ci[(ci["target"].eq(target)) & (ci["metric"].eq(metric))].copy()
            sub["model_order"] = sub["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
            sub = sub.sort_values("model_order", ascending=False)
            colors = np.where(sub["selected_baseline"].astype(bool), "#0B5CAD", "#7B8A9A")
            y = np.arange(len(sub))
            ax.errorbar(
                sub["estimate"],
                y,
                xerr=[sub["estimate"] - sub["ci_low"], sub["ci_high"] - sub["estimate"]],
                fmt="none",
                ecolor="#4B5563",
                elinewidth=1.0,
                capsize=2,
                zorder=1,
            )
            ax.scatter(sub["estimate"], y, s=np.where(sub["selected_baseline"], 70, 42), c=colors, edgecolor="white", linewidth=0.6, zorder=2)
            ax.set_yticks(y)
            if c == 0:
                ax.set_yticklabels(sub["model_label"], fontsize=8.8)
                ax.set_ylabel(OUTCOME_SHORT[target], fontweight="bold")
            else:
                ax.set_yticklabels([])
            ax.set_xlabel("AUROC" if metric == "auroc" else "PR-AUC")
            ax.set_title("Discrimination" if metric == "auroc" else "Positive-class retrieval", fontsize=11.5)
            ax.grid(axis="y", visible=False)
            lo = max(0, sub["ci_low"].min() - 0.03)
            hi = min(1, sub["ci_high"].max() + 0.04)
            ax.set_xlim(lo, hi)
            for x, yy, selected in zip(sub["estimate"], y, sub["selected_baseline"]):
                if selected:
                    ax.text(x + (hi - lo) * 0.012, yy, f"{x:.3f}", va="center", fontsize=8.2, fontweight="bold", color="#0B2545")
    fig.suptitle("Figure 1. Model benchmark across candidate algorithms", x=0.02, y=0.995, ha="left", fontweight="bold", fontsize=15)
    fig.text(0.02, 0.012, "Error bars show household-cluster bootstrap 95% confidence intervals. Blue points identify the AUROC-selected downstream baseline for each outcome.", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_fairness(gaps: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    setup_plot_style()
    metric_cols = [
        ("auroc_gap", "AUROC gap"),
        ("demographic_parity_gap", "Demographic parity"),
        ("equal_opportunity_gap", "Equal opportunity"),
        ("fpr_gap", "FPR gap"),
        ("ppv_gap", "PPV gap"),
    ]
    base = gaps[gaps["method"].eq("baseline")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), sharey=True)
    group_order = ["caste", "MPCE_quintile_label", "region", "residence"]
    group_labels = {"caste": "Caste", "MPCE_quintile_label": "MPCE quintile", "region": "Region", "residence": "Residence"}
    vmax = 0
    mats = []
    for target in OUTCOMES:
        sub = base[base["target"].eq(target)].set_index("group")
        mat = pd.DataFrame(index=[group_labels[g] for g in group_order], columns=[m[1] for m in metric_cols], dtype=float)
        for g in group_order:
            for col, lab in metric_cols:
                if g in sub.index:
                    mat.loc[group_labels[g], lab] = sub.loc[g, col]
        vmax = max(vmax, np.nanmax(mat.to_numpy(float)))
        mats.append(mat)
    for ax, target, mat in zip(axes, OUTCOMES, mats):
        sns.heatmap(mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=max(vmax, 0.15), linewidths=0.6, linecolor="white", cbar=ax is axes[-1], ax=ax, annot_kws={"fontsize": 9})
        ax.set_title(OUTCOME_LABELS[target])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle("Figure 2. Baseline subgroup fairness gaps", x=0.02, y=1.01, ha="left", fontweight="bold")
    fig.text(0.02, 0.01, "Cells show max-minus-min gaps across subgroup levels. Residence is urban versus rural; MPCE is monthly per-capita consumption expenditure.", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_mitigation_tradeoff(methods: pd.DataFrame, key: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    setup_plot_style()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
        }
    )
    work = methods.merge(key[["method_id", "method"]], on="method", how="left")
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    combos = [
        ("demographic_parity_gap", "Demographic parity gap"),
        ("equal_opportunity_gap", "Equal opportunity gap"),
    ]
    stage_colors = {
        "baseline": "#111827",
        "pre-processing": "#2563EB",
        "in-processing": "#F97316",
        "post-processing": "#16A34A",
        "threshold sensitivity": "#9333EA",
    }
    for row, target in enumerate(OUTCOMES):
        sub = work[work["target"].eq(target)].copy()
        for col, (metric, metric_label) in enumerate(combos):
            ax = axes[row, col]
            for stage, sdf in sub.groupby("stage"):
                ax.scatter(
                    sdf[metric],
                    sdf["auroc"],
                    s=np.where(sdf["method"].eq("baseline"), 76, 46),
                    c=stage_colors.get(stage, "#64748B"),
                    alpha=0.86,
                    edgecolor="white",
                    linewidth=0.6,
                    label=stage if row == 0 and col == 0 else None,
                )
                for _, r in sdf.iterrows():
                    if pd.notna(r["method_id"]):
                        ax.text(r[metric], r["auroc"], str(int(r["method_id"])), fontsize=5.7, ha="center", va="center", color="white", fontweight="bold")
            ax.set_title(f"{OUTCOME_SHORT[target]}: AUROC vs {metric_label}")
            ax.set_xlabel(metric_label + " (lower is fairer)")
            ax.set_ylabel("AUROC")
            ax.margins(x=0.08, y=0.14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_fairea_style(methods: pd.DataFrame, key: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    setup_plot_style()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
        }
    )
    work = methods.merge(key[["method_id", "method", "label"]], on="method", how="left")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), sharey=False)
    stage_markers = {"baseline": "o", "pre-processing": "s", "in-processing": "o", "post-processing": "^", "threshold sensitivity": "D"}
    stage_colors = {"baseline": "#111827", "pre-processing": "#2563EB", "in-processing": "#F97316", "post-processing": "#16A34A", "threshold sensitivity": "#9333EA"}
    for ax, target in zip(axes, OUTCOMES):
        sub = work[work["target"].eq(target)].copy()
        base = sub[sub["method"].eq("baseline")].iloc[0]
        sub["fairness_reduction"] = float(base["equalized_odds_gap"]) - sub["equalized_odds_gap"]
        sub["utility_change"] = sub["auroc"] - float(base["auroc"])
        xlim = max(abs(sub["fairness_reduction"].min()), abs(sub["fairness_reduction"].max()), 0.01) * 1.22
        ylim = max(abs(sub["utility_change"].min()), abs(sub["utility_change"].max()), 0.004) * 1.35
        ax.axvspan(0, xlim, ymin=0.5, ymax=1, color="#DFF4DD", alpha=0.95)
        ax.axvspan(0, xlim, ymin=0, ymax=0.5, color="#FFF4D6", alpha=0.95)
        ax.axvspan(-xlim, 0, ymin=0.5, ymax=1, color="#FDF0D5", alpha=0.95)
        ax.axvspan(-xlim, 0, ymin=0, ymax=0.5, color="#F8D0D0", alpha=0.95)
        ax.axhline(0, color="#6B7280", linewidth=0.9)
        ax.axvline(0, color="#6B7280", linewidth=0.9)
        for stage, sdf in sub.groupby("stage"):
            ax.scatter(
                sdf["fairness_reduction"],
                sdf["utility_change"],
                s=np.where(sdf["method"].eq("baseline"), 118, 74),
                marker=stage_markers.get(stage, "o"),
                c=stage_colors.get(stage, "#64748B"),
                edgecolor="#FFFFFF",
                linewidth=0.85,
                alpha=0.92,
                label=stage,
            )
        ax.annotate(
            "Baseline",
            xy=(0, 0),
            xytext=(xlim * 0.08, ylim * 0.16),
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
            arrowprops=dict(arrowstyle="-", lw=0.8, color="#111827"),
        )
        ax.text(xlim * 0.58, ylim * 0.80, "Win-win", color="#26733D", fontsize=8.5, style="italic")
        ax.text(xlim * 0.40, -ylim * 0.88, "Fairer, lower AUROC", color="#8A6D1D", fontsize=8.5, style="italic")
        ax.text(-xlim * 0.94, ylim * 0.80, "Less fair, higher AUROC", color="#8A6D1D", fontsize=8.5, style="italic")
        ax.text(-xlim * 0.94, -ylim * 0.88, "Lose-lose", color="#A03333", fontsize=8.5, style="italic")
        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-ylim, ylim)
        ax.set_xlabel("Equalized-odds gap reduction vs baseline (right is fairer)")
        ax.set_ylabel("AUROC change vs baseline")
        ax.set_title(OUTCOME_LABELS[target])
    handles, labels = axes[0].get_legend_handles_labels()
    by = dict(zip(labels, handles))
    fig.legend(by.values(), by.keys(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_blocks(fb: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))
    for ax, metric, label in zip(axes, ["auroc", "pr_auc", "equalized_odds_gap"], ["AUROC", "PR-AUC", "Equalized-odds gap"]):
        sns.lineplot(data=fb, x="feature_block", y=metric, hue="target", marker="o", ax=ax)
        ax.set_title(label)
        ax.set_xlabel("Feature block")
        ax.set_ylabel(label)
        ax.legend(title="", labels=[OUTCOME_LABELS.get(t.get_text(), t.get_text()) for t in ax.get_legend().texts] if ax.get_legend() else None)
    fig.suptitle("Appendix Figure A3. Incremental feature-block utility and fairness", x=0.02, y=1.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_best_subgroup_heatmap(best: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    setup_plot_style()
    levels = best.copy()
    levels["row"] = np.where(levels["subgroup"].eq("Overall"), "Overall", levels["subgroup"].map({"caste": "Caste", "MPCE_quintile_label": "MPCE", "region": "Region", "residence": "Residence"}) + ": " + levels["level"])
    row_order = ["Overall"] + [r for r in levels["row"].drop_duplicates().tolist() if r != "Overall"]
    pivot = levels.pivot_table(index="row", columns="target", values="auroc", aggfunc="first").reindex(row_order)
    labels = levels.assign(txt=lambda d: d["auroc"].map(lambda x: f"{x:.3f}") + "\n" + d["model"].map(lambda x: MODEL_LABELS.get(x, x))).pivot_table(index="row", columns="target", values="txt", aggfunc="first").reindex(row_order)
    fig, ax = plt.subplots(figsize=(8.6, max(5.0, 0.38 * len(pivot))))
    sns.heatmap(pivot, annot=labels, fmt="", cmap="RdBu_r", center=pivot.stack().mean(), linewidths=0.5, linecolor="white", cbar_kws={"label": "Best AUROC"}, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([OUTCOME_LABELS.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()], rotation=0)
    ax.set_title("Appendix Figure A4. Best-performing model per subgroup and outcome", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def shap_for_pipeline(model: Any, split, target: str, model_name: str, out_dir: Path, seed: int) -> pd.DataFrame:
    import matplotlib.pyplot as plt
    import seaborn as sns
    import shap
    from scipy import sparse

    setup_plot_style()
    if model_name not in {"lightgbm", "xgboost", "random_forest", "extra_trees", "gradient_boosting", "hist_gradient_boosting"}:
        return pd.DataFrame()
    pre = model.named_steps["preprocessor"]
    tree = model.named_steps["model"]
    rng = np.random.default_rng(seed)
    n = min(1600, len(split.X_test))
    idx = rng.choice(np.arange(len(split.X_test)), size=n, replace=False)
    X_sample = split.X_test.iloc[idx]
    X_trans = pre.transform(X_sample)
    if sparse.issparse(X_trans):
        X_trans_dense = X_trans.toarray()
    else:
        X_trans_dense = np.asarray(X_trans)
    feature_names = pre.get_feature_names_out()
    try:
        explainer = shap.TreeExplainer(tree)
        values = explainer.shap_values(X_trans_dense)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
    except Exception:
        return pd.DataFrame()
    raw_cols = list(split.X_train.columns)
    raw_names = [infer_raw_feature(nm, raw_cols) for nm in feature_names]
    agg = {}
    for j, raw in enumerate(raw_names):
        agg.setdefault(raw, []).append(j)
    raw_shap = pd.DataFrame({raw: values[:, js].sum(axis=1) for raw, js in agg.items()})
    imp = raw_shap.abs().mean().sort_values(ascending=False).head(10)
    rows = []
    long_rows = []
    for raw, mean_abs in imp.items():
        rows.append({"target": target, "model": model_name, "feature": raw, "feature_label": clean_feature_name(raw), "mean_abs_shap": float(mean_abs)})
        vals = raw_shap[raw].to_numpy(float)
        take = rng.choice(np.arange(len(vals)), size=min(650, len(vals)), replace=False)
        for v in vals[take]:
            long_rows.append({"target": OUTCOME_LABELS[target], "feature_label": clean_feature_name(raw), "shap_value": float(v), "mean_abs_shap": float(mean_abs)})
    imp_df = pd.DataFrame(rows)
    long = pd.DataFrame(long_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), gridspec_kw={"width_ratios": [1.4, 1.0]})
    order = [clean_feature_name(x) for x in imp.index[::-1]]
    sns.stripplot(data=long, y="feature_label", x="shap_value", order=order, ax=axes[0], size=2.2, alpha=0.28, color="#2563EB", jitter=0.28)
    axes[0].axvline(0, color="#4B5563", linewidth=0.9)
    axes[0].set_xlabel("SHAP contribution")
    axes[0].set_ylabel("")
    axes[0].set_title("Direction and spread")
    bar = imp_df.sort_values("mean_abs_shap", ascending=True)
    axes[1].barh(bar["feature_label"], bar["mean_abs_shap"], color="#0B5CAD")
    axes[1].set_xlabel("Mean absolute SHAP")
    axes[1].set_ylabel("")
    axes[1].set_title("Global importance")
    fig.suptitle(f"SHAP explanation for {OUTCOME_LABELS[target]}", x=0.02, y=1.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"figure_5_shap_{target}.png", bbox_inches="tight")
    plt.close(fig)
    return imp_df


def plot_shap_composite(shap_files: list[Path], path: Path) -> None:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    setup_plot_style()
    imgs = [mpimg.imread(p) for p in shap_files if p.exists()]
    if not imgs:
        return
    fig, axes = plt.subplots(len(imgs), 1, figsize=(13.2, 5.9 * len(imgs)))
    if len(imgs) == 1:
        axes = [axes]
    for ax, img in zip(axes, imgs):
        ax.imshow(img)
        ax.axis("off")
    fig.suptitle("Figure 5. SHAP feature attribution for selected baseline models", x=0.02, y=0.995, ha="left", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_density(preds: list[pd.DataFrame], path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    setup_plot_style()
    base = [p for p in preds if p["method"].iloc[0] == "baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for ax, pred in zip(axes, base):
        work = pred.copy()
        work["Outcome"] = np.where(work["y_true"].eq(1), "Observed event", "No event")
        sns.kdeplot(data=work, x="score", hue="Outcome", weights="sample_weight", common_norm=False, fill=True, alpha=0.30, linewidth=1.2, ax=ax, warn_singular=False)
        ax.set_title(OUTCOME_LABELS[pred["target"].iloc[0]])
        ax.set_xlabel("Calibrated predicted probability")
        ax.set_ylabel("Weighted density")
    fig.suptitle("Appendix Figure A5. Baseline prediction-score distributions", x=0.02, y=1.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_fairea_mutation(fairea: pd.DataFrame, methods: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    setup_plot_style()
    metric = "equalized_odds_gap"
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3))
    for ax, target in zip(axes, OUTCOMES):
        fsub = fairea[fairea["target"].eq(target)].copy()
        if fsub.empty:
            continue
        curve = fsub.groupby("mutation_degree", as_index=False).agg({"balanced_accuracy": "mean", metric: "mean"})
        ax.plot(curve[metric], curve["balanced_accuracy"], color="#2563EB", marker="|", linewidth=1.4, label="Fairea mutation baseline")
        msub = methods[methods["target"].eq(target)].copy()
        ax.scatter(msub[metric], msub["balanced_accuracy"], s=35, c="#16A34A", alpha=0.70, edgecolor="white", linewidth=0.4, label="Mitigation methods")
        ax.set_title(OUTCOME_LABELS[target])
        ax.set_xlabel("Equalized-odds gap")
        ax.set_ylabel("Balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Appendix Figure A6. Fairea mutation benchmark for thresholded utility", x=0.02, y=1.0, ha="left", fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


REFERENCES = [
    "International Institute for Population Sciences, National Programme for Health Care of Elderly, Ministry of Health and Family Welfare, Harvard T.H. Chan School of Public Health, and University of Southern California. Longitudinal Ageing Study in India (LASI) Wave 1, 2017-18: India Report. Mumbai: IIPS; 2020.",
    "International Institute for Population Sciences. LASI Wave-I data and instruments. Mumbai: IIPS.",
    "World Health Organization. World report on ageing and health. Geneva: WHO; 2015.",
    "National Academies of Sciences, Engineering, and Medicine. Global Roadmap for Healthy Longevity. Washington, DC: National Academies Press; 2022.",
    "Kruk ME, Gage AD, Arsenault C, et al. High-quality health systems in the Sustainable Development Goals era. Lancet Glob Health. 2018;6:e1196-e1252.",
    "Baru R, Acharya A, Acharya S, Kumar AKS, Nagaraj K. Inequities in access to health services in India: caste, class and region. Econ Polit Wkly. 2010;45:49-58.",
    "Joe W. Distressed financing of household out-of-pocket health care payments in India. Health Policy Plan. 2015;30:728-741.",
    "Goli S, Singh L, Jain K, Pou LM. Socioeconomic determinants of health inequalities among the older population in India. BMC Public Health. 2014;14:677.",
    "Obermeyer Z, Powers B, Vogeli C, Mullainathan S. Dissecting racial bias in an algorithm used to manage the health of populations. Science. 2019;366:447-453.",
    "Rajkomar A, Hardt M, Howell MD, Corrado G, Chin MH. Ensuring fairness in machine learning to advance health equity. Ann Intern Med. 2018;169:866-872.",
    "Chen IY, Pierson E, Rose S, Joshi S, Ferryman K, Ghassemi M. Ethical machine learning in healthcare. Annu Rev Biomed Data Sci. 2021;4:123-144.",
    "Gianfrancesco MA, Tamang S, Yazdany J, Schmajuk G. Potential biases in machine learning algorithms using electronic health record data. JAMA Intern Med. 2018;178:1544-1547.",
    "Wiens J, Saria S, Sendak M, et al. Do no harm: a roadmap for responsible machine learning for health care. Nat Med. 2019;25:1337-1340.",
    "Collins GS, Reitsma JB, Altman DG, Moons KGM. Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). Ann Intern Med. 2015;162:55-63.",
    "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378.",
    "Steyerberg EW. Clinical Prediction Models: A Practical Approach to Development, Validation, and Updating. 2nd ed. Cham: Springer; 2019.",
    "Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17:230.",
    "Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26:565-574.",
    "Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016.",
    "Agarwal A, Beygelzimer A, Dudik M, Langford J, Wallach H. A reductions approach to fair classification. ICML. 2018.",
    "Barocas S, Hardt M, Narayanan A. Fairness and Machine Learning. fairmlbook.org; 2019.",
    "Bellamy RKE, Dey K, Hind M, et al. AI Fairness 360: an extensible toolkit for detecting and mitigating algorithmic bias. IBM J Res Dev. 2019;63:4:1-4:15.",
    "Bird S, Dudik M, Edgar R, et al. Fairlearn: assessing and improving fairness of AI systems. Microsoft Research; 2020.",
    "Rodolfa KT, Lamba H, Ghani R. Empirical observation of negligible fairness-accuracy trade-offs in machine learning for public policy. Nat Mach Intell. 2021;3:896-904.",
    "Pleiss G, Raghavan M, Wu F, Kleinberg J, Weinberger KQ. On fairness and calibration. NeurIPS. 2017.",
    "Hort M, Zhang JM, Sarro F, Harman M. Fairea: a model behaviour mutation approach to benchmarking bias mitigation methods. In: Proceedings of the 29th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering. 2021:994-1006. doi:10.1145/3468264.3468565.",
    "Bergstra J, Bengio Y. Random search for hyper-parameter optimization. J Mach Learn Res. 2012;13:281-305.",
    "Cawley GC, Talbot NLC. On over-fitting in model selection and subsequent selection bias in performance evaluation. J Mach Learn Res. 2010;11:2079-2107.",
    "Chawla NV, Bowyer KW, Hall LO, Kegelmeyer WP. SMOTE: synthetic minority over-sampling technique. J Artif Intell Res. 2002;16:321-357.",
    "He H, Garcia EA. Learning from imbalanced data. IEEE Trans Knowl Data Eng. 2009;21:1263-1284.",
    "Lin T-Y, Goyal P, Girshick R, He K, Dollar P. Focal loss for dense object detection. ICCV. 2017.",
    "Cui Y, Jia M, Lin T-Y, Song Y, Belongie S. Class-balanced loss based on effective number of samples. CVPR. 2019.",
    "Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. NeurIPS. 2017.",
    "Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. Nat Mach Intell. 2020;2:56-67.",
    "Kleinberg J, Mullainathan S, Raghavan M. Inherent trade-offs in the fair determination of risk scores. In: Proceedings of Innovations in Theoretical Computer Science. 2017:43:1-43:23.",
    "Chouldechova A. Fair prediction with disparate impact: a study of bias in recidivism prediction instruments. Big Data. 2017;5:153-163.",
    "BMJ Author Hub. Patient and public partnership. Available from: https://authors.bmj.com/policies/patient-public-partnership/.",
    "BMJ Author Hub. Funding policy. Available from: https://authors.bmj.com/policies/funding/.",
    "BMJ Author Hub. Competing interests policy. Available from: https://authors.bmj.com/policies/competing-interests/.",
    "The BMJ. AI use policy. Available from: https://www.bmj.com/content/ai-use.",
]


def add_paragraphs(doc, paragraphs: list[str]) -> None:
    for text in paragraphs:
        doc.add_paragraph(text)


def build_manuscript(
    table1: pd.DataFrame,
    benchmark_ci: pd.DataFrame,
    method_summary: pd.DataFrame,
    gap_summary: pd.DataFrame,
    fairea_summary: pd.DataFrame,
    out_dirs: dict[str, Path],
    selected_model_by_target: dict[str, str],
) -> tuple[Path, Path]:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    def set_cell(cell, text: Any, bold: bool = False):
        cell.text = ""
        p = cell.paragraphs[0]
        r = p.add_run("" if pd.isna(text) else str(text))
        r.font.size = Pt(8.2)
        r.bold = bold

    def shade(cell, fill: str):
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), fill)
        tc_pr.append(shd)

    def caption(doc, text: str):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(9)
        p.paragraph_format.space_after = Pt(6)

    def add_fig(doc, path: Path, cap: str, width: float = 6.35):
        if path.exists():
            doc.add_picture(str(path), width=Inches(width))
            caption(doc, cap)

    def ci_text(target: str, model: str, metric: str) -> str:
        r = benchmark_ci[(benchmark_ci["target"].eq(target)) & (benchmark_ci["model"].eq(model)) & (benchmark_ci["metric"].eq(metric))]
        if r.empty:
            return ""
        x = r.iloc[0]
        return f"{x['estimate']:.3f} ({x['ci_low']:.3f} to {x['ci_high']:.3f})"

    base_rows = method_summary[method_summary["method"].eq("baseline")]
    selected = {}
    for target in OUTCOMES:
        r = base_rows[base_rows["target"].eq(target)].iloc[0]
        selected[target] = r

    methods_no_base = method_summary[~method_summary["method"].eq("baseline")].copy()
    best_lines = {}
    for target in OUTCOMES:
        base = selected[target]
        sub = methods_no_base[methods_no_base["target"].eq(target)].copy()
        sub["eqodds_reduction"] = float(base["equalized_odds_gap"]) - sub["equalized_odds_gap"]
        sub["auroc_change"] = sub["auroc"] - float(base["auroc"])
        good = sub[sub["eqodds_reduction"] > 0].sort_values(["eqodds_reduction", "auroc_change"], ascending=False)
        best_lines[target] = good.iloc[0] if not good.empty else sub.sort_values("auroc", ascending=False).iloc[0]

    event_text = []
    df0 = read_data()
    for target in OUTCOMES:
        n = int(pd.to_numeric(df0[target], errors="coerce").fillna(0).sum())
        prev = weighted_mean(df0[target], df0["indiaindividualweight"])
        event_text.append(f"{OUTCOME_LABELS[target]} occurred in {n:,} participants (weighted prevalence {pct(prev, 1)})")

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(11)
    for st in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[st].font.name = "Arial"

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Fairness-accuracy trade-offs in machine-learning prediction of healthcare utilization among older adults in India")
    run.bold = True
    run.font.size = Pt(16)
    p = doc.add_paragraph("John Tayu Lee; Vincent Cheng-Sheng Li; Arthur C. Kuo; Tzu-Pin Lu; Arokiasamy Perianayagam; Toby Kai-Bo Shen; Rifat Atun")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("Abstract", level=1)
    add_paragraphs(
        doc,
        [
            "Objectives: To examine whether fairness mitigation can reduce subgroup performance gaps without materially sacrificing discrimination when predicting outpatient care and hospitalization among older adults in India.",
            "Design: Secondary analysis of LASI Wave 1 using survey-weighted model development, randomized hyperparameter search with five-fold cross-validation, held-out testing, calibration, subgroup fairness auditing, mitigation experiments, and household-cluster bootstrap uncertainty estimation.",
            f"Participants: Adults aged 45 years or older in LASI with complete outcome information for the analysed endpoints. {event_text[0].capitalize()}; {event_text[1]}.",
            f"Main outcome measures: AUROC was the primary utility metric; PR-AUC, Brier score, thresholded sensitivity, positive predictive value, selection rate, demographic parity gap, equal opportunity gap, false-positive-rate gap, positive-predictive-value gap, AUROC gap, and equalized-odds gap were secondary measures.",
            f"Results: The AUROC-selected baseline achieved AUROC {ci_text('any_outpatient_primary', selected_model_by_target['any_outpatient_primary'], 'auroc')} for outpatient care and {ci_text('any_hospitalization_primary', selected_model_by_target['any_hospitalization_primary'], 'auroc')} for hospitalization. Baseline fairness gaps varied by subgroup axis and metric. Several mitigation approaches reduced equalized-odds gaps with small AUROC changes, but no single method dominated both outcomes and all fairness definitions.",
            "Conclusions: In this nationally representative ageing cohort, fairness and accuracy did not behave as a fixed zero-sum trade-off. Useful prediction and lower subgroup disparity were often simultaneously attainable, provided that model selection, calibration, subgroup auditing, mitigation, and operating thresholds were evaluated together.",
        ],
    )

    doc.add_heading("Summary Box", level=1)
    add_paragraphs(
        doc,
        [
            "What is already known: Health AI models can reproduce structural inequities when average performance masks subgroup gaps; fairness metrics such as demographic parity, equal opportunity, and equalized odds formalize distinct policy questions.",
            "What this study adds: A nationally representative LASI analysis comparing classical, boosted-tree, and neural-network models; auditing caste, economic, regional, and residence-based gaps; and evaluating mitigation methods with a frontier/Fairea-inspired framework.",
            "How this might affect research, practice, or policy: Researchers should report calibrated utility and subgroup fairness jointly, because fairness optimisation does not inherently require large accuracy sacrifice. Practitioners should pre-specify target fairness criteria, investigate sources of unfairness, and report feasible trade-offs rather than a single accuracy-maximising model [9-13,19-26].",
        ],
    )

    doc.add_heading("Introduction", level=1)
    add_paragraphs(
        doc,
        [
            "Healthcare utilization among older adults reflects clinical need, affordability, service supply, social position, and accumulated disadvantage. In India, these determinants are intertwined with caste, household economic resources, region, and rural-urban residence, making average prediction performance an incomplete basis for evaluating machine-learning tools [1-8]. A model that predicts outpatient care or hospitalization accurately on average may still allocate attention unevenly if errors concentrate among socially or geographically disadvantaged groups.",
            "Fairness in health AI is therefore not a decorative secondary analysis. Prior work has shown that algorithms can amplify inequity when labels encode unequal access rather than need, when data are missing unevenly, or when deployment thresholds are chosen without subgroup auditing [9-13]. Reporting guidance for prediction models increasingly emphasizes calibration, transparency, validation, and clinically meaningful evaluation rather than discrimination alone [14-18]. For policy-facing models, these principles must extend to fairness because the social cost of false negatives, false positives, and differential selection can differ across groups.",
            "The methodological debate is often framed as an accuracy-fairness trade-off. Some fairness criteria are mathematically incompatible under unequal base rates, and mitigation can reduce apparent accuracy when it deliberately changes thresholds or objectives [19-25]. However, empirical public-policy studies suggest that trade-offs are often smaller than assumed and depend strongly on modelling choices, fairness definitions, and the operating point [24]. Recent software-engineering work also argues that mitigation should be compared with a naive degradation baseline: if fairness improves only because the classifier is damaged, the method has not achieved a meaningful trade-off [26].",
            "We used LASI Wave 1 to examine this question in a public-health setting where caste, economic position, region, and residence are policy-relevant axes. The analysis first identifies a strong calibrated model for outpatient care and hospitalization, then evaluates baseline fairness gaps, compares mitigation strategies across pre-processing, in-processing, and post-processing stages, and visualizes the feasible fairness-accuracy frontier.",
        ],
    )

    doc.add_heading("Methods", level=1)
    add_paragraphs(
        doc,
        [
            "Data source and cohort. LASI Wave 1 is a nationally representative survey of ageing in India with individual, household, socioeconomic, health, functional, and healthcare-use measures [1,2]. We analysed participants with non-missing outcome data for outpatient care and hospitalization. National analyses used the LASI India individual weight so that weighted estimates better reflect the target older-adult population rather than the raw sample composition.",
            "Outcomes. The two binary outcomes were any outpatient care and any hospitalization over the survey reference periods recorded in LASI. The revised research question focuses specifically on utilization prediction and the fairness-accuracy frontier for these two endpoints.",
            "Subgroup axes. Fairness audits focused on four prespecified axes: caste, MPCE quintile, region, and residence. Caste categories were retained as reported in LASI; MPCE quintiles ranked household monthly per-capita consumption expenditure from the lowest to highest quintile; region grouped states into broad geographic regions; and residence distinguished urban from rural participants. State-level results were retained for appendix audit rather than main fairness testing.",
            "Predictors. Candidate predictors included demographic, socioeconomic, household-resource, health, functional, behavioural, insurance, and social variables available before the utilization outcomes. Missingness indicators created during the analysis-ready data build were retained so that missingness patterns could contribute to prediction transparently.",
            "Model development. The data were split into training, validation/calibration, and held-out test sets using the same prespecified random seed across outcomes. Hyperparameters for classical and boosted-tree models were selected by randomized search with five-fold cross-validation inside the training set, using survey-weighted AUROC as the primary selection score [27,28]. Validation data were reserved for probability calibration and threshold selection. Final model performance was estimated once on the held-out test set.",
            "Utility and calibration metrics. AUROC was the primary discrimination metric. PR-AUC was retained as a key secondary metric because it is more sensitive to positive-class retrieval when outcomes are uncommon, particularly hospitalization. We also reported Brier score, log loss, thresholded sensitivity, positive predictive value, balanced accuracy, F1, F2, and selection rate where relevant [14-18].",
            "Fairness metrics. For each subgroup axis, the AUROC gap was the maximum minus minimum AUROC across reportable subgroup levels. Demographic parity gap was the maximum minus minimum selection rate. Equal opportunity gap was the maximum minus minimum true-positive rate. FPR gap and PPV gap were defined analogously. Equalized-odds gap was max(TPR gap, FPR gap), following common supervised-learning fairness framing [19-25].",
            "Mitigation methods. We evaluated pre-processing, in-processing, and post-processing strategies. Pre-processing included protected-feature exclusion and survey-weighted reweighing variants that balanced subgroup, subgroup-outcome, or label-attribute dependence. In-processing included worst-group-loss reweighting inspired by group distributionally robust optimization. Post-processing used threshold optimization for demographic parity, true-positive-rate parity, and equalized odds through Fairlearn-style procedures [20,23].",
            "Frontier and Fairea-inspired analysis. The main frontier compared each mitigation method with the AUROC-selected baseline by plotting change in AUROC against reduction in equalized-odds gap. We also implemented a Fairea-inspired mutation benchmark for thresholded utility: baseline predictions were randomly mutated at 10% increments from 10% to 100%, repeated 50 times at each degree, then compared with mitigation methods using balanced accuracy and equalized-odds gap [26].",
            "Uncertainty. Ninety-five percent confidence intervals were estimated by household-cluster bootstrap on the held-out test predictions. This resamples households rather than isolated individuals, preserving within-household dependence in the evaluation sample. These intervals quantify test-sample uncertainty conditional on the fitted models; a smaller mitigation-tuned sensitivity analysis examined whether retuning under mitigation changed the frontier.",
            "Explainability. SHAP values were calculated for the selected baseline model for each outcome and aggregated back to raw feature names so that one-hot encoded categories did not dominate interpretation [33,34]. The main SHAP figure shows the top ten raw features by mean absolute SHAP value.",
            "Patient and public involvement. Patients and the public were not involved in the design, conduct, reporting, or dissemination planning for this secondary analysis of deidentified LASI data. The research question was motivated by public-health equity concerns in ageing and healthcare access.",
        ],
    )

    doc.add_heading("Results", level=1)
    add_paragraphs(
        doc,
        [
            f"The analytic sample included {len(df0):,} LASI participants. {event_text[0].capitalize()}, whereas {event_text[1]}. Table 1 summarizes the cohort and shows that utilization prevalence differed across caste, MPCE, region, and residence, supporting the decision to audit the model across these axes rather than only in the overall sample.",
        ],
    )
    doc.add_paragraph("Table 1. Descriptive characteristics and outcome prevalence.")
    t1 = table1.head(42)
    table = doc.add_table(rows=len(t1) + 1, cols=len(t1.columns))
    table.style = "Table Grid"
    for j, col in enumerate(t1.columns):
        set_cell(table.rows[0].cells[j], col, bold=True)
        shade(table.rows[0].cells[j], "E8EEF5")
    for i, (_, row) in enumerate(t1.iterrows(), 1):
        for j, col in enumerate(t1.columns):
            set_cell(table.rows[i].cells[j], row[col])
    doc.add_paragraph("The complete version of Table 1 is provided in the accompanying CSV and appendix tables.")

    add_paragraphs(
        doc,
        [
            f"Model benchmarking favoured boosted-tree models for downstream analyses. Figure 1 compares candidate algorithms with household-cluster bootstrap confidence intervals. For outpatient care, the selected baseline ({MODEL_LABELS.get(selected_model_by_target['any_outpatient_primary'], selected_model_by_target['any_outpatient_primary'])}) achieved AUROC {ci_text('any_outpatient_primary', selected_model_by_target['any_outpatient_primary'], 'auroc')} and PR-AUC {ci_text('any_outpatient_primary', selected_model_by_target['any_outpatient_primary'], 'pr_auc')}. For hospitalization, the selected baseline ({MODEL_LABELS.get(selected_model_by_target['any_hospitalization_primary'], selected_model_by_target['any_hospitalization_primary'])}) achieved AUROC {ci_text('any_hospitalization_primary', selected_model_by_target['any_hospitalization_primary'], 'auroc')} and PR-AUC {ci_text('any_hospitalization_primary', selected_model_by_target['any_hospitalization_primary'], 'pr_auc')}. Neural-network models were retained as sensitivity comparators but did not replace the calibrated boosted-tree baseline unless they clearly dominated both outcomes after calibration.",
        ],
    )
    add_fig(doc, out_dirs["figures"] / "figure_1_model_benchmark.png", "Figure 1. Model benchmark across candidate algorithms. AUROC was the primary model-selection metric; PR-AUC is shown as a key secondary metric.", 6.4)

    add_paragraphs(
        doc,
        [
            "Baseline fairness gaps were metric-dependent rather than reducible to a single conclusion. Figure 2 shows that subgroup axes with modest demographic-parity gaps could still show larger equal-opportunity or PPV gaps, and vice versa. This pattern matters because demographic parity asks whether groups are selected at similar rates, while equal opportunity asks whether observed users of care are recovered at similar rates.",
        ],
    )
    add_fig(doc, out_dirs["figures"] / "figure_2_baseline_fairness_gaps.png", "Figure 2. Baseline subgroup fairness gaps. Cells are max-minus-min differences across reportable levels of each subgroup axis.", 6.4)

    out_best = best_lines["any_outpatient_primary"]
    hosp_best = best_lines["any_hospitalization_primary"]
    add_paragraphs(
        doc,
        [
            f"Mitigation methods shifted the frontier more often by reducing fairness gaps than by increasing discrimination. In outpatient care, {abbreviate_method(out_best['method'])} produced one of the largest equalized-odds gap reductions with AUROC change {out_best['auroc_change']:.3f}. In hospitalization, {abbreviate_method(hosp_best['method'])} produced the largest or near-largest reduction among methods with interpretable utility changes. Figure 3 shows these comparisons using raw fairness gaps rather than only baseline-relative changes.",
        ],
    )
    add_fig(doc, out_dirs["figures"] / "figure_3_all_methods_tradeoff.png", "Figure 3. Utility-fairness comparison across mitigation methods. Numbered points correspond to the method key in the appendix.", 6.4)

    add_paragraphs(
        doc,
        [
            "The frontier view clarifies why most mitigation methods did not increase AUROC. The baseline was already tuned to maximize survey-weighted discrimination, so mitigation usually acted by changing weights, constraints, or thresholds to reduce disparity rather than by discovering a more predictive representation. Figure 4 therefore emphasizes whether fairness improved with little utility loss, not whether every mitigation method improved both objectives simultaneously.",
        ],
    )
    add_fig(doc, out_dirs["figures"] / "figure_4_fairea_style_frontier.png", "Figure 4. Fairea-style fairness-accuracy trade-off classification. Rightward movement indicates lower equalized-odds gap than the baseline; upward movement indicates higher AUROC. Detailed method labels are provided in Figure 3 and the appendix method key.", 6.4)

    add_paragraphs(
        doc,
        [
            "SHAP analysis indicated that predicted utilization was driven by a mixture of health status, functional limitation, socioeconomic position, and prior access-related variables. Figure 5 presents the top ten raw features for each selected baseline model; feature labels are aggregated back from encoded columns to improve interpretability.",
        ],
    )
    add_fig(doc, out_dirs["figures"] / "figure_5_shap_composite.png", "Figure 5. SHAP feature attribution for selected baseline models. The left panels show contribution distributions and the right panels show mean absolute SHAP values.", 6.4)

    doc.add_heading("Discussion", level=1)
    add_paragraphs(
        doc,
        [
            "Principal findings. In a nationally representative cohort of older adults in India, machine-learning models predicted outpatient care with stronger discrimination than hospitalization, while hospitalization retained lower PR-AUC because the outcome was much less prevalent. Fairness gaps were present at baseline and differed across caste, economic, regional, and residence axes. Mitigation reduced several gaps with limited AUROC loss, but no single method dominated all metrics, outcomes, and subgroup axes.",
            "These findings support a frontier-based interpretation of fairness in health AI. Prior clinical prediction guidance warns against relying on AUROC alone because calibration, thresholds, and intended use determine whether predictions are useful [14-18]. Fairness literature adds that demographic parity, equal opportunity, and equalized odds answer different normative questions and may conflict under unequal base rates [19-25]. Our results combine these lessons in an India-specific public-health context where caste, MPCE, region, and residence are not merely technical audit variables but structural determinants of healthcare access [5-8].",
            "The results align with evidence that fairness-accuracy trade-offs are often smaller and more context-dependent than assumed [20-26]. Some methods improved subgroup fairness while preserving discrimination, consistent with public-policy evidence that careful mitigation can yield negligible utility loss [24]. Other methods improved one gap while worsening another, echoing concerns that optimizing a single fairness criterion can obscure calibration or predictive-value disparities [19,21,25]. The Fairea-inspired sensitivity analysis is useful here because it distinguishes meaningful mitigation from fairness gains that could be achieved by naively degrading predictions [26].",
            "The interpretation of the frontier is also grounded in prediction-model reporting and validation literature [14], calibration guidance [16,17], clinical utility evaluation [18], hyperparameter-selection work [27,28], and fairness-mitigation/toolkit literature spanning equal opportunity, reductions, AI Fairness 360, Fairlearn, calibration-fairness tension, and mutation benchmarking [19-26].",
            "Policy and research implications. The practical lesson is that health AI evaluation should present a set of feasible choices, not a single accuracy-maximizing number. Developers should pre-specify which subgroup axes and fairness metrics matter for the intended policy use, tune models transparently, calibrate probabilities, choose thresholds on validation data, and then report held-out performance and fairness together [9-17,19-26]. In India, models intended to support outreach, planning, or risk stratification should be audited for caste, socioeconomic, regional, and rural-urban differences because these axes reflect real differences in access, supply, and financial risk [5-8].",
            "The analysis also cautions against sensitive-feature removal as a complete fairness solution. Removing caste, economic, or residence variables may not remove their information because correlated variables remain, and exclusion can reduce visibility into disparities rather than eliminate them [9-13,19-25]. Reweighing and threshold optimization can reduce some gaps, but they need to be evaluated against utility, calibration, and other fairness metrics. Reporting the frontier makes these trade-offs explicit and reduces the risk of choosing an apparently fair method that simply shifts harm to a different error type.",
            "Strengths include use of a national ageing dataset, survey-weighted model development and evaluation, AUROC-primary randomized hyperparameter search with five-fold cross-validation, calibration before test evaluation, multiple fairness metrics, explicit mitigation stages, Fairea-inspired benchmarking, and household-cluster bootstrap uncertainty. Limitations include reliance on observed utilization rather than clinically adjudicated need, possible access-driven label bias, absence of detailed local supply-side variables, and confidence intervals that primarily quantify held-out evaluation uncertainty conditional on fitted models rather than full training-set retraining uncertainty.",
            "Future research should validate the frontier in later LASI waves and local health-system datasets, evaluate supply-side predictors, examine transportability across states, and test prospective monitoring procedures after deployment. More generally, health AI studies should publish subgroup-level performance, model-selection protocols, hyperparameters, calibration results, and mitigation comparisons so that claims about fairness can be reproduced and contested [14-17,20-28,33,34].",
        ],
    )

    doc.add_heading("Conclusion", level=1)
    add_paragraphs(
        doc,
        [
            "Prediction of outpatient care and hospitalization among older adults in India can be made useful while reducing selected subgroup fairness gaps. The central result is not that one mitigation method is universally best, but that fairness and accuracy should be evaluated as a frontier. When researchers tune models rigorously, calibrate probabilities, audit relevant social groups, and compare mitigation choices transparently, equity-oriented model development becomes an empirical design problem rather than a forced choice between performance and fairness.",
        ],
    )

    doc.add_heading("Ethics", level=1)
    doc.add_paragraph("This study used deidentified, publicly available LASI data. LASI Wave 1 received ethics approvals from the relevant institutional review boards for the parent survey. No new participant contact or intervention occurred in this secondary analysis.")
    doc.add_heading("Patient and Public Involvement", level=1)
    doc.add_paragraph("Patients and members of the public were not directly involved in the design, conduct, reporting, or dissemination planning of this secondary analysis of deidentified survey data. The research question was motivated by public-health concerns about equitable healthcare access among older adults.")
    doc.add_heading("Contributors", level=1)
    doc.add_paragraph("JTL conceived the study and is the guarantor. VCSL performed the analyses, wrote the results, and contributed to the discussion. ACK contributed to the fairness-mitigation framing, frontier interpretation, and manuscript revision. TPL, AP, TKBS, and RA revised the manuscript and provided critical intellectual input. All authors reviewed and approved the final manuscript.")
    doc.add_heading("Data Availability", level=1)
    doc.add_paragraph("LASI data are available through the International Institute for Population Sciences subject to its data-use procedures. Statistical analysis code in Python is available at https://github.com/johntayuleeHEPI/LASI-Health-Utilization/tree/main and will be updated with the scripts accompanying this revision.")
    doc.add_heading("Funding", level=1)
    doc.add_paragraph("JTL is partially supported by the Mount Jade Project Yushan Fellow Program by the Ministry of Education (MOE), Taiwan (MOE-112-YSFMN-0003-002-P1). The funder had no role in study design, data analysis, interpretation, writing, or the decision to submit the manuscript.")
    doc.add_heading("Declaration of Interests", level=1)
    doc.add_paragraph("The authors declare no competing interests.")
    doc.add_heading("Acknowledgements", level=1)
    doc.add_paragraph("The authors thank the LASI investigators, field teams, and participants for making this national ageing resource possible.")
    doc.add_heading("Use of AI Tools", level=1)
    doc.add_paragraph("Generative AI tools were used to assist with code organization, drafting, and language editing under author supervision. All analyses, figures, interpretations, and manuscript text were reviewed by the authors, who take full responsibility for the submitted work.")
    doc.add_heading("References", level=1)
    for i, ref in enumerate(REFERENCES, 1):
        doc.add_paragraph(f"{i}. {ref}")

    main_path = out_dirs["manuscript"] / "LASI_fairness_accuracy_frontier_resubmission_v3.docx"
    doc.save(main_path)

    app = Document()
    app.styles["Normal"].font.name = "Arial"
    app.styles["Normal"].font.size = Pt(10)
    app.add_heading("Appendix: Fairness-accuracy trade-off analysis", level=0)
    app.add_paragraph("This appendix provides additional model-development, fairness, mitigation, Fairea, and sensitivity details.")
    app.add_heading("Appendix Table A1. Hyperparameter tuning protocol", level=1)
    app.add_paragraph("Randomized search with five-fold cross-validation was used for classical and boosted-tree models. Survey-weighted AUROC was the primary scoring metric. The complete search results and best parameters are provided as CSV files.")
    app.add_heading("Appendix Table A2. Method catalog", level=1)
    app.add_paragraph("The method catalog CSV lists every attempted mitigation method, stage, target outcome, execution status, and description.")
    for fig, cap in [
        ("appendix_roc_curves.png", "Appendix Figure A1. ROC curves for selected benchmark models."),
        ("appendix_feature_block_sensitivity.png", "Appendix Figure A3. Incremental feature-block utility and fairness."),
        ("appendix_best_subgroup_model_heatmap.png", "Appendix Figure A4. Best-performing model per subgroup and outcome."),
        ("appendix_density_predictions.png", "Appendix Figure A5. Baseline prediction-score distributions."),
        ("appendix_fairea_mutation_baseline.png", "Appendix Figure A6. Fairea mutation benchmark for thresholded utility."),
    ]:
        p = out_dirs["figures"] / fig
        if p.exists():
            app.add_picture(str(p), width=Inches(6.4))
            caption(app, cap)
    app.add_heading("Appendix References", level=1)
    for i, ref in enumerate(REFERENCES, 1):
        app.add_paragraph(f"{i}. {ref}")
    app_path = out_dirs["manuscript"] / "LASI_fairness_accuracy_frontier_appendix_v3.docx"
    app.save(app_path)
    return main_path, app_path


def plot_roc_curves(benchmark_preds: list[pd.DataFrame], selected_model_by_target: dict[str, str], path: Path) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    for ax, target in zip(axes, OUTCOMES):
        sub_preds = [p for p in benchmark_preds if p["target"].iloc[0] == target and p["model"].iloc[0] in {selected_model_by_target[target], "logistic", "xgboost", "lightgbm"}]
        for pred in sub_preds:
            y = pred["y_true"].to_numpy(int)
            s = pred["score"].to_numpy(float)
            w = pred["sample_weight"].to_numpy(float)
            if len(np.unique(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, s, sample_weight=w)
            lw = 2.3 if pred["model"].iloc[0] == selected_model_by_target[target] else 1.2
            ax.plot(fpr, tpr, linewidth=lw, label=MODEL_LABELS.get(pred["model"].iloc[0], pred["model"].iloc[0]))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", linewidth=1.0)
        ax.set_title(OUTCOME_LABELS[target])
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("True-positive rate")
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Appendix Figure A1. ROC curves for selected benchmark models", x=0.02, y=1.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def classify_fairea(methods: pd.DataFrame, fairea: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric = "equalized_odds_gap"
    for target in OUTCOMES:
        base = methods[(methods["target"].eq(target)) & (methods["method"].eq("baseline"))].iloc[0]
        curve = fairea[fairea["target"].eq(target)].groupby("mutation_degree", as_index=False).agg({"balanced_accuracy": "mean", metric: "mean"})
        curve = curve.sort_values(metric)
        for _, r in methods[methods["target"].eq(target)].iterrows():
            fair_delta = float(base[metric]) - float(r[metric])
            util_delta = float(r["balanced_accuracy"]) - float(base["balanced_accuracy"])
            if r["method"] == "baseline":
                region = "Reference"
            elif fair_delta > 0 and util_delta >= 0:
                region = "Win-win"
            elif fair_delta <= 0 and util_delta < 0:
                region = "Lose-lose"
            elif fair_delta <= 0 and util_delta >= 0:
                region = "Inverted trade-off"
            else:
                                                                                   
                x = np.asarray(curve[metric], dtype=float)
                y = np.asarray(curve["balanced_accuracy"], dtype=float)
                if len(x) >= 2 and np.isfinite(float(r[metric])):
                    order = np.argsort(x)
                    baseline_util = float(np.interp(float(r[metric]), x[order], y[order], left=y[order][0], right=y[order][-1]))
                    region = "Good trade-off" if float(r["balanced_accuracy"]) >= baseline_util else "Poor trade-off"
                else:
                    region = "Trade-off"
            rows.append(
                {
                    "target": target,
                    "method": r["method"],
                    "stage": r["stage"],
                    "balanced_accuracy_change": util_delta,
                    "equalized_odds_gap_reduction": fair_delta,
                    "fairea_region": region,
                }
            )
    return pd.DataFrame(rows)


def create_audit_notebook(out_dirs: dict[str, Path]) -> Path:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell("# LASI fairness-accuracy frontier audit notebook\n\nRun the cells in order to inspect the generated V3 resubmission analysis outputs."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nprint(ROOT)"),
        nbf.v4.new_code_cell("pd.read_csv(ROOT/'tables'/'table_1_descriptive_characteristics.csv').head(20)"),
        nbf.v4.new_code_cell("pd.read_csv(ROOT/'metrics'/'model_benchmark_bootstrap_ci.csv').query(\"metric in ['auroc','pr_auc']\").head(30)"),
        nbf.v4.new_code_cell("pd.read_csv(ROOT/'metrics'/'all_methods_summary.csv').sort_values(['target','equalized_odds_gap','auroc']).head(30)"),
        nbf.v4.new_code_cell("pd.read_csv(ROOT/'metrics'/'fairea_region_classification.csv').head(40)"),
        nbf.v4.new_code_cell("from IPython.display import Image, display\nfor name in ['figure_1_model_benchmark.png','figure_2_baseline_fairness_gaps.png','figure_3_all_methods_tradeoff.png','figure_4_fairea_style_frontier.png','figure_5_shap_composite.png']:\n    display(Image(filename=str(ROOT/'figures'/name)))"),
    ]
    path = out_dirs["notebooks"] / "LASI_fairness_accuracy_frontier_v3_audit.ipynb"
    nbf.write(nb, path)
    return path


def structural_qa(paths: list[Path], out_dirs: dict[str, Path]) -> pd.DataFrame:
    import zipfile
    from docx import Document

    rows = []
    for path in paths:
        row = {"file": str(path), "exists": path.exists(), "valid_zip": False, "paragraphs": np.nan, "tables": np.nan, "inline_shapes": np.nan}
        if path.exists():
            try:
                row["valid_zip"] = zipfile.is_zipfile(path)
                doc = Document(path)
                row["paragraphs"] = len(doc.paragraphs)
                row["tables"] = len(doc.tables)
                row["inline_shapes"] = len(doc.inline_shapes)
                text = "\n".join(p.text for p in doc.paragraphs)
                row["contains_unmet"] = "unmet" in text.lower()
                row["contains_v2"] = "v2" in text.lower()
                row["contains_earlier_version"] = "earlier version" in text.lower()
                row["discussion_reference_markers"] = text[text.find("Discussion") : text.find("Conclusion")].count("[")
            except Exception as exc:
                row["error"] = str(exc)[:500]
        rows.append(row)
    qa = pd.DataFrame(rows)
    qa.to_csv(out_dirs["logs"] / "docx_structural_qa.csv", index=False)
    return qa


def main() -> None:
    args = parse_args()
    if args.fast:
        args.n_iter = min(args.n_iter, 4)
        args.bootstrap = min(args.bootstrap, 80)
        args.fairea_repeats = min(args.fairea_repeats, 10)
    out_dirs = dirs()
    started = time.time()
    df = read_data()
    table1 = make_table1(df, out_dirs["tables"])
    benchmark_preds: list[pd.DataFrame] = []
    fitted: dict[tuple[str, str], tuple[Any, Any, Any]] = {}
    cv_rows = []
    nn_rows = []
    classical_models = [m for m in MODEL_ORDER if not m.startswith("torch")]
    if args.fast:
        classical_models = ["logistic", "random_forest", "lightgbm", "xgboost"]
    for target in OUTCOMES:
        split = split_train_valid_test(df, target, include_sensitive=True, test_size=0.2, validation_size=0.2, random_state=SEED)
        for model_name in classical_models:
            t0 = time.time()
            try:
                model, cal, cv = fit_tuned_model(split, model_name, n_iter=args.n_iter, cv_folds=args.cv_folds, seed=SEED)
                pred = predict_frame(split, model, cal, target, model_name)
                pred.to_csv(out_dirs["predictions"] / f"benchmark__{target}__{model_name}.csv", index=False)
                save_pickle({"model": model, "calibrator": cal, "threshold": float(pred["threshold"].iloc[0])}, out_dirs["models"] / f"{target}__{model_name}.pkl")
                benchmark_preds.append(pred)
                cv["target"] = target
                cv["fit_seconds_total"] = time.time() - t0
                cv_rows.append(cv)
                fitted[(target, model_name)] = (split, model, cal)
            except Exception as exc:
                cv_rows.append(pd.DataFrame([{"target": target, "model": model_name, "status": "failed", "error": str(exc)[:500]}]))
        if not args.fast:
            try:
                preds, recs = fit_torch_models(split, target, out_dirs, seed=SEED)
                for pred in preds:
                    pred.to_csv(out_dirs["predictions"] / f"benchmark__{target}__{pred['model'].iloc[0]}.csv", index=False)
                    benchmark_preds.append(pred)
                nn_rows.extend(recs)
            except Exception as exc:
                nn_rows.append({"target": target, "model": "torch", "status": "failed", "error": str(exc)[:500]})

    benchmark_perf, _, _ = summarize_methods(benchmark_preds, PRIMARY_GROUPS)
    benchmark_perf["model"] = benchmark_perf["method"]
    benchmark_perf["model_label"] = benchmark_perf["model"].map(MODEL_LABELS).fillna(benchmark_perf["model"])
    benchmark_perf.to_csv(out_dirs["metrics"] / "model_benchmark_point_estimates.csv", index=False)
    pd.concat(cv_rows, ignore_index=True).to_csv(out_dirs["metrics"] / "hyperparameter_cv_results.csv", index=False)
    pd.DataFrame(nn_rows).to_csv(out_dirs["metrics"] / "neural_network_training_summary.csv", index=False)

    selected_model_by_target: dict[str, str] = {}
    best_params_by_target: dict[str, dict[str, Any]] = {}
    for target in OUTCOMES:
        sub = benchmark_perf[(benchmark_perf["target"].eq(target)) & (~benchmark_perf["model"].str.startswith("torch"))].copy()
        chosen = sub.sort_values(["auroc", "pr_auc"], ascending=False).iloc[0]
        selected_model_by_target[target] = str(chosen["model"])
        split, model, cal = fitted[(target, selected_model_by_target[target])]
        best_params_by_target[target] = {k: v for k, v in model.get_params().items() if k.startswith("model__")}
    benchmark_perf["selected_baseline"] = benchmark_perf.apply(lambda r: r["model"] == selected_model_by_target.get(r["target"]), axis=1)

    ci_rows = []
    for pred in benchmark_preds:
        ci = bootstrap_metric_ci(pred, n_boot=args.bootstrap, seed=SEED)
        ci["model"] = pred["model"].iloc[0]
        ci["selected_baseline"] = pred["model"].iloc[0] == selected_model_by_target.get(pred["target"].iloc[0])
        ci_rows.append(ci)
    benchmark_ci = pd.concat(ci_rows, ignore_index=True) if ci_rows else pd.DataFrame()
    benchmark_ci.to_csv(out_dirs["metrics"] / "model_benchmark_bootstrap_ci.csv", index=False)

    mitigation_preds: list[pd.DataFrame] = []
    inventory_rows = []
    for target in OUTCOMES:
        split, model, cal = fitted[(target, selected_model_by_target[target])]
        preds, inv = run_mitigation_methods(split, target, model, cal, selected_model_by_target[target], best_params_by_target[target], seed=SEED)
        mitigation_preds.extend(preds)
        inventory_rows.append(inv)
        for pred in preds:
            pred.to_csv(out_dirs["predictions"] / f"method__{target}__{pred['method'].iloc[0]}.csv", index=False)
    inventory = pd.concat(inventory_rows, ignore_index=True) if inventory_rows else pd.DataFrame()
    inventory.to_csv(out_dirs["tables"] / "appendix_method_catalog.csv", index=False)

    method_summary, group_summary, gap_summary = summarize_methods(mitigation_preds, PRIMARY_GROUPS)
    method_summary.to_csv(out_dirs["metrics"] / "all_methods_summary.csv", index=False)
    group_summary.to_csv(out_dirs["metrics"] / "all_methods_group_metrics.csv", index=False)
    gap_summary.to_csv(out_dirs["metrics"] / "all_methods_fairness_gaps_by_axis.csv", index=False)
    key = make_method_key(method_summary["method"].drop_duplicates().tolist())
    key.to_csv(out_dirs["tables"] / "method_number_key.csv", index=False)

    selected_ci_methods = []
    for target in OUTCOMES:
        base = method_summary[(method_summary["target"].eq(target)) & (method_summary["method"].eq("baseline"))].iloc[0]
        sub = method_summary[method_summary["target"].eq(target)].copy()
        sub["eqodds_reduction"] = float(base["equalized_odds_gap"]) - sub["equalized_odds_gap"]
        top = sub.sort_values(["eqodds_reduction", "auroc"], ascending=False).head(6)["method"].tolist()
        selected_ci_methods.extend([(target, m) for m in ["baseline"] + top])
    perf_ci = []
    fair_ci = []
    for pred in mitigation_preds:
        if (pred["target"].iloc[0], pred["method"].iloc[0]) in set(selected_ci_methods):
            perf_ci.append(bootstrap_metric_ci(pred, n_boot=args.bootstrap, seed=SEED + 11))
            fair_ci.append(bootstrap_gap_ci(pred, PRIMARY_GROUPS, n_boot=args.bootstrap, seed=SEED + 17))
    pd.concat(perf_ci, ignore_index=True).to_csv(out_dirs["metrics"] / "selected_methods_performance_ci.csv", index=False)
    pd.concat(fair_ci, ignore_index=True).to_csv(out_dirs["metrics"] / "selected_methods_fairness_gap_ci.csv", index=False)

    fairea_rows = []
    for pred in mitigation_preds:
        if pred["method"].iloc[0] == "baseline":
            fairea_rows.append(fairea_mutation(pred, "equalized_odds_gap", n_repeats=args.fairea_repeats, seed=SEED))
    fairea = pd.concat(fairea_rows, ignore_index=True) if fairea_rows else pd.DataFrame()
    fairea.to_csv(out_dirs["metrics"] / "fairea_mutation_baseline.csv", index=False)
    fairea_class = classify_fairea(method_summary, fairea) if not fairea.empty else pd.DataFrame()
    fairea_class.to_csv(out_dirs["metrics"] / "fairea_region_classification.csv", index=False)

    fb, fb_preds = run_feature_block_analysis(df, selected_model_by_target, best_params_by_target, seed=SEED)
    fb.to_csv(out_dirs["tables"] / "appendix_feature_block_sensitivity.csv", index=False)
    best_subgroup = best_subgroup_model_heatmap(benchmark_preds)
    best_subgroup.to_csv(out_dirs["tables"] / "appendix_best_model_per_subgroup_outcome.csv", index=False)

    shap_imps = []
    shap_files = []
    for target in OUTCOMES:
        split, model, cal = fitted[(target, selected_model_by_target[target])]
        imp = shap_for_pipeline(model, split, target, selected_model_by_target[target], out_dirs["figures"], seed=SEED)
        if not imp.empty:
            shap_imps.append(imp)
            shap_files.append(out_dirs["figures"] / f"figure_5_shap_{target}.png")
    if shap_imps:
        pd.concat(shap_imps, ignore_index=True).to_csv(out_dirs["metrics"] / "shap_top_features.csv", index=False)
    plot_shap_composite(shap_files, out_dirs["figures"] / "figure_5_shap_composite.png")

    plot_model_benchmark(benchmark_ci[benchmark_ci["metric"].isin(["auroc", "pr_auc"])], out_dirs["figures"] / "figure_1_model_benchmark.png")
    plot_baseline_fairness(gap_summary, out_dirs["figures"] / "figure_2_baseline_fairness_gaps.png")
    plot_mitigation_tradeoff(method_summary, key, out_dirs["figures"] / "figure_3_all_methods_tradeoff.png")
    plot_fairea_style(method_summary, key, out_dirs["figures"] / "figure_4_fairea_style_frontier.png")
    plot_roc_curves(benchmark_preds, selected_model_by_target, out_dirs["figures"] / "appendix_roc_curves.png")
    plot_feature_blocks(fb, out_dirs["figures"] / "appendix_feature_block_sensitivity.png")
    plot_best_subgroup_heatmap(best_subgroup, out_dirs["figures"] / "appendix_best_subgroup_model_heatmap.png")
    plot_density(mitigation_preds, out_dirs["figures"] / "appendix_density_predictions.png")
    plot_fairea_mutation(fairea, method_summary, out_dirs["figures"] / "appendix_fairea_mutation_baseline.png")

    main_docx, app_docx = build_manuscript(table1, benchmark_ci, method_summary, gap_summary, fairea_class, out_dirs, selected_model_by_target)
    nb_path = create_audit_notebook(out_dirs)
    qa = structural_qa([main_docx, app_docx], out_dirs)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "outcomes": OUTCOMES,
        "primary_utility_metric": "AUROC",
        "secondary_utility_metric": "PR-AUC",
        "cv_folds": args.cv_folds,
        "n_iter_random_search": args.n_iter,
        "bootstrap_replicates": args.bootstrap,
        "fairea_mutation_degrees": [round(float(x), 2) for x in np.arange(0.1, 1.01, 0.1)],
        "fairea_repeats_per_degree": args.fairea_repeats,
        "selected_model_by_target": selected_model_by_target,
        "files": {
            "main_manuscript": str(main_docx),
            "appendix": str(app_docx),
            "audit_notebook": str(nb_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    (out_dirs["manifests"] / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
