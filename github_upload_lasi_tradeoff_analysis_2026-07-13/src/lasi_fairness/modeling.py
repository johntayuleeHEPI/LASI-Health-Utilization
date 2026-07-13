from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable

import numpy as np
import pandas as pd


OUTCOME_COLUMNS = {
    "any_outpatient_primary",
    "any_hospitalization_primary",
    "unmet_need_barrier_primary",
    "unmet_need_barrier_plus_other_sensitivity",
    "unmet_need_broad_sensitivity",
    "unmet_need_original",
    "unmetneed",
    "outpatient_care_num",
    "inpatient_care_num",
}

ID_WEIGHT_AUDIT_COLUMNS = {
    "prim_key",
    "hhid",
    "stateid",
    "indiaindividualweight",
    "stateindividualweight",
    "hc005_raw",
    "hc002_raw",
    "hc003_raw",
    "hc005_code",
    "hc005_reason_group",
    "outpatient_count_missing",
    "inpatient_count_missing",
}

SENSITIVE_COLUMNS = {"caste", "MPCE", "MPCE_quintile_label", "gender", "region", "residence", "state"}


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series
    w_train: pd.Series
    w_valid: pd.Series
    w_test: pd.Series
    meta_train: pd.DataFrame
    meta_valid: pd.DataFrame
    meta_test: pd.DataFrame


class LogisticScoreCalibrator:
    def __init__(self):
        self.model = None

    def fit(self, scores, y, sample_weight=None):
        from sklearn.linear_model import LogisticRegression

        scores = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(y, dtype=int)
        eps = 1e-6
        logits = np.log(np.clip(scores, eps, 1 - eps) / np.clip(1 - scores, eps, 1 - eps)).reshape(-1, 1)
        self.model = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
        self.model.fit(logits, y, sample_weight=sample_weight)
        return self

    def predict(self, scores):
        if self.model is None:
            raise RuntimeError("Calibrator is not fitted.")
        scores = np.asarray(scores, dtype=float).reshape(-1, 1)
        eps = 1e-6
        logits = np.log(np.clip(scores, eps, 1 - eps) / np.clip(1 - scores, eps, 1 - eps)).reshape(-1, 1)
        return self.model.predict_proba(logits)[:, 1]


def normalize_weights(weights: pd.Series) -> pd.Series:
    w = pd.to_numeric(weights, errors="coerce").astype(float)
    positive = w > 0
    if positive.sum() == 0:
        return pd.Series(np.ones(len(w)), index=w.index)
    median = w.loc[positive].median()
    if not np.isfinite(median) or median <= 0:
        median = w.loc[positive].mean()
    return w.fillna(median).clip(lower=1e-9) / median


def make_stratify_labels(df: pd.DataFrame, target: str, group_cols: Iterable[str] = ("caste", "MPCE_quintile_label")):
    y = pd.to_numeric(df[target], errors="coerce").astype("Int64").astype("string")
    labels = y.copy()
    for col in group_cols:
        if col in df.columns:
            labels = labels + "|" + df[col].astype("string").fillna("missing")
    counts = labels.value_counts()
    if counts.min() < 2:
        return y
    return labels


def prepare_features(
    df: pd.DataFrame,
    target: str,
    weight_col: str = "indiaindividualweight",
    include_sensitive: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    excluded = set(OUTCOME_COLUMNS) | set(ID_WEIGHT_AUDIT_COLUMNS)
    if not include_sensitive:
        excluded |= SENSITIVE_COLUMNS
    feature_cols = [c for c in df.columns if c not in excluded]
    y = pd.to_numeric(df[target], errors="coerce")
    mask = y.notna()
    X = df.loc[mask, feature_cols].copy()
    y = y.loc[mask].astype(int)
    if weight_col in df.columns:
        w = normalize_weights(df.loc[mask, weight_col])
    else:
        w = pd.Series(np.ones(mask.sum()), index=X.index)
    meta_cols = [
        c
        for c in [
            "prim_key",
            "hhid",
            "caste",
            "MPCE",
            "MPCE_quintile_label",
            "gender",
            "region",
            "residence",
            "state",
            "stateid",
            weight_col,
        ]
        if c in df.columns
    ]
    meta = df.loc[mask, meta_cols].copy()
    return X, y, w, meta


def split_train_valid_test(
    df: pd.DataFrame,
    target: str,
    weight_col: str = "indiaindividualweight",
    include_sensitive: bool = True,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 20260510,
) -> SplitData:
    from sklearn.model_selection import train_test_split

    X, y, w, meta = prepare_features(df, target, weight_col=weight_col, include_sensitive=include_sensitive)
    working = pd.concat([X, y.rename(target), w.rename("_weight")], axis=1)
    stratify = make_stratify_labels(pd.concat([meta, y.rename(target)], axis=1), target)
    (
        X_train_valid,
        X_test,
        y_train_valid,
        y_test,
        w_train_valid,
        w_test,
        meta_train_valid,
        meta_test,
        strat_train_valid,
        _strat_test,
    ) = train_test_split(
        X,
        y,
        w,
        meta,
        stratify,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    stratify_valid = strat_train_valid
    if stratify_valid.value_counts().min() < 2:
        stratify_valid = y_train_valid
    X_train, X_valid, y_train, y_valid, w_train, w_valid, meta_train, meta_valid = train_test_split(
        X_train_valid,
        y_train_valid,
        w_train_valid,
        meta_train_valid,
        test_size=validation_size,
        random_state=random_state,
        stratify=stratify_valid,
    )
    return SplitData(X_train, X_valid, X_test, y_train, y_valid, y_test, w_train, w_valid, w_test, meta_train, meta_valid, meta_test)


def build_preprocessor(X: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    categorical_cols = X.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_cols),
            ("cat", categorical, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def make_estimator(model_name: str, X: pd.DataFrame, random_state: int = 20260510):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    preprocessor = build_preprocessor(X)
    if model_name == "logistic":
        estimator = LogisticRegression(max_iter=1000, solver="liblinear", random_state=random_state)
    elif model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        estimator = LGBMClassifier(
            objective="binary",
            n_estimators=500,
            learning_rate=0.03,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    elif model_name == "xgboost":
        from xgboost import XGBClassifier

        xgb_device = os.environ.get("LASI_XGBOOST_DEVICE", "cuda")
        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device=xgb_device,
            n_estimators=500,
            learning_rate=0.03,
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def param_distributions(model_name: str) -> dict:
    if model_name == "logistic":
        return {
            "model__C": np.logspace(-3, 2, 20),
            "model__class_weight": [None, "balanced"],
        }
    if model_name == "lightgbm":
        return {
            "model__num_leaves": [15, 31, 63, 127],
            "model__max_depth": [-1, 3, 5, 7],
            "model__min_child_samples": [10, 20, 50, 100],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [0.0, 0.1, 1.0, 5.0, 10.0],
        }
    if model_name == "xgboost":
        return {
            "model__max_depth": [2, 3, 4, 5],
            "model__min_child_weight": [1, 5, 10],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__reg_lambda": [0.0, 0.1, 1.0, 5.0, 10.0],
            "model__reg_alpha": [0.0, 0.1, 1.0],
        }
    raise ValueError(model_name)


def fit_tuned_model(
    split: SplitData,
    model_name: str,
    n_iter: int = 25,
    cv_folds: int = 5,
    random_state: int = 20260510,
    scoring: str = "average_precision",
):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

    cv_scoring_label = str(scoring)
    search_scoring = scoring
    if scoring == "average_precision":
        cv_scoring_label = "survey_weighted_average_precision"

        def search_scoring(estimator, X_eval, y_eval):
            y_score = estimator.predict_proba(X_eval)[:, 1]
            sample_weight = split.w_train.reindex(X_eval.index) if hasattr(X_eval, "index") else None
            return average_precision_score(y_eval, y_score, sample_weight=sample_weight)

    elif scoring == "roc_auc":
        cv_scoring_label = "survey_weighted_roc_auc"

        def search_scoring(estimator, X_eval, y_eval):
            y_score = estimator.predict_proba(X_eval)[:, 1]
            sample_weight = split.w_train.reindex(X_eval.index) if hasattr(X_eval, "index") else None
            return roc_auc_score(y_eval, y_score, sample_weight=sample_weight)

    search_n_jobs = int(os.environ.get("LASI_SEARCH_N_JOBS", "1"))
    estimator = make_estimator(model_name, split.X_train, random_state=random_state)
    params = param_distributions(model_name)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=params,
        n_iter=n_iter,
        scoring=search_scoring,
        cv=cv,
        n_jobs=search_n_jobs,
        random_state=random_state,
        verbose=1,
        refit=True,
    )
    search.fit(split.X_train, split.y_train, model__sample_weight=split.w_train)
    best = search.best_estimator_
    valid_raw = best.predict_proba(split.X_valid)[:, 1]
    calibrator = LogisticScoreCalibrator().fit(valid_raw, split.y_valid, sample_weight=split.w_valid)
    cv_results = pd.DataFrame(search.cv_results_)
    cv_results["cv_scoring"] = cv_scoring_label
    return best, calibrator, cv_results


def predict_split(model, calibrator, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    raw = model.predict_proba(X)[:, 1]
    calibrated = calibrator.predict(raw)
    return raw, calibrated


def build_prediction_frame(split_name: str, meta: pd.DataFrame, y: pd.Series, weight: pd.Series, raw_score, calibrated_score) -> pd.DataFrame:
    out = meta.reset_index(drop=True).copy()
    out["split"] = split_name
    out["y_true"] = y.reset_index(drop=True).astype(int)
    out["sample_weight"] = weight.reset_index(drop=True).astype(float)
    out["score_raw"] = raw_score
    out["score_calibrated"] = calibrated_score
    return out
