from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ID_COLUMNS = {"prim_key", "hhid", "stateid"}
WEIGHT_COLUMNS = {"indiaindividualweight", "stateindividualweight"}
COUNT_OUTCOMES = {"outpatient_care_num", "inpatient_care_num"}
DERIVED_OUTCOMES = {
    "any_outpatient_primary",
    "any_hospitalization_primary",
    "unmet_need_barrier_primary",
    "unmet_need_barrier_plus_other_sensitivity",
    "unmet_need_broad_sensitivity",
    "unmet_need_original",
}
RAW_AUDIT_COLUMNS = {
    "hc005_raw",
    "hc005_code",
    "hc005_reason_group",
    "outpatient_count_missing",
    "inpatient_count_missing",
    "predictor_missing_count",
    "predictor_missing_prop",
}

HC005_BARRIER_CODES = {2, 3, 4, 5, 7, 8, 10, 11}
HC005_LOW_NEED_OR_SELF_CARE_CODES = {6, 9}
HC005_OTHER_CODES = {12}
HC005_NOT_SICK_CODES = {1}

MPCE_LABELS = {
    1: "Lowest",
    2: "Lower middle",
    3: "Middle",
    4: "Upper middle",
    5: "Highest",
}


@dataclass(frozen=True)
class BuildConfig:
    derived_path: Path
    raw_combined_path: Path
    raw_combined2_path: Path | None
    output_path: Path
    audit_dir: Path
    missing_flag_min_pct: float = 0.0
    missing_flag_max_pct: float = 0.5


def normalize_prim_key(series: pd.Series) -> pd.Series:
    """Return stable string IDs for LASI prim_key values read from CSV/Stata."""
    numeric = pd.to_numeric(series, errors="coerce")
    normalized = numeric.round().astype("Int64").astype("string")
    fallback = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return normalized.where(numeric.notna(), fallback)


def _read_csv_usecols(path: Path, usecols: Iterable[str]) -> pd.DataFrame:
    available = pd.read_csv(path, nrows=0).columns.tolist()
    selected = [c for c in usecols if c in available]
    missing = sorted(set(usecols) - set(selected))
    if missing:
        print(f"Warning: {path.name} missing requested columns: {missing}")
    return pd.read_csv(path, usecols=selected, low_memory=False)


def extract_leading_code(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    codes = text.str.extract(r"^(\d+)", expand=False)
    return pd.to_numeric(codes, errors="coerce").astype("Int64")


def classify_hc005_reason(code: object) -> str:
    if pd.isna(code):
        return "missing_or_not_asked"
    code_int = int(code)
    if code_int in HC005_NOT_SICK_CODES:
        return "did_not_get_sick"
    if code_int in HC005_BARRIER_CODES:
        return "barrier_primary"
    if code_int in HC005_LOW_NEED_OR_SELF_CARE_CODES:
        return "low_need_or_self_care"
    if code_int in HC005_OTHER_CODES:
        return "other_unspecified"
    return "unknown_code"


def add_rebuilt_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["outpatient_count_missing"] = out["outpatient_care_num"].isna().astype("int8")
    out["inpatient_count_missing"] = out["inpatient_care_num"].isna().astype("int8")

    out["any_outpatient_primary"] = np.where(
        out["outpatient_care_num"].isna(),
        np.nan,
        (out["outpatient_care_num"].astype(float) > 0).astype("int8"),
    )
    out["any_hospitalization_primary"] = np.where(
        out["inpatient_care_num"].isna(),
        np.nan,
        (out["inpatient_care_num"].astype(float) > 0).astype("int8"),
    )

    out["hc005_code"] = extract_leading_code(out["hc005_raw"])
    out["hc005_reason_group"] = out["hc005_code"].map(classify_hc005_reason)

    out["unmet_need_barrier_primary"] = out["hc005_code"].isin(HC005_BARRIER_CODES).astype("int8")
    out["unmet_need_barrier_plus_other_sensitivity"] = out["hc005_code"].isin(
        HC005_BARRIER_CODES | HC005_OTHER_CODES
    ).astype("int8")
    out["unmet_need_broad_sensitivity"] = (
        out["hc005_code"].notna() & ~out["hc005_code"].isin(HC005_NOT_SICK_CODES)
    ).astype("int8")

    if "unmetneed" in out.columns:
        out["unmet_need_original"] = pd.to_numeric(out["unmetneed"], errors="coerce").astype("Int64")
    else:
        out["unmet_need_original"] = out["unmet_need_broad_sensitivity"].astype("Int64")

    if "MPCE" in out.columns:
        mpce_num = pd.to_numeric(out["MPCE"], errors="coerce").astype("Int64")
        out["MPCE_quintile_label"] = mpce_num.map(MPCE_LABELS).astype("string")

    if "hh1cperc" in out.columns:
        out["log_hh1cperc"] = np.log1p(pd.to_numeric(out["hh1cperc"], errors="coerce"))

    return out


def add_predictor_missing_flags(df: pd.DataFrame, min_pct: float, max_pct: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    excluded = ID_COLUMNS | WEIGHT_COLUMNS | COUNT_OUTCOMES | DERIVED_OUTCOMES | RAW_AUDIT_COLUMNS | {"unmetneed"}
    predictor_cols = [c for c in out.columns if c not in excluded]
    missing = out[predictor_cols].isna().sum().rename("missing_count").reset_index()
    missing = missing.rename(columns={"index": "column"})
    missing["missing_pct"] = missing["missing_count"] / len(out)
    missing["dtype"] = missing["column"].map(lambda c: str(out[c].dtype))
    missing["role"] = np.where(missing["column"].isin(["caste", "MPCE", "gender", "region", "residence", "state"]), "group_or_sensitive", "candidate_predictor")

    missing_cols = missing.loc[
        (missing["missing_pct"] > min_pct) & (missing["missing_pct"] <= max_pct),
        "column",
    ].tolist()
    for col in missing_cols:
        safe = re.sub(r"[^0-9A-Za-z_]+", "_", col).strip("_")
        out[f"missing__{safe}"] = out[col].isna().astype("int8")

    out["predictor_missing_count"] = out[predictor_cols].isna().sum(axis=1).astype("int16")
    out["predictor_missing_prop"] = out["predictor_missing_count"] / max(len(predictor_cols), 1)
    return out, missing.sort_values(["missing_pct", "column"], ascending=[False, True])


def weighted_prevalence(y: pd.Series, weight: pd.Series | None = None) -> float:
    mask = y.notna()
    if mask.sum() == 0:
        return np.nan
    yy = pd.to_numeric(y.loc[mask], errors="coerce")
    mask2 = yy.notna()
    yy = yy.loc[mask2].astype(float)
    if weight is None:
        return float(yy.mean())
    ww = pd.to_numeric(weight.loc[mask].loc[mask2], errors="coerce")
    valid = ww.notna() & (ww > 0)
    if valid.sum() == 0:
        return np.nan
    return float(np.average(yy.loc[valid], weights=ww.loc[valid]))


def build_outcome_prevalence(df: pd.DataFrame) -> pd.DataFrame:
    outcomes = [
        "unmet_need_barrier_primary",
        "unmet_need_barrier_plus_other_sensitivity",
        "unmet_need_broad_sensitivity",
        "unmet_need_original",
        "any_outpatient_primary",
        "any_hospitalization_primary",
    ]
    rows = []
    for outcome in outcomes:
        if outcome not in df.columns:
            continue
        y = pd.to_numeric(df[outcome], errors="coerce")
        rows.append(
            {
                "outcome": outcome,
                "n_nonmissing": int(y.notna().sum()),
                "n_positive": int((y == 1).sum(skipna=True)),
                "prevalence_unweighted": weighted_prevalence(y),
                "prevalence_india_weighted": weighted_prevalence(y, df.get("indiaindividualweight")),
                "prevalence_state_weighted": weighted_prevalence(y, df.get("stateindividualweight")),
            }
        )
    return pd.DataFrame(rows)


def build_group_prevalence(df: pd.DataFrame) -> pd.DataFrame:
    outcomes = [
        "unmet_need_barrier_primary",
        "unmet_need_broad_sensitivity",
        "any_outpatient_primary",
        "any_hospitalization_primary",
    ]
    groups = ["caste", "MPCE_quintile_label", "gender", "region", "residence"]
    rows = []
    for group in groups:
        if group not in df.columns:
            continue
        for level, sub in df.groupby(group, dropna=False):
            for outcome in outcomes:
                y = pd.to_numeric(sub[outcome], errors="coerce")
                rows.append(
                    {
                        "group": group,
                        "level": str(level),
                        "outcome": outcome,
                        "n": int(len(sub)),
                        "n_nonmissing": int(y.notna().sum()),
                        "n_positive": int((y == 1).sum(skipna=True)),
                        "prevalence_unweighted": weighted_prevalence(y),
                        "prevalence_india_weighted": weighted_prevalence(y, sub.get("indiaindividualweight")),
                    }
                )
    return pd.DataFrame(rows)


def build_analysis_dataset(config: BuildConfig) -> pd.DataFrame:
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.audit_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(config.derived_path, low_memory=False)
    base["prim_key"] = normalize_prim_key(base["prim_key"])
    if base["prim_key"].duplicated().any():
        dupes = int(base["prim_key"].duplicated().sum())
        raise ValueError(f"derived data has duplicated prim_key values: {dupes}")

    raw1_cols = ["prim_key", "hhid", "stateid", "hc005", "hc002", "hc003"]
    raw1 = _read_csv_usecols(config.raw_combined_path, raw1_cols)
    raw1["prim_key"] = normalize_prim_key(raw1["prim_key"])
    raw1 = raw1.drop_duplicates("prim_key")
    raw1 = raw1.rename(columns={"hc005": "hc005_raw", "hc002": "hc002_raw", "hc003": "hc003_raw"})

    merged = base.merge(raw1, on="prim_key", how="left", validate="one_to_one")

    if config.raw_combined2_path is not None and config.raw_combined2_path.exists():
        raw2 = _read_csv_usecols(config.raw_combined2_path, ["prim_key", "hh1cperc"])
        raw2["prim_key"] = normalize_prim_key(raw2["prim_key"])
        raw2 = raw2.drop_duplicates("prim_key")
        merged = merged.merge(raw2, on="prim_key", how="left", validate="one_to_one")

    merged = add_rebuilt_outcomes(merged)
    merged, predictor_missingness = add_predictor_missing_flags(
        merged,
        min_pct=config.missing_flag_min_pct,
        max_pct=config.missing_flag_max_pct,
    )

    outcome_prevalence = build_outcome_prevalence(merged)
    group_prevalence = build_group_prevalence(merged)
    hc005_counts = (
        merged.groupby(["hc005_reason_group", "hc005_code", "hc005_raw"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values("n", ascending=False)
    )
    sample_flow = pd.DataFrame(
        [
            {"step": "derived_df_with_weights rows", "n": len(base)},
            {"step": "after merge raw hhid/stateid/hc005", "n": len(merged)},
            {"step": "missing hhid after merge", "n": int(merged["hhid"].isna().sum())},
            {"step": "missing stateid after merge", "n": int(merged["stateid"].isna().sum())},
            {"step": "outpatient count missing", "n": int(merged["outpatient_count_missing"].sum())},
            {"step": "inpatient count missing", "n": int(merged["inpatient_count_missing"].sum())},
            {"step": "barrier unmet positive", "n": int(merged["unmet_need_barrier_primary"].sum())},
            {"step": "broad unmet positive", "n": int(merged["unmet_need_broad_sensitivity"].sum())},
        ]
    )

    predictor_missingness.to_csv(config.audit_dir / "predictor_missingness.csv", index=False)
    outcome_prevalence.to_csv(config.audit_dir / "outcome_prevalence.csv", index=False)
    group_prevalence.to_csv(config.audit_dir / "group_prevalence.csv", index=False)
    hc005_counts.to_csv(config.audit_dir / "hc005_reason_counts.csv", index=False)
    sample_flow.to_csv(config.audit_dir / "sample_flow.csv", index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "derived_path": str(config.derived_path),
        "raw_combined_path": str(config.raw_combined_path),
        "raw_combined2_path": str(config.raw_combined2_path) if config.raw_combined2_path else None,
        "output_path": str(config.output_path),
        "n_rows": int(len(merged)),
        "n_columns": int(merged.shape[1]),
        "outcomes": outcome_prevalence.to_dict(orient="records"),
    }
    (config.audit_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    merged.to_csv(config.output_path, index=False)
    return merged
