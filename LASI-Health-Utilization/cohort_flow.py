import config
import json, pathlib, sys, argparse
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_revision import prepare
from core import partitions
RAW = str(config.RAW_INDIVIDUAL_DTA)
SRC = str(config.SOURCE_CSV)
PROC = str(config.PROCESSED_CSV)
OUT = config.RESULTS / 'cohort_flow'
OUT.mkdir(parents=True, exist_ok=True)
res = {}
raw = pd.read_stata(RAW, columns=['prim_key', 'hhid', 'dm005', 'rproxy'], convert_categoricals=False)
raw['prim_key'] = raw.prim_key.astype(str)
age = pd.to_numeric(raw.dm005, errors='coerce')
res['raw_records'] = int(len(raw))
res['raw_households'] = int(raw.hhid.nunique())
res['age_lt45_or_missing'] = int((~age.ge(45)).sum())
res['age_missing'] = int(age.isna().sum())
el = raw[age.ge(45)]
res['age_ge45'] = int(len(el))
res['rproxy_values_age_ge45'] = {str(k): int(v) for k, v in el.rproxy.value_counts(dropna=False).items()}
proc = pd.read_csv(PROC, usecols=['prim_key', 'hhid', 'outpatient_care_num', 'inpatient_care_num', 'indiaindividualweight'], dtype={'prim_key': str, 'hhid': str}, low_memory=False)
res['processed_rows'] = int(len(proc))
inproc = el.prim_key.isin(proc.prim_key)
res['age_ge45_in_processed'] = int(inproc.sum())
res['age_ge45_not_in_processed_by_rproxy'] = {str(k): int(v) for k, v in el.loc[~inproc, 'rproxy'].value_counts(dropna=False).items()}
res['age_ge45_in_processed_by_rproxy'] = {str(k): int(v) for k, v in el.loc[inproc, 'rproxy'].value_counts(dropna=False).items()}
args = argparse.Namespace(processed=pathlib.Path(PROC), source=pathlib.Path(SRC), design=None)
d = prepare(args)
res['analytic_n'] = int(len(d))
link = el.loc[inproc].merge(proc, on='prim_key', how='left')
link_age = link.merge(pd.read_csv(SRC, usecols=['prim_key', 'dm005'], dtype={'prim_key': str}), on='prim_key', how='left', suffixes=('', '_src'))
miss_out = link.outpatient_care_num.isna() | link.inpatient_care_num.isna()
res['linked_missing_any_outcome'] = int(miss_out.sum())
res['linked_missing_outpatient'] = int(link.outpatient_care_num.isna().sum())
res['linked_missing_hospitalization'] = int(link.inpatient_care_num.isna().sum())
res['linked_bad_weight'] = int((~(link.indiaindividualweight > 0)).sum())
src = pd.read_csv(SRC, usecols=['prim_key', 'stateid', 'hc002', 'hc003', 'hc005', 'hc006', 'hc007', 'hc202', 'hc302'], dtype={'prim_key': str, 'hc002': 'string', 'hc003': 'string', 'hc005': 'string', 'hc006': 'string', 'hc007': 'string'}, low_memory=False)
a = d[['prim_key', 'hhid', 'indiaindividualweight', 'region', 'caste', 'outpatient_care_num', 'inpatient_care_num']].merge(src, on='prim_key', how='left', validate='one_to_one')
nofac = a.hc002.str.strip().str.match('^16(\\.0+)?$', na=False) | a.hc002.str.strip().str.fullmatch('p', na=False)
noprov = a.hc003.str.strip().str.match('^9(\\.0+)?(\\s|$)', na=False)
res['hc202_missing_analytic'] = int(a.hc202.isna().sum())
res['hc202_missing_by_hc002_none'] = {'facility_none': int((a.hc202.isna() & nofac).sum()), 'other': int((a.hc202.isna() & ~nofac).sum())}
res['hc202_missing_by_hc003_none'] = {'provider_none': int((a.hc202.isna() & noprov).sum()), 'other': int((a.hc202.isna() & ~noprov).sum())}
res['hc202_missing_inpatient_value'] = {str(k): int(v) for k, v in a.loc[a.hc202.isna(), 'inpatient_care_num'].value_counts(dropna=False).head(5).items()}
res['hc002_top_values_when_hc202_missing'] = {str(k): int(v) for k, v in a.loc[a.hc202.isna(), 'hc002'].value_counts(dropna=False).head(6).items()}
res['hc302_missing_analytic'] = int(a.hc302.isna().sum())
res['hc302_missing_and_provider_none'] = int((a.hc302.isna() & noprov).sum())
for c in ('hc005', 'hc006', 'hc007'):
    res[f'{c}_answered_analytic'] = int(a[c].notna().sum())
res['hc005_values'] = {str(k): int(v) for k, v in a.hc005.value_counts().head(12).items()}
train, val, test = partitions(d.hhid.to_numpy(), 20261123)
t = a.iloc[test]
res['eval_n'] = int(len(t))
res['eval_hc202_missing'] = int(t.hc202.isna().sum())
w = t.indiaindividualweight
res['eval_weighted_prev_outpatient'] = float(np.average(t.outpatient_care_num > 0, weights=w))
res['eval_weighted_prev_hospitalization'] = float(np.average(t.inpatient_care_num > 0, weights=w))
res['cohort_weighted_prev_outpatient'] = float(np.average(a.outpatient_care_num > 0, weights=a.indiaindividualweight))
res['cohort_weighted_prev_hospitalization'] = float(np.average(a.inpatient_care_num > 0, weights=a.indiaindividualweight))
st = a.caste.eq('Scheduled tribe')
ne = a.region.eq('Northeast')
res['st_n'] = int(st.sum())
res['st_in_ne_n'] = int((st & ne).sum())
res['ne_n'] = int(ne.sum())
res['st_share_in_ne_unweighted'] = float((st & ne).sum() / st.sum())
res['ne_share_st_unweighted'] = float((st & ne).sum() / ne.sum())
res['st_share_in_ne_weighted'] = float(a.indiaindividualweight[st & ne].sum() / a.indiaindividualweight[st].sum())
res['ne_share_st_weighted'] = float(a.indiaindividualweight[st & ne].sum() / a.indiaindividualweight[ne].sum())
res['ne_share_of_sample_unweighted'] = float(ne.mean())
res['ne_share_of_population_weighted'] = float(a.indiaindividualweight[ne].sum() / a.indiaindividualweight.sum())
res['st_share_weighted'] = float(a.indiaindividualweight[st].sum() / a.indiaindividualweight.sum())
by_region_st = a[st].groupby('region').indiaindividualweight.sum() / a.indiaindividualweight[st].sum()
res['st_region_weighted'] = {k: round(float(v) * 100, 1) for k, v in by_region_st.items()}
(OUT / 'cohort_flow.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps(res, indent=1))
