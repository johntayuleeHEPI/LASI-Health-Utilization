import config
import sys, json, time, pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_revision as rr
from core import partitions
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from lightgbm import LGBMClassifier
OUT = config.RESULTS / 'exp_a_split_comparison'
OUT.mkdir(parents=True, exist_ok=True)
P = str(config.PROCESSED_CSV)
S = str(config.SOURCE_CSV)

class A:
    processed = P
    source = S
    design = None
t0 = time.time()
d = rr.prepare(A)
print('loaded', d.shape, round(time.time() - t0), 's', flush=True)
JULY_EXCL = {'any_outpatient_primary', 'any_hospitalization_primary', 'unmet_need_barrier_primary', 'unmet_need_barrier_plus_other_sensitivity', 'unmet_need_broad_sensitivity', 'unmet_need_original', 'unmetneed', 'outpatient_care_num', 'inpatient_care_num', 'prim_key', 'hhid', 'stateid', 'indiaindividualweight', 'stateindividualweight', 'hc005_raw', 'hc002_raw', 'hc003_raw', 'hc005_code', 'hc005_reason_group', 'outpatient_count_missing', 'inpatient_count_missing'}
raw_cols = pd.read_csv(P, nrows=0).columns
july = [c for c in raw_cols if c not in JULY_EXCL]
care_linked = [c for c in july if c in {'missing__hc003_raw', 'predictor_missing_count', 'predictor_missing_prop', 'influenza', 'pneumococcal', 'hepa_B', 'typhoid', 'dT', 'missing__influenza', 'missing__pneumococcal', 'missing__hepa_B', 'missing__typhoid', 'missing__dT', 'ht_clinical', 'hypertension'}]
july_clean = [c for c in july if c not in care_linked]
rev = rr.DEMO + rr.SOCIAL + rr.HEALTH
w = d[rr.WEIGHT].to_numpy()
g = d.hhid.to_numpy()

def mat(cols):
    x = d[cols].copy()
    for c in x:
        if not pd.api.types.is_numeric_dtype(x[c]):
            x[c] = x[c].astype(str).astype('category')
    return x
params = dict(n_estimators=500, num_leaves=31, max_depth=-1, min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, learning_rate=0.05, random_state=20261123, n_jobs=4, verbosity=-1)
tr_h, va_h, te_h = partitions(g, 20261123)
rows = []
for outcome, (col, _, _) in rr.OUTCOMES.items():
    y = d[col].gt(0).astype(int).to_numpy()
    ix = np.arange(len(y))
    dev_i, te_i = train_test_split(ix, test_size=0.2, stratify=y, random_state=20260510)
    tr_i, _ = train_test_split(dev_i, test_size=0.25, stratify=y[dev_i], random_state=20260510)
    shared = len(set(g[tr_i]) & set(g[te_i]))
    for fname, cols in (('primary_86', rev),):
        x = mat(cols)
        for sname, (tr, te) in (('individual', (tr_i, te_i)), ('household', (tr_h, te_h))):
            m = LGBMClassifier(**params).fit(x.iloc[tr], y[tr], sample_weight=w[tr] / w[tr].mean())
            p = m.predict_proba(x.iloc[te])[:, 1]
            rows.append(dict(outcome=outcome, features=fname, n_features=len(cols), split=sname, test_n=len(te), test_households_shared_with_train=shared if sname == 'individual' else 0, auroc=roc_auc_score(y[te], p, sample_weight=w[te]), average_precision=average_precision_score(y[te], p, sample_weight=w[te])))
            print(rows[-1], round(time.time() - t0), 's', flush=True)
        if fname == 'july_all':
            imp = pd.Series(m.booster_.feature_importance('gain'), index=x.columns).sort_values(ascending=False)
            imp.head(25).to_csv(OUT / f'july_all_gain_top25_{outcome}.csv')
pd.DataFrame(rows).to_csv(OUT / 'auroc_decomposition.csv', index=False)
json.dump(dict(care_linked=care_linked, n_july=len(july), params=params, seeds=[20261123, 20260510]), open(OUT / 'settings.json', 'w'), indent=2)
print('done', round(time.time() - t0), 's')
