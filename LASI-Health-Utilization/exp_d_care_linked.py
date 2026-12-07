import config
import sys, ast, json, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_revision as rr
from core import partitions, score_draws, interval
from sklearn.model_selection import GroupShuffleSplit
H = HERE.parents[1]
P = config.RESULTS / 'primary'
OUT = config.RESULTS / 'exp_d_care_linked'
CARE = ['influenza', 'pneumococcal', 'hepa_B', 'typhoid', 'dT', 'mlaria', 'dengue', 'chickungunya', 'tuberculosis', 'UTI']

class A:
    processed = str(config.PROCESSED_CSV)
    source = str(config.SOURCE_CSV)
    design = None

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(A.processed, usecols=['prim_key'] + CARE, dtype={'prim_key': str}, low_memory=False)
    nonnum = [c for c in CARE if not pd.api.types.is_numeric_dtype(raw[c])]
    rr.CAT |= set(nonnum)
    d = rr.prepare(A)
    if not set(CARE) <= set(d.columns):
        d = d.merge(raw, on='prim_key', how='left', validate='one_to_one')
    seed = 20261123
    g = d.hhid.to_numpy()
    w = d[rr.WEIGHT].to_numpy()
    train, val, test = partitions(g, seed)
    ia, ib = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3).split(val, groups=g[val]))
    val = np.r_[val[ia], val[ib]]
    folds = (val[:len(ia)], val[len(ia):], test)
    base = rr.DEMO + rr.SOCIAL + rr.HEALTH
    bench = pd.read_csv(P / 'benchmark.csv')
    cv = pd.read_csv(P / 'cv_search.csv')
    rows = []
    for outcome, (col, _, _) in rr.OUTCOMES.items():
        y = d[col].gt(0).astype(int).to_numpy()
        fam = bench[(bench.outcome == outcome) & bench.selected].family.iloc[0]
        params = ast.literal_eval(cv[(cv.outcome == outcome) & (cv.family == fam)].sort_values('mean_cv_auroc').params.iloc[-1])
        draws = {}
        for tag, cols in (('primary', base), ('with_care_linked', base + CARE)):
            X = rr.model_matrix(d[cols], train)
            est = rr.fitted_matrix(X, y, w[train], train, fam, params, seed)
            _, t = rr.scores(est, X, y, w, folds)
            draws[tag] = score_draws(y[test], w[test], t, g[test], 2000, seed)['auroc']
            iv = interval(draws[tag])
            rows.append(dict(outcome=outcome, family=fam, predictors=tag, n_predictors=len(cols), auroc=iv['estimate'], ci_low=iv['ci_low'], ci_high=iv['ci_high']))
            print(rows[-1], flush=True)
        dv = interval(draws['primary'] - draws['with_care_linked'])
        rows.append(dict(outcome=outcome, family=fam, predictors='difference (primary minus with care-linked)', n_predictors=None, auroc=dv['estimate'], ci_low=dv['ci_low'], ci_high=dv['ci_high']))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'care_linked_sensitivity.csv', index=False)
    json.dump(dict(seed=seed, bootstrap=2000, care_linked=CARE, nonnumeric_coded_as_categorical=nonnum), open(OUT / 'settings.json', 'w'), indent=1)
if __name__ == '__main__':
    main()
