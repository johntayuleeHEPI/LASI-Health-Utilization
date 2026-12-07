import config
import sys, json, ast, time, pathlib
import numpy as np
import pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], 'selected']
import run_revision as rr
import exp_b_constrained_balanced as eb
from core import partitions, threshold, support, paired_decisions, interval
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit
OUT = config.RESULTS / 'exp_f_constrained_spillover'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = rr.prepare(eb.A)
    grp = d.hhid.to_numpy()
    w = d[rr.WEIGHT].to_numpy()
    train, val, test = partitions(grp, eb.SEED)
    ia, ib = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=eb.SEED + 3).split(val, groups=grp[val]))
    val = np.r_[val[ia], val[ib]]
    folds = (val[:len(ia)], val[len(ia):], test)
    enc = rr.model_matrix(d[rr.DEMO + rr.SOCIAL + rr.HEALTH], train)
    cv = pd.read_csv(eb.PRIMARY / 'cv_search.csv')
    rows = []
    for outcome, (col, _, _) in rr.OUTCOMES.items():
        y = d[col].gt(0).astype(int).to_numpy()
        yt, wt, yv, wv = (y[test], w[test], y[val], w[val])
        fam = pd.read_csv(eb.PRIMARY / 'benchmark.csv').query('outcome == @outcome and selected').family.iloc[0]
        params = ast.literal_eval(cv[(cv.outcome == outcome) & (cv.family == fam)].sort_values('mean_cv_auroc').iloc[-1].params)
        est = rr.fitted_matrix(enc, y, w[train], train, fam, params, eb.SEED)
        v0, t0s = rr.scores(est, enc, y, w, folds)
        zt0 = (t0s >= threshold(yv, v0, wv)).astype(float)

        def fit_cost(label, cost):
            m = DummyClassifier(strategy='constant', constant=label[0]) if np.all(label == label[0]) else rr.model(fam, params, eb.SEED)
            return m.fit(enc[train], label, sample_weight=cost / cost.mean())
        audit = {}
        for axis in rr.AXES:
            ga = d[axis].to_numpy()
            audit[axis] = (ga[test], [z['level'] for z in support(yt, wt, ga[test], grp[test]) if z['stable']])
        for target in rr.AXES:
            g = d[target].to_numpy()
            gv = g[val]
            elig_v = [z['level'] for z in support(yv, wv, gv, grp[val]) if z['stable']]
            tr_lv = {z['level'] for z in support(y[train], w[train], g[train], grp[train]) if z['stable']}
            pols, _ = eb.constrained(enc, y, w, train, val, test, (g[train], gv), sorted(tr_lv.intersection(elig_v)), fit_cost, True)
            names = ['baseline'] + list(pols)
            for audited, (gt, levels) in audit.items():
                st = paired_decisions(yt, wt, gt, grp[test], [zt0] + list(pols.values()), levels, eb.B, eb.SEED)
                for j, n in enumerate(names):
                    iv, dv = (interval(st['eo_gap'][:, j]), interval(st['eo_gap'][:, j] - st['eo_gap'][:, 0]))
                    rows.append(dict(outcome=outcome, family=fam, target_axis=target, audited_axis=audited, method=n.replace('_balanced', ''), estimate=iv['estimate'], ci_low=iv['ci_low'], ci_high=iv['ci_high'], delta_estimate=dv['estimate'], delta_ci_low=dv['ci_low'], delta_ci_high=dv['ci_high'], delta_valid_replicates=dv['valid_replicates']))
            print(outcome, target, f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'constrained_spillover.csv', index=False)
    json.dump(dict(seed=eb.SEED, bootstrap=eb.B, source='experiment B settings'), open(OUT / 'settings.json', 'w'), indent=1)
    print('done', f'{time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
