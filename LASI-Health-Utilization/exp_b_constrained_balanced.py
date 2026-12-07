import config
import sys, json, ast, time, pathlib, itertools
import numpy as np
import pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_revision as rr
from core import partitions, threshold, rates, support, paired_decisions, interval
from scipy.optimize import linprog
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit
PRIMARY = config.RESULTS / 'primary'
FAMILY = sys.argv[1] if len(sys.argv) > 1 else 'logistic'
OUT = config.RESULTS / ('exp_b_constrained_balanced' if FAMILY == 'logistic' else f'exp_b_constrained_balanced_{FAMILY}')

class A:
    processed = str(config.PROCESSED_CSV)
    source = str(config.SOURCE_CSV)
    design = None
SEED, B = (20261123, 2000)

def constrained(x, y, w, train, valid, test, gv, levels, fit_cost, balanced, iterations=16, bound=3.0, eta=3.0, eps=0.02):
    ytr, wtr, g = (y[train], w[train], gv[0])
    moments = []
    for cls in (0, 1):
        for a, b in itertools.combinations(levels, 2):
            ma, mb = ((g == a) & (ytr == cls), (g == b) & (ytr == cls))
            if ma.any() and mb.any():
                row = wtr * ma / wtr[ma].sum() - wtr * mb / wtr[mb].sum()
                moments.extend((row, -row))
    a = np.vstack(moments)
    if balanced:
        cost = wtr * (1 - ytr) / wtr[ytr == 0].sum() - wtr * ytr / wtr[ytr == 1].sum()
    else:
        cost = wtr * (1 - 2 * ytr) / wtr.sum()
    dual = np.zeros(len(a))
    cands = []
    for _ in range(iterations):
        e = np.exp(dual - dual.max())
        lam = bound * e / (np.exp(-dual.max()) + e.sum())
        c = cost + lam @ a
        est = fit_cost((c < 0).astype(int), np.maximum(abs(c), 1e-12))
        cands.append(est)
        dual = np.clip(dual + eta * (a @ est.predict(x[train]) - eps), -40, 40)

    def dec(ix):
        return np.column_stack([np.zeros(len(ix)), np.ones(len(ix))] + [m.predict(x[ix]) for m in cands])
    val = dec(valid)
    yv, wv = (y[valid], w[valid])
    if balanced:
        cost_v = (wv * (1 - yv) / wv[yv == 0].sum() - wv * yv / wv[yv == 1].sum()) @ val
    else:
        cost_v = wv * (1 - 2 * yv) / wv.sum() @ val
    av = []
    for cls in (0, 1):
        for l, r in itertools.combinations(levels, 2):
            ml, mr = ((gv[1] == l) & (yv == cls), (gv[1] == r) & (yv == cls))
            if ml.any() and mr.any():
                row = (wv * ml / wv[ml].sum() - wv * mr / wv[mr].sum()) @ val
                av.extend((row, -row))
    av = np.vstack(av)
    pol, mix = ({}, [])
    for tol in (0.02, 0.05):
        res = linprog(cost_v, A_ub=av, b_ub=np.full(len(av), tol), A_eq=np.ones((1, len(cost_v))), b_eq=[1], bounds=(0, 1), method='highs')
        assert res.success, res.message
        name = f"C{int(round(tol * 100)):02d}_{('balanced' if balanced else 'archived')}"
        pol[name] = dec(test) @ res.x
        for i, p in enumerate(res.x):
            if p > 1e-09:
                comp = 'flag_none' if i == 0 else 'flag_all' if i == 1 else f'best_response_{i - 1}'
                mix.append(dict(method=name, component=comp, probability=p, validation_max_moment=float((av @ res.x).max()), validation_objective=float(cost_v @ res.x)))
    return (pol, mix)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    d = rr.prepare(A)
    grp = d.hhid.to_numpy()
    w = d[rr.WEIGHT].to_numpy()
    train, val, test = partitions(grp, SEED)
    ia, ib = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED + 3).split(val, groups=grp[val]))
    val = np.r_[val[ia], val[ib]]
    folds = (val[:len(ia)], val[len(ia):], test)
    feats = rr.DEMO + rr.SOCIAL + rr.HEALTH
    enc = rr.model_matrix(d[feats], train)
    cv = pd.read_csv(PRIMARY / 'cv_search.csv')
    dm = pd.read_csv(PRIMARY / 'decision_metrics.csv')
    gaps, levels_out, mixes, repro = ([], [], [], [])
    for outcome, (col, _, _) in rr.OUTCOMES.items():
        y = d[col].gt(0).astype(int).to_numpy()
        yt, wt, yv, wv = (y[test], w[test], y[val], w[val])
        fam = pd.read_csv(PRIMARY / 'benchmark.csv').query('outcome == @outcome and selected').family.iloc[0] if FAMILY == 'selected' else FAMILY
        lg = cv[(cv.outcome == outcome) & (cv.family == fam)].sort_values('mean_cv_auroc').iloc[-1]
        params = ast.literal_eval(lg.params)
        est = rr.fitted_matrix(enc, y, w[train], train, fam, params, SEED)
        v0, t0s = rr.scores(est, enc, y, w, folds)
        cut0 = threshold(yv, v0, wv)
        zt0 = (t0s >= cut0).astype(float)
        ref = dm[(dm.outcome == outcome) & (dm.family == fam) & (dm.method == 'baseline') & (dm.axis == 'caste')].iloc[0]
        got = rates(yt, zt0, wt)
        repro.append(dict(outcome=outcome, params=str(params), cutoff=cut0, archived_balanced_accuracy=ref.balanced_accuracy, reproduced_balanced_accuracy=got['balanced_accuracy'], archived_selection=ref.selection, reproduced_selection=got['selection']))
        print(repro[-1], flush=True)

        def fit_cost(label, cost):
            m = DummyClassifier(strategy='constant', constant=label[0]) if np.all(label == label[0]) else rr.model(fam, params, SEED)
            return m.fit(enc[train], label, sample_weight=cost / cost.mean())
        for axis in rr.AXES:
            g = d[axis].to_numpy()
            gv, gt = (g[val], g[test])
            elig_v = [z['level'] for z in support(yv, wv, gv, grp[val]) if z['stable']]
            tr_lv = {z['level'] for z in support(y[train], w[train], g[train], grp[train]) if z['stable']}
            allowed = sorted(tr_lv.intersection(elig_v))
            levels = [z['level'] for z in support(yt, wt, gt, grp[test]) if z['stable']]
            pols = {'baseline': zt0}
            for bal in (True,):
                p, m = constrained(enc, y, w, train, val, test, (g[train], gv), allowed, fit_cost, bal)
                pols.update(p)
                mixes.extend((dict(outcome=outcome, axis=axis, **r) for r in m))
            names = list(pols)
            st = paired_decisions(yt, wt, gt, grp[test], list(pols.values()), levels, B, SEED)
            e0 = st['eo_gap'][:, 0]
            for j, n in enumerate(names):
                row = dict(outcome=outcome, axis=axis, method=n)
                for met in ('eo_gap', 'tpr_gap', 'fpr_gap', 'selection_gap'):
                    iv = interval(st[met][:, j])
                    dv = interval(st[met][:, j] - st[met][:, 0])
                    row |= {met: iv['estimate'], f'{met}_lo': iv['ci_low'], f'{met}_hi': iv['ci_high'], f'd_{met}': dv['estimate'], f'd_{met}_lo': dv['ci_low'], f'd_{met}_hi': dv['ci_high']}
                for met in ('balanced_accuracy', 'tpr', 'fpr', 'ppv', 'selection', 'fp_per_1000', 'fn_per_1000'):
                    iv = interval(st[met][:, 0, j])
                    dv = interval(st[met][:, 0, j] - st[met][:, 0, 0])
                    row |= {met: iv['estimate'], f'{met}_lo': iv['ci_low'], f'{met}_hi': iv['ci_high'], f'd_{met}': dv['estimate'], f'd_{met}_lo': dv['ci_low'], f'd_{met}_hi': dv['ci_high']}
                gap = st['eo_gap'][:, j]
                comp = (e0 > 0) & (gap <= e0) & (gap >= 0)
                frac = np.divide(gap, e0, out=np.zeros_like(gap), where=e0 > 0)
                margin = np.where(comp, st['balanced_accuracy'][:, 0, j] - (0.5 + (st['balanced_accuracy'][:, 0, 0] - 0.5) * frac), np.nan)
                iv = interval(margin)
                row |= dict(ref_margin=iv['estimate'], ref_margin_lo=iv['ci_low'], ref_margin_hi=iv['ci_high'], ref_valid=iv['valid_replicates'])
                gaps.append(row)
                for i, lev in enumerate(['Overall'] + levels):
                    levels_out.append(dict(outcome=outcome, axis=axis, method=n, level=lev, tpr=st['tpr'][0, i, j], fpr=st['fpr'][0, i, j], selection=st['selection'][0, i, j], ppv=st['ppv'][0, i, j]))
            print(outcome, axis, f'{time.time() - t_start:.0f}s', flush=True)
    pd.DataFrame(repro).to_csv(OUT / 'baseline_reproduction.csv', index=False)
    pd.DataFrame(gaps).to_csv(OUT / 'constrained_paired.csv', index=False)
    pd.DataFrame(levels_out).to_csv(OUT / 'constrained_group_rates.csv', index=False)
    pd.DataFrame(mixes).to_csv(OUT / 'constrained_mixtures.csv', index=False)
    json.dump(dict(seed=SEED, bootstrap=B, iterations=16, bound=3.0, eta=3.0, eps_train=0.02, tolerances=[0.02, 0.05]), open(OUT / 'settings.json', 'w'), indent=1)
    print('done', f'{time.time() - t_start:.0f}s')
if __name__ == '__main__':
    main()
