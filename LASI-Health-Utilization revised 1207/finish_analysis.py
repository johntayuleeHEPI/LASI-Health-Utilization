import argparse
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from run_revision import AXES, DEMO, HEALTH, OUTCOMES, SOCIAL, WEIGHT, fitted_matrix, model_matrix, prepare, scores, weight_factor
from core import interval, paired_decisions, partitions, randomized_eo, rates, score_draws, score_metrics, support, threshold

def matching(pv, pt, w, workload):
    actual = np.average(pv, weights=w)
    if actual >= workload:
        return pt * (workload / actual if actual > 0 else 1.0)
    return pt + (1 - pt) * (workload - actual) / (1 - actual)

def thresholds(y, v, w, gv, t, gt, levels, cut, label):
    target = rates(y, v >= cut, w)
    lookup = randomized_eo(y, v, w, gv, levels) if label == 'randomized_eo' else {}
    pv, pt = ((v >= cut).astype(float), (t >= cut).astype(float))
    for level in levels:
        a, b = (gv == level, gt == level)
        if label == 'randomized_eo':
            cuts, probs = lookup.get(level, ([cut], [1.0]))
        else:
            cuts, probs = ([threshold(y[a], v[a], w[a], label, target)], [1.0])
        pv[a] = (v[a, None] >= np.asarray(cuts)) @ probs
        pt[b] = (t[b, None] >= np.asarray(cuts)) @ probs
    return (pv, pt)

def run(args):
    args.out.mkdir(exist_ok=False)
    meta = json.loads((args.primary / 'manifest.json').read_text())
    seed = meta['seed']
    hpo = pd.read_csv(args.primary / 'cv_search.csv')
    data = prepare(args)
    X = DEMO + SOCIAL + HEALTH
    h, w = (data.hhid.to_numpy(), data[WEIGHT].to_numpy())
    train, val, test = partitions(h, seed)
    ia, ib = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3).split(val, groups=h[val]))
    fold = (val[ia], val[ib], test)
    val = np.r_[fold[0], fold[1]]
    E = model_matrix(data[X], train)
    outputs = {k: [] for k in ('calibration', 'reliability', 'matched_postprocessing', 'paired_ablation', 'score_randomization', 'score_reference_methods', 'cohort_checks', 'subgroup_fit_weights', 'raw_count_sensitivity')}
    raw = pd.read_csv(args.source, usecols=['prim_key', 'hc003', 'hc202', 'hc302'], dtype={'prim_key': str, 'hc003': 'string'}, low_memory=False)
    raw = data[['prim_key']].merge(raw, on='prim_key', how='left', validate='one_to_one')
    for outcome, (column, _, _) in OUTCOMES.items():
        y = data[column].gt(0).astype(int).to_numpy()
        yt, yv, wt, wv = (y[test], y[val], w[test], w[val])
        outputs['cohort_checks'].append(dict(outcome=outcome, n=len(y), events=y.sum(), prevalence=np.average(y, weights=w)))
        cv = hpo[hpo.outcome == outcome]
        selected = cv[cv.selected_family].family.iloc[0]
        for family in dict.fromkeys([selected, 'logistic']):
            print(f'Checks: {outcome} / {family}', flush=True)
            params = ast.literal_eval(cv[cv.family == family].sort_values('mean_cv_auroc', ascending=False, kind='stable').params.iloc[0])

            def refit(e=E, ti=train, f=fold, ww=None):
                return scores(fitted_matrix(e, y, w[ti] if ww is None else ww, ti, family, params, seed), e, y, w, f)
            v, t = refit()
            th = threshold(yv, v, wv)
            base = (t >= th).astype(float)
            vb = (v >= th).astype(float)
            workload = np.average(vb, weights=wv)
            identity = dict(outcome=outcome, family=family)
            counts = raw['hc302' if outcome == 'outpatient' else 'hc202']
            reliable = counts.notna()
            if outcome == 'outpatient':
                reliable |= raw.hc003.str.strip().str.match('^9(?:\\.0+)?(?:\\s|$)', na=False)
            mask = reliable.to_numpy()[test]
            outputs['raw_count_sensitivity'].append(dict(**identity, n=mask.sum(), events=yt[mask].sum(), weighted_prevalence=np.average(yt[mask], weights=wt[mask]), **score_metrics(yt[mask], t[mask], wt[mask])))
            if family == selected:
                for axis in ('overall',) + AXES:
                    g = np.repeat('All', len(test)) if axis == 'overall' else data[axis].to_numpy()[test]
                    for s in support(yt, wt, g, h[test]):
                        l = s['level']
                        if not s['stable']:
                            continue
                        m = g == l
                        outputs['calibration'].append(dict(**identity, axis=axis, **s, **score_metrics(yt[m], t[m], wt[m], calibration=True)))
                        ix = np.minimum((t[m] * 10).astype(int), 9)
                        for b in sorted(set(ix)):
                            q = np.flatnonzero(m)[ix == b]
                            outputs['reliability'].append(dict(**identity, axis=axis, level=l, bin=b, n=len(q), w=wt[q].sum(), predicted=np.average(t[q], weights=wt[q]), observed=np.average(yt[q], weights=wt[q])))
            for axis in AXES:
                g = data[axis].to_numpy()
                vl = [z['level'] for z in support(yv, wv, g[val], h[val]) if z['stable']]
                tl = [z['level'] for z in support(yt, wt, g[test], h[test]) if z['stable']]
                ps = {'baseline': base}
                vm = {'baseline': workload}
                for label in ('dp', 'tpr', 'eo', 'randomized_eo', 'f2', 'youden'):
                    pv, pt = thresholds(yv, v, wv, g[val], t, g[test], vl, th, label)
                    ps[label] = matching(pv, pt, wv, workload)
                    vm[label] = float(np.average(pv, weights=wv))
                z = paired_decisions(yt, wt, g[test], h[test], list(ps.values()), tl, args.bootstrap, seed)
                for j, label in enumerate(ps):
                    for k, a in z.items():
                        p = a[:, j] if a.ndim == 2 else a[:, 0, j]
                        p0 = a[:, 0] if a.ndim == 2 else a[:, 0, 0]
                        outputs['matched_postprocessing'].append(dict(**identity, axis=axis, method=label, metric=k, validation_workload_target=workload, validation_workload_unadjusted=vm[label], **interval(p), **{f'change_{key}': value for key, value in interval(p - p0).items()}))
                if family != selected:
                    continue
                for l in sorted(set(g[train])):
                    m = g[train] == l
                    for mode in ('group', 'cell', 'rw'):
                        factors = weight_factor(y[train], g[train], w[train], mode)
                        for cls in (0, 1):
                            q = m & (y[train] == cls)
                            if q.any():
                                outputs['subgroup_fit_weights'].append(dict(**identity, axis=axis, method=mode, level=l, y=cls, multiplier=factors[q][0]))
            if family != selected:
                continue
            nreps = 9
            for phase in (0, 0.1, 0.25, 0.5, 0.75, 1):
                rec = []
                for j in range(1 if phase in (0, 1) else nreps):
                    rng = np.random.default_rng(seed + j)
                    nv = rng.permutation(v)
                    nt = rng.permutation(t)
                    vv, tt = ((1 - phase) * v + phase * nv, (1 - phase) * t + phase * nt)
                    cut = threshold(yv, vv, wv, 'workload', {'selection': workload})
                    au = score_metrics(yt, tt, wt)['auroc']
                    for axis in AXES:
                        gt = data[axis].to_numpy()[test]
                        levels = [z['level'] for z in support(yt, wt, gt, h[test]) if z['stable']]
                        rr = paired_decisions(yt, wt, gt, h[test], [(tt >= cut).astype(float)], levels, 0, seed)
                        if 'eo_gap' in rr:
                            rec.append(dict(**identity, axis=axis, dose=phase, permutation=j, auroc=au, eo_gap=rr['eo_gap'][0, 0]))
                outputs['score_randomization'].extend(rec)
            for axis in AXES:
                gt = data[axis].to_numpy()[test]
                levels = [z['level'] for z in support(yt, wt, gt, h[test]) if z['stable']]
                db = pd.read_csv(args.primary / 'fairness.csv')
                sb = pd.read_csv(args.primary / 'score_metrics.csv')
                mask = (db.outcome == outcome) & (db.family == family) & (db.axis == axis) & (db.policy == 'matched_workload') & (db.metric == 'eo_gap')
                d = db.loc[mask, ['method', 'estimate']]
                s = sb[(sb.outcome == outcome) & (sb.family == family) & (sb.axis == axis)][['method', 'auroc']]
                s = pd.concat([s, pd.DataFrame([dict(method='baseline', auroc=score_metrics(yt, t, wt)['auroc'])])])
                outputs['score_reference_methods'].extend(d.merge(s, on='method').rename(columns={'estimate': 'eo_gap'}).assign(**identity, axis=axis).to_dict('records'))
            for cohort in ('complete', 'measured_bp'):
                bp = data[['systol', 'diastol']].notna().all(axis=1).to_numpy()
                if cohort == 'complete':
                    ti, f = (train, fold)
                    specs = {'full': X, 'D': DEMO, 'D+S': DEMO + SOCIAL, 'timing_reduced': [c for c in DEMO + SOCIAL if c not in {'working_status', 'MPCE_quintile_label'}]}
                else:
                    ti, f = (train[bp[train]], tuple((ix[bp[ix]] for ix in fold)))
                    specs = {'diagnosis': X, 'measured_bp': [c for c in X if c != 'hypertension_self']}
                ev = f[2]
                va = np.r_[f[0], f[1]]
                predictions = {}
                decisions = {}
                for label, features in specs.items():
                    vv, tt = refit(model_matrix(data[features], ti), ti, f)
                    predictions[label] = tt
                    decisions[label] = (tt >= threshold(y[va], vv, w[va])).astype(float)
                base_label = next(iter(specs))
                for label, tt in predictions.items():
                    draw = score_draws(y[ev], w[ev], tt, h[ev], args.bootstrap, seed)
                    if label == base_label:
                        base_draw = draw
                    for metric, a in draw.items():
                        outputs['paired_ablation'].append(dict(**identity, axis='overall', cohort=cohort, n=len(ev), method=label, reference=base_label, metric=metric, **interval(a), **{f'change_{k}': b for k, b in interval(a - base_draw[metric]).items()}))
                for axis in AXES:
                    gg = data[axis].to_numpy()[ev]
                    levels = [z['level'] for z in support(y[ev], w[ev], gg, h[ev]) if z['stable']]
                    stat = paired_decisions(y[ev], w[ev], gg, h[ev], list(decisions.values()), levels, args.bootstrap, seed)
                    for metric in ('eo_gap', 'tpr_gap', 'fpr_gap', 'selection_gap'):
                        if metric not in stat:
                            continue
                        for j, label in enumerate(decisions):
                            a = stat[metric][:, j]
                            outputs['paired_ablation'].append(dict(**identity, axis=axis, cohort=cohort, n=len(ev), method=label, reference=base_label, metric=metric, **interval(a), **{f'change_{k}': b for k, b in interval(a - stat[metric][:, 0]).items()}))
    for name, records in outputs.items():
        pd.DataFrame(records).to_csv(args.out / f'{name}.csv', index=False)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('processed', 'source', 'primary', 'out'):
        p.add_argument(f'--{k}', required=True, type=Path)
    p.add_argument('--bootstrap', default=2000, type=int)
    p.set_defaults(design=None)
    run(p.parse_args())
