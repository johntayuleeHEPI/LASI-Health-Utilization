import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

def partitions(group, seed):
    ix = np.arange(len(group))
    dev, test = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(ix, groups=group))
    train, valid = next(GroupShuffleSplit(test_size=0.25, random_state=seed + 1).split(dev, groups=group[dev]))
    output = (dev[train], dev[valid], test)
    sets = [set(group[i]) for i in output]
    if len(np.concatenate(output)) != len(group) or any((sets[i] & sets[j] for i in range(3) for j in range(i))):
        raise ValueError('Partition leakage')
    return output

def calibrate(score, y, w):
    fit = LogisticRegression(C=1000000.0).fit(logit(np.clip(score, 1e-06, 1 - 1e-06)).reshape(-1, 1), y, sample_weight=w / w.mean())
    return lambda s: fit.predict_proba(logit(np.clip(s, 1e-06, 1 - 1e-06)).reshape(-1, 1))[:, 1]

def kish(w):
    return float(w.sum() ** 2 / (w @ w)) if len(w) and w @ w else 0.0

def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=np.asarray(b) > 0)

def decision(tp, fp, pos, neg):
    tpr, fpr = (ratio(tp, pos), ratio(fp, neg))
    return dict(tpr=tpr, fpr=fpr, specificity=1 - fpr, ppv=ratio(tp, tp + fp), selection=ratio(tp + fp, pos + neg), balanced_accuracy=(tpr + 1 - fpr) / 2, fp_per_1000=1000 * ratio(fp, pos + neg), fn_per_1000=1000 * ratio(pos - tp, pos + neg))

def rates(y, p, w):
    pos, neg = (w * y, w * (1 - y))
    return decision(pos @ p, neg @ p, pos.sum(), neg.sum())

def score_metrics(y, p, w, calibration=False):
    result = dict(auroc=roc_auc_score(y, p, sample_weight=w), average_precision=average_precision_score(y, p, sample_weight=w), brier=np.average((y - p) ** 2, weights=w))
    if calibration:
        x = logit(np.clip(p, 1e-06, 1 - 1e-06)).reshape(-1, 1)
        fit = LogisticRegression(C=1000000.0).fit(x, y, sample_weight=w / w.mean())
        result.update(calibration_intercept=fit.intercept_[0], calibration_slope=fit.coef_[0, 0])
    return result

def threshold(y, p, w, objective='youden', target=None):
    values, first = np.unique(p, return_inverse=True)
    pos = np.r_[np.bincount(first, weights=w * y)[::-1].cumsum()[::-1], 0.0]
    neg = np.r_[np.bincount(first, weights=w * (1 - y))[::-1].cumsum()[::-1], 0.0]
    values = np.r_[values, np.nextafter(values[-1], np.inf)]
    r = decision(pos, neg, pos[0], neg[0])
    if objective == 'youden':
        quality = r['tpr'] - r['fpr']
    elif objective == 'f2':
        quality = ratio(5 * pos, 4 * pos[0] + pos + neg)
    elif objective == 'eo':
        quality = -((r['tpr'] - target['tpr']) ** 2 + (r['fpr'] - target['fpr']) ** 2)
    else:
        metric = {'dp': 'selection', 'tpr': 'tpr', 'workload': 'selection'}[objective]
        quality = -np.abs(r[metric] - target[metric])
    return float(values[len(quality) - 1 - np.nanargmax(quality[::-1])])

def randomized_eo(y, p, w, g, levels):
    blocks = []
    for level in levels:
        m = g == level
        fpr, tpr, cut = roc_curve(y[m], p[m], sample_weight=w[m])
        blocks.append((level, fpr, tpr, cut))
    if len(blocks) < 2:
        return {}
    total = sum((len(b[1]) for b in blocks))
    a = np.zeros((3 * len(blocks), total + 2))
    objective = np.zeros(total + 2)
    objective[-2:] = [1, -1]
    start = 0
    for k, (_, fpr, tpr, _) in enumerate(blocks):
        end = start + len(fpr)
        a[3 * k, start:end] = 1
        a[3 * k + 1, start:end], a[3 * k + 1, -2] = (fpr, -1)
        a[3 * k + 2, start:end], a[3 * k + 2, -1] = (tpr, -1)
        start = end
    fit = linprog(objective, A_eq=a, b_eq=np.tile([1, 0, 0], len(blocks)), bounds=(0, 1), method='highs')
    if not fit.success:
        raise RuntimeError(fit.message)
    policy = {}
    start = 0
    for level, _, _, cut in blocks:
        prob = fit.x[start:start + len(cut)]
        keep = prob > 1e-09
        policy[level] = (cut[keep], prob[keep] / prob[keep].sum())
        start += len(cut)
    return policy

def support(y, w, g, cluster, design=False):
    rows = []
    for level in sorted(set(g)):
        pos, neg = ((g == level) & (y == 1), (g == level) & (y == 0))
        ep, en = (kish(w[pos]), kish(w[neg]))
        cp, cn = (len(set(cluster[pos])), len(set(cluster[neg])))
        stable = 'Unknown or missing' not in level.split(' | ') and pos.sum() >= 30 and (neg.sum() >= 30) and (ep >= 20) and (en >= 20) and (not design or min(cp, cn) >= 5)
        rows.append(dict(level=level, events=int(pos.sum()), non_events=int(neg.sum()), weighted_prevalence=ratio(w[pos].sum(), w[pos | neg].sum()), effective_events=ep, effective_non_events=en, event_clusters=cp, non_event_clusters=cn, stable=stable))
    return rows

def cluster_batches(cluster, draws, seed, strata=None):
    _, ids = np.unique(cluster, return_inverse=True)
    n = ids.max() + 1
    rng = np.random.default_rng(seed)
    if strata is None:
        blocks = [np.arange(n)]
    else:
        cross = pd.DataFrame({'id': ids, 'stratum': strata}).drop_duplicates()
        if len(cross) != n or cross.stratum.isna().any():
            raise ValueError('Each cluster must map to one documented stratum')
        blocks = [z.id.to_numpy() for _, z in cross.groupby('stratum')]
        if min(map(len, blocks)) < 2:
            raise ValueError('Singleton evaluation stratum needs a prespecified design rule')
    yield (ids, np.ones((1, n)))
    for offset in range(0, draws, 32):
        batch = min(32, draws - offset)
        b = np.zeros((batch, n))
        for idx in blocks:
            size = len(idx) if strata is None else len(idx) - 1
            b[:, idx] = rng.multinomial(size, np.full(len(idx), 1 / len(idx)), size=batch) * len(idx) / size
        yield (ids, b)

def paired_decisions(y, w, g, cluster, policies, levels, draws, seed, strata=None):
    batches = cluster_batches(cluster, draws, seed, strata)
    ids, point = next(batches)
    groups = np.column_stack([np.ones(len(y), dtype=bool)] + [g == x for x in levels])
    p = np.column_stack(policies)
    x = []
    for m in groups.T:
        pos, neg = (w * m * y, w * m * (1 - y))
        x.append(np.column_stack([np.bincount(ids, weights=v) for v in [pos, neg] + [a * t for t in p.T for a in (pos, neg)]]))
    mat = np.concatenate(x, axis=1)
    a = np.vstack([point @ mat] + [b @ mat for _, b in batches]).reshape(draws + 1, len(groups.T), -1)
    res = decision(a[:, :, 2::2], a[:, :, 3::2], a[:, :, :1], a[:, :, 1:2])
    if len(levels) >= 2:
        for metric in ('tpr', 'fpr', 'selection', 'ppv'):
            res[f'{metric}_gap'] = np.ptp(res[metric][:, 1:, :], axis=1)
        res['eo_gap'] = np.maximum(res['tpr_gap'], res['fpr_gap'])
    return res

def score_draws(y, w, p, cluster, draws, seed, strata=None):
    order = np.argsort(-p, kind='stable')
    yy, ww, pp = (y[order], w[order], p[order])
    end = np.r_[np.flatnonzero(pp[:-1] != pp[1:]), len(p) - 1]
    result = []
    for ids, batch in cluster_batches(cluster, draws, seed, strata):
        weights = batch[:, ids[order]] * ww
        tp = np.cumsum(weights * yy, axis=1)[:, end]
        fp = np.cumsum(weights * (1 - yy), axis=1)[:, end]
        dtp = np.diff(tp, axis=1, prepend=0.0)
        dtn = np.diff(fp, axis=1, prepend=0.0)
        auc = ratio(np.sum(dtp * (fp[:, -1, None] - fp + dtn / 2), axis=1), tp[:, -1] * fp[:, -1])
        ap = ratio(np.sum(dtp * np.nan_to_num(ratio(tp, tp + fp)), axis=1), tp[:, -1])
        brier = ratio(weights @ (yy - pp) ** 2, weights.sum(axis=1))
        result.append(np.column_stack([auc, ap, brier]))
    out = np.concatenate(result)
    return dict(zip(('auroc', 'average_precision', 'brier'), out.T))

def interval(values):
    good = values[1:][np.isfinite(values[1:])]
    lo, hi = np.quantile(good, [0.025, 0.975]) if len(good) else (np.nan, np.nan)
    return dict(estimate=values[0], ci_low=lo, ci_high=hi, valid_replicates=len(good))

def constrained_policies(x, y, w, train, valid, test, gv, levels, fit_cost, iterations=16):
    y_train, w_train, g = (y[train], w[train], gv[0])
    from itertools import combinations
    moments = []
    for cls in (0, 1):
        for a, b in combinations(levels, 2):
            ma, mb = ((g == a) & (y_train == cls), (g == b) & (y_train == cls))
            if ma.any() and mb.any():
                row = w_train * ma / w_train[ma].sum() - w_train * mb / w_train[mb].sum()
                moments.extend((row, -row))
    if not moments:
        return ({}, [])
    a = np.vstack(moments)
    cost = w_train * (1 - 2 * y_train) / w_train.sum()
    dual = np.zeros(len(a))
    candidates = [None, None]
    for _ in range(iterations):
        c = cost + 3 * (np.exp(dual - np.max(dual)) / (np.exp(-np.max(dual)) + np.exp(dual - np.max(dual)).sum())) @ a
        est = fit_cost((c < 0).astype(int), np.maximum(abs(c), 1e-12))
        dual = np.clip(dual + 3 * (a @ est.predict(x[train]) - 0.02), -40, 40)
        candidates.append(est)

    def decisions(ix):
        return np.column_stack([np.zeros(len(ix)), np.ones(len(ix))] + [m.predict(x[ix]) for m in candidates[2:]])
    val = decisions(valid)
    yv, wv = (y[valid], w[valid])
    cost_v = wv * (1 - 2 * yv) @ val / wv.sum()
    av = []
    for cls in (0, 1):
        for l, r in combinations(levels, 2):
            ml, mr = ((gv[1] == l) & (yv == cls), (gv[1] == r) & (yv == cls))
            if ml.any() and mr.any():
                row = (wv * ml / wv[ml].sum() - wv * mr / wv[mr].sum()) @ val
                av.extend((row, -row))
    if not av:
        return ({}, [])
    av = np.vstack(av)
    policies, rows = ({}, [])
    for tolerance in (0.02, 0.05):
        result = linprog(cost_v, A_ub=av, b_ub=np.full(len(av), tolerance), A_eq=np.ones((1, len(cost_v))), b_eq=[1], bounds=(0, 1), method='highs')
        if not result.success:
            raise RuntimeError(result.message)
        name = f'weighted_eo_reduction_{tolerance:.2f}'
        policies[name] = decisions(test) @ result.x
        rows.extend((dict(method=name, component=i, probability=p, validation_max_moment=float((av @ result.x).max())) for i, p in enumerate(result.x) if p > 1e-09))
    return (policies, rows)
