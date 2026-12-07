import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from audit_sources import OUTCOMES, WEIGHT, caste_categories, read
from core import calibrate, constrained_policies, interval, paired_decisions, partitions, randomized_eo, rates, score_draws, score_metrics, support, threshold
AXES = ('caste', 'MPCE_quintile_label', 'region', 'residence')
DEMO = ['age', 'gender', 'migration', 'state', 'region', 'residence', 'religion', 'martial_status', 'caste']
SOCIAL = ['education', 'working_status', 'occupation', 'salary_per_mon', 'pension_amount', 'retired', 'pension', 'hh_head_sex', 'water', 'w_time', 'water_time', 'home_ownership', 'public_HI', 'private_HI', 'decision_role', 'grandchildren', 'provide_FS', 'receive_FS', 'family_unable', 'organization_member', 'discrimination', 'benefit', 'living_alone', 'MPCE_quintile_label', 'hhsize']
HEALTH = ['hypertension_self', 'diabetes', 'cancer', 'chr_lung', 'chr_heart', 'stroke', 'bone_joint', 'psychiatric', 'hi_chole', 'chr_renal', 'incontinence', 'kidney', 'BPH', 'angina pectoris', 'pain', 'systol', 'diastol', 'pulse_rate', 'cesd1', 'cesd2', 'cesd3', 'cesd4', 'cesd6', 'cesd7', 'cesd8', 'cesd5', 'cesd9', 'cesd10', 'selfrated', 'vision_self', 'grip', 'aids', 'adl', 'iadl', 'denture', 'smoking', 'smokeless', 'alcohol', 'pa_day1', 'pa_minute1', 'pa_day2', 'pa_minute2', 'pa_vigorous', 'pa_moderate', 'activity1', 'activity2', 'food_avail', 'life_satisfaction', 'bmi', 'waist_circumference', 'sleep', 'cog_score']
CAT = set(['MPCE_quintile_label', 'activity1', 'alcohol', 'benefit', 'caste', 'education', 'gender', 'hh_head_sex', 'martial_status', 'migration', 'occupation', 'region', 'religion', 'residence', 'state', 'water', 'working_status'])
DROPPED_DUPLICATES = ['MPCE', 'hh1cperc', 'log_hh1cperc', 'hh_head_female', 'bmi_category', 'hypertension', 'ht_clinical', 'depression']
DROPPED_CARE_LINKED = ['influenza', 'pneumococcal', 'hepa_B', 'typhoid', 'dT', 'mlaria', 'dengue', 'chickungunya', 'tuberculosis', 'UTI']
PROXIES = {'caste': ['religion', 'region', 'state'], 'region': ['state'], 'residence': ['water', 'state'], 'MPCE_quintile_label': ['home_ownership', 'water', 'pension', 'living_alone', 'hhsize']}
SPACE = {'logistic': {'C': [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}, 'lightgbm': {'n_estimators': [150, 250, 400], 'num_leaves': [7, 15, 31], 'min_child_samples': [30, 70, 120], 'learning_rate': [0.025, 0.05], 'reg_lambda': [1.0, 5.0, 12.0]}}
STANDARD_SPACE = SPACE | {'random_forest': {'n_estimators': [200, 400], 'max_features': ['sqrt', 0.25, 0.5], 'min_samples_leaf': [10, 25, 50], 'max_depth': [8, 16, None]}, 'gradient_boosting': {'n_estimators': [100, 200, 350], 'learning_rate': [0.025, 0.05, 0.1], 'max_depth': [2, 3, 4], 'min_samples_leaf': [20, 45, 90]}, 'adaboost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.025, 0.1, 0.3, 0.5]}, 'xgboost': {'n_estimators': [150, 250, 400], 'learning_rate': [0.025, 0.05, 0.1], 'max_depth': [2, 3, 5], 'min_child_weight': [5, 15, 30], 'reg_lambda': [1.0, 5.0, 12.0]}}

def prepare(args):
    d = read(args.processed).merge(read(args.source, ['prim_key', 'dm005', 'dm003', 'dm012', 'dm013']), on='prim_key', how='left', validate='one_to_one')
    d['age'] = pd.to_numeric(d.dm005, errors='coerce')
    d['gender'] = d.dm003
    d['caste'] = caste_categories(d.dm012, d.dm013)
    d = d.loc[d.age.ge(45) & d.hhid.notna() & d[WEIGHT].gt(0) & np.isfinite(d[WEIGHT]) & d.outpatient_care_num.notna() & d.inpatient_care_num.notna()].copy()
    if args.design:
        d = d.merge(read(args.design, ['prim_key', 'psu', 'stratum']), on='prim_key', how='left', validate='one_to_one')
        if d[['psu', 'stratum']].isna().any().any() or d.groupby('hhid').psu.nunique().max() != 1:
            raise ValueError('Design file must link every participant and nest households in PSUs')
    for c in CAT:
        d[c] = d[c].astype('string').fillna('Unknown or missing').astype(str)
    d['age_band'] = pd.cut(d.age, [45, 60, 75, np.inf], right=False, labels=['45-59', '60-74', '75+']).astype(str)
    return d.reset_index(drop=True)

def model_matrix(x, train):
    cat = [c for c in x if c in CAT]
    num = [c for c in x if c not in CAT]
    prep = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat)], sparse_threshold=1.0)
    return prep.fit(x.iloc[train]).transform(x).astype(np.float32)

def model(family, params, seed):
    if family == 'logistic':
        return LogisticRegression(**params, solver='liblinear', max_iter=500, random_state=seed)
    if family == 'lightgbm':
        return LGBMClassifier(**params, random_state=seed, n_jobs=4, verbosity=-1)
    if family == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(**params, random_state=seed, n_jobs=4, tree_method='hist')
    if family == 'random_forest':
        return RandomForestClassifier(**params, random_state=seed, n_jobs=4)
    cls = {'gradient_boosting': GradientBoostingClassifier, 'adaboost': AdaBoostClassifier}[family]
    return cls(**params, random_state=seed)

def fitted_matrix(x, y, w, ix, family, params, seed):
    m = model(family, params, seed)
    m.fit(x[ix], y[ix], sample_weight=w / w.mean())
    return m

def tune(x, y, w, group, train, seed, n_iter, training_weights, search_space):
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y[train], group[train]))
    matrices = [(model_matrix(x, train[i]), train[i], train[j]) for i, j in folds]
    records, best = ([], {})
    for name, space in search_space.items():
        for params in ParameterSampler(space, n_iter=n_iter, random_state=seed):
            scores = []
            for enc, i, j in matrices:
                if set(group[i]) & set(group[j]):
                    raise ValueError('CV leakage')
                est = fitted_matrix(enc, y, w[i] if training_weights else np.ones(len(i)), i, name, params, seed)
                scores.append(roc_auc_score(y[j], est.predict_proba(enc[j])[:, 1], sample_weight=w[j]))
            row = dict(family=name, params=params, mean_cv_auroc=float(np.mean(scores)), fold_auroc=scores)
            records.append(row)
            if name not in best or row['mean_cv_auroc'] > best[name]['mean_cv_auroc']:
                best[name] = row
    return (min(best, key=lambda k: (-best[k]['mean_cv_auroc'], k)), best, records)

def scores(est, enc, y, w, folds):
    a, b, test = folds
    raw_a, raw_b, raw_test = (est.predict_proba(enc[ix])[:, 1] for ix in folds)
    cal_a = calibrate(raw_a, y[a], w[a])
    cal_b = calibrate(raw_b, y[b], w[b])
    valid = np.r_[cal_b(raw_a), cal_a(raw_b)]
    full_cal = calibrate(np.r_[raw_a, raw_b], y[np.r_[a, b]], w[np.r_[a, b]])
    return (valid, full_cal(raw_test))

def weight_factor(y, g, w, mode):
    factors = np.ones(len(y))
    for level in sorted(set(g)):
        m = g == level
        pg = w[m].sum() / w.sum()
        if mode == 'group':
            factors[m] = 1 / pg
        else:
            for cls in (0, 1):
                c = m & (y == cls)
                pgc = w[c].sum() / w.sum()
                if pgc:
                    factors[c] = (pg * w[y == cls].sum() / w.sum() if mode == 'rw' else 1) / pgc
    return factors

def run(args):
    d = prepare(args)
    dgroup = d['psu' if args.design else 'hhid'].to_numpy()
    w = d[WEIGHT].to_numpy()
    search_space = STANDARD_SPACE if args.standard_benchmark else SPACE
    seed = args.seed
    train, val, test = partitions(dgroup, seed)
    from sklearn.model_selection import GroupShuffleSplit
    ia, ib = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3).split(val, groups=dgroup[val]))
    val = np.r_[val[ia], val[ib]]
    folds = (val[:len(ia)], val[len(ia):], test)
    assert not set(dgroup[folds[0]]) & set(dgroup[folds[1]])
    args.out.mkdir(parents=True, exist_ok=False)
    strata = d.stratum.to_numpy()[test] if args.design else None
    split_rows, score_rows, gap_rows, rate_rows, point_rows, cv_rows = ([], [], [], [], [], [])
    support_rows, cutoff_rows, reference_rows, loss_rows, utility_rows = ([], [], [], [], [])
    mixture_rows, ablation_rows, descriptive_rows, intersection_rates, spillover_rows, sweep_rows = ([], [], [], [], [], [])
    benchmark, degradation, gap_drivers = ([], [], [])
    features = DEMO + SOCIAL + HEALTH
    enc = model_matrix(d[features], train)
    for outcome, (col, _, _) in OUTCOMES.items():
        y = d[col].gt(0).astype(int).to_numpy()
        yt, wt = (y[test], w[test])
        yv, wv = (y[val], w[val])
        for axis in ('gender', 'age_band', 'education', *AXES, 'caste+region'):
            v = d[axis.split('+')].astype(str).agg(' | '.join, axis=1).to_numpy()
            for level in sorted(set(v)):
                m = v == level
                descriptive_rows.append(dict(outcome=outcome, axis=axis, level=level, n=int(m.sum()), events=int(y[m].sum()), weight_share=w[m].sum() / w.sum(), weighted_prevalence=np.average(y[m], weights=w[m])))
        training_w = w[train] if not args.unweighted_training else np.ones(len(train))
        for name, i in zip(('train', 'validation', 'evaluation', 'validation_a', 'validation_b'), (train, val, test, *folds[:2])):
            split_rows.append(dict(outcome=outcome, partition=name, n=len(i), households=d.hhid.iloc[i].nunique(), split_clusters=len(set(dgroup[i])), events=int(y[i].sum()), non_events=int(len(i) - y[i].sum())))
        selected, best, cv = tune(d[features], y, w, dgroup, train, seed, args.n_iter, not args.unweighted_training, search_space)
        cv_rows.extend((dict(outcome=outcome, **z, selected_family=z['family'] == selected) for z in cv))
        for family, info in best.items():
            est = fitted_matrix(enc, y, training_w, train, family, info['params'], seed)
            _, scores_test = scores(est, enc, y, w, folds)
            draw = score_draws(yt, wt, scores_test, dgroup[test], args.bootstrap, seed, strata)
            cal = score_metrics(yt, scores_test, wt, calibration=True)
            benchmark.extend((dict(outcome=outcome, family=family, selected=family == selected, metric=m, **interval(z)) for m, z in draw.items()))
            benchmark.extend((dict(outcome=outcome, family=family, selected=family == selected, metric=m, estimate=cal[m]) for m in ('calibration_intercept', 'calibration_slope')))
        for name in ('gender', 'age_band', 'education', *AXES, 'caste+gender', 'caste+MPCE_quintile_label', 'caste+MPCE_quintile_label+gender+region'):
            g = d.iloc[test][name.split('+')].astype(str).agg(' | '.join, axis=1).to_numpy()
            support_rows.extend((dict(outcome=outcome, axis=name, **z) for z in support(yt, wt, g, dgroup[test], bool(args.design))))
        for family in dict.fromkeys([selected, 'logistic']):
            print(f'{outcome} | {family} | selected={selected}', flush=True)
            params = best[family]['params']

            def refit(matrix, weights):
                return scores(fitted_matrix(matrix, y, weights, train, family, params, seed), matrix, y, w, folds)
            v0, t0 = refit(enc, training_w)
            cut0 = threshold(yv, v0, wv)
            zv0, zt0 = ((v0 >= cut0).astype(float), (t0 >= cut0).astype(float))
            workload = rates(yv, zv0, wv)['selection']
            score_rows.append(dict(outcome=outcome, family=family, axis='overall', method='baseline', **score_metrics(yt, t0, wt, calibration=True)))
            for axis in ('gender', 'age_band', 'education', 'caste+gender', 'caste+MPCE_quintile_label', 'caste+MPCE_quintile_label+gender+region', 'caste+region'):
                g = d.iloc[test][axis.split('+')].astype(str).agg(' | '.join, axis=1).to_numpy()
                for z in support(yt, wt, g, dgroup[test], bool(args.design)):
                    m = g == z['level']
                    if z['stable']:
                        intersection_rates.append(dict(outcome=outcome, family=family, axis=axis, **z, **rates(yt[m], zt0[m], wt[m]), **score_metrics(yt[m], t0[m], wt[m])))
            if args.extended:
                measured = d[['systol', 'diastol']].notna().all(axis=1).to_numpy()
                for name, columns, restrict in [('D', DEMO, None), ('DS', DEMO + SOCIAL, None), ('timing_reduced', [c for c in DEMO + SOCIAL if c not in {'working_status', 'MPCE_quintile_label'}], None), ('diagnosis_measured_subset', features, measured), ('bp_measured_subset', [c for c in features if c != 'hypertension_self'], measured)]:
                    ti = train if restrict is None else train[restrict[train]]
                    fv = folds if restrict is None else tuple((i[restrict[i]] for i in folds))
                    ww = w[ti] if not args.unweighted_training else np.ones(len(ti))
                    matrix = model_matrix(d[columns], ti)
                    v, t = scores(fitted_matrix(matrix, y, ww, ti, family, params, seed), matrix, y, w, fv)
                    vv = np.r_[fv[0], fv[1]]
                    zz = (t >= threshold(y[vv], v, w[vv])).astype(float)
                    for axis in AXES:
                        gg = d[axis].to_numpy()[fv[2]]
                        ytt, wtt = (y[fv[2]], w[fv[2]])
                        levels = [q['level'] for q in support(ytt, wtt, gg, dgroup[fv[2]], bool(args.design)) if q['stable']]
                        r = [rates(ytt[gg == l], zz[gg == l], wtt[gg == l]) for l in levels]
                        gaps = {m + '_gap': np.ptp([z[m] for z in r]) if len(r) > 1 else np.nan for m in ('tpr', 'fpr', 'selection')}
                        ablation_rows.append(dict(outcome=outcome, family=family, axis=axis, method=name, n=len(zz), **score_metrics(ytt, t, wtt, calibration=True), **gaps, eo_gap=max(gaps['tpr_gap'], gaps['fpr_gap'])))
            for axis in AXES:
                g = d[axis].to_numpy()
                gv, gt = (g[val], g[test])
                eligible_v = [z['level'] for z in support(yv, wv, gv, dgroup[val], bool(args.design)) if z['stable']]
                levels = [z['level'] for z in support(yt, wt, gt, dgroup[test], bool(args.design)) if z['stable']]
                for c in np.unique(np.r_[cut0, np.linspace(0.01, 0.99, 33)]):
                    zz = (t0 >= c).astype(float)
                    r = [rates(yt[gt == l], zz[gt == l], wt[gt == l]) for l in levels]
                    gaps = {m + '_gap': np.ptp([z[m] for z in r]) if len(r) > 1 else np.nan for m in ('tpr', 'fpr', 'selection')}
                    sweep_rows.append(dict(outcome=outcome, family=family, axis=axis, cutoff=c, **rates(yt, zz, wt), **gaps, eo_gap=max(gaps['tpr_gap'], gaps['fpr_gap'])))
                policies = {'baseline': zt0}
                matched = {'baseline': zt0}
                models = {}
                for mode in ('group', 'cell', 'rw'):
                    f = weight_factor(y[train], g[train], training_w, mode)
                    models[mode] = refit(enc, training_w * f)
                err = -(yv * np.log(np.clip(v0, 1e-06, 1)) + (1 - yv) * np.log(np.clip(1 - v0, 1e-06, 1)))
                group_loss = {l: np.average(err[gv == l], weights=wv[gv == l]) for l in eligible_v}
                factors = {l: float(np.clip(k / np.mean(list(group_loss.values())), 0.7, 2.5)) for l, k in group_loss.items()}
                for level, loss in group_loss.items():
                    m = gv == level
                    prevalence = np.average(yv[m], weights=wv[m])
                    entropy = -prevalence * np.log(prevalence) - (1 - prevalence) * np.log(1 - prevalence)
                    loss_rows.append(dict(outcome=outcome, family=family, axis=axis, level=level, prevalence=prevalence, log_loss=loss, prevalence_only_loss=entropy, multiplier=factors[level]))
                models['loss_reweight'] = refit(enc, training_w * np.array([factors.get(l, 1.0) for l in g[train]]))
                for kind, remove in (('direct_exclusion', [axis]), ('proxy_exclusion', [axis] + PROXIES[axis])):
                    models[kind] = refit(model_matrix(d[[c for c in features if c not in remove]], train), training_w)
                for name, (v, t) in models.items():
                    cut = threshold(yv, v, wv)
                    cut_m = threshold(yv, v, wv, 'workload', {'selection': workload})
                    policies[name], matched[name] = ((t >= cut).astype(float), (t >= cut_m).astype(float))
                    cutoff_rows.extend([dict(outcome=outcome, family=family, axis=axis, method=name, level='All', cutoff=c, probability=1, policy=p) for c, p in [(cut, 'operating'), (cut_m, 'matched_workload')]])
                    score_rows.append(dict(outcome=outcome, family=family, axis=axis, method=name, **score_metrics(yt, t, wt, calibration=True)))
                cutoff_rows.append(dict(outcome=outcome, family=family, axis=axis, method='baseline', level='All', cutoff=cut0, probability=1, policy='operating'))
                target = rates(yv, zv0, wv)
                mixtures = randomized_eo(yv, v0, wv, gv, eligible_v)
                for name in ('dp', 'tpr', 'eo', 'f2', 'youden', 'randomized_eo'):
                    p = zt0.copy()
                    for l in sorted(set(gv) | set(gt)):
                        m = gv == l
                        if name == 'randomized_eo' and l in mixtures:
                            cuts, probs = mixtures[l]
                        elif name != 'randomized_eo' and l in eligible_v:
                            cuts, probs = ([threshold(yv[m], v0[m], wv[m], name, target)], [1.0])
                        else:
                            cuts, probs = ([cut0], [1.0])
                        p[gt == l] = (t0[gt == l, None] >= np.array(cuts)) @ np.array(probs)
                        cutoff_rows.extend((dict(outcome=outcome, family=family, axis=axis, method=name, level=l, cutoff=c, probability=q, policy='operating', used_global_fallback=l not in eligible_v or (name == 'randomized_eo' and l not in mixtures)) for c, q in zip(cuts, probs)))
                    policies[name] = p
                if False:
                    train_levels = set((z['level'] for z in support(y[train], training_w, g[train], dgroup[train], bool(args.design)) if z['stable']))
                    allowed = sorted(train_levels.intersection(eligible_v))

                    def fit_cost(label, cost):
                        est = DummyClassifier(strategy='constant', constant=label[0]) if np.all(label == label[0]) else model(family, params, seed)
                        est.fit(enc[train], label, sample_weight=cost / cost.mean())
                        return est
                    learned, mixtures_c = constrained_policies(enc, y, np.where(np.isin(np.arange(len(w)), train), 1.0, w) if args.unweighted_training else w, train, val, test, (g[train], gv), allowed, fit_cost)
                    policies.update(learned)
                    mixture_rows.extend((dict(outcome=outcome, family=family, axis=axis, **r) for r in mixtures_c))
                if args.extended:
                    for other_axis in AXES:
                        go = d[other_axis].to_numpy()[test]
                        other_levels = [z['level'] for z in support(yt, wt, go, dgroup[test], bool(args.design)) if z['stable']]
                        if len(other_levels) < 2:
                            continue
                        values = paired_decisions(yt, wt, go, dgroup[test], list(policies.values()), other_levels, args.bootstrap, seed, strata)['eo_gap']
                        for j, name in enumerate(policies):
                            spillover_rows.append(dict(outcome=outcome, family=family, target_axis=axis, audited_axis=other_axis, method=name, **interval(values[:, j]), **{f'delta_{k}': v for k, v in interval(values[:, j] - values[:, 0]).items()}))
                for tag, mapping in (('operating', policies), ('matched_workload', matched)):
                    ref = {} if tag != 'operating' else {f'null_{k}': (1 - k / 100) * zt0 + k / 100 * workload for k in range(0, 101, 5)}
                    entries = mapping | ref
                    stats = paired_decisions(yt, wt, gt, dgroup[test], list(entries.values()), levels, args.bootstrap, seed, strata)
                    if ref and len(levels) > 1:
                        n_primary = len(mapping)
                        e = stats['eo_gap']
                        b = stats['balanced_accuracy'][:, 0, :]
                        for j, name in enumerate(mapping):
                            gap = e[:, j]
                            start = e[:, n_primary]
                            comparable = (start > 0) & (gap <= start) & (gap >= 0)
                            fraction = np.divide(gap, start, out=np.zeros_like(gap), where=start > 0)
                            expected = 0.5 + (b[:, 0] - 0.5) * fraction
                            margin = np.where(comparable, b[:, j] - expected, np.nan)
                            degradation.append(dict(outcome=outcome, family=family, axis=axis, method=name, metric='balanced_accuracy_advantage_at_equal_gap', **interval(margin)))
                            if name in {'baseline', 'eo', 'randomized_eo', 'rw'}:
                                for m in ('tpr', 'fpr'):
                                    v = stats[m][0, 1:, j]
                                    if np.isfinite(v).all():
                                        gap_drivers.append(dict(outcome=outcome, family=family, axis=axis, method=name, metric=m, low=levels[int(v.argmin())], high=levels[int(v.argmax())], gap=np.ptp(v)))
                    for j, name in enumerate(entries):
                        base = dict(outcome=outcome, family=family, axis=axis, method=name, policy=tag)
                        for metric, value in stats.items():
                            if value.ndim == 2:
                                dest = reference_rows if name in ref else gap_rows
                                dest.append(dict(**base, metric=metric, **interval(value[:, j]), **{f'delta_{k}': v for k, v in interval(value[:, j] - value[:, 0]).items()}))
                            elif name not in ref:
                                for i, l in enumerate(['Overall'] + levels):
                                    value_i = value[:, i, j]
                                    rate_rows.append(dict(**base, level=l, metric=metric, **interval(value_i), **{f'delta_{k}': v for k, v in interval(value_i - value[:, i, 0]).items()}))
                        if name in ref:
                            reference_rows.append(dict(**base, metric='balanced_accuracy', **interval(stats['balanced_accuracy'][:, 0, j])))
                            continue
                        for k in (0.05, 0.1, 0.2, 0.3, 0.5):
                            rr = rates(yt, entries[name], wt)
                            fp, tp = (rr['fp_per_1000'] / 1000, rr['selection'] - rr['fp_per_1000'] / 1000)
                            prev = np.average(yt, weights=wt)
                            utility_rows.append(dict(**base, cost_threshold=k, net_benefit=tp - fp * k / (1 - k), flag_all=prev - (1 - prev) * k / (1 - k), flag_none=0.0))
                        point_rows.append(dict(**base, **rates(yt, entries[name], wt)))
    for name, records in dict(splits=split_rows, cv_search=cv_rows, score_metrics=score_rows, decision_metrics=point_rows, subgroup_support=support_rows, group_rates=rate_rows, fairness=gap_rows, thresholds=cutoff_rows, random_reference=reference_rows, loss_weights=loss_rows, hypothetical_net_benefit=utility_rows, constrained_mixtures=mixture_rows, feature_ablation=ablation_rows, descriptive=descriptive_rows, intersectional_metrics=intersection_rates, spillover=spillover_rows, baseline_threshold_sweep=sweep_rows, benchmark=benchmark, reference_comparisons=degradation, gap_drivers=gap_drivers).items():
        pd.DataFrame(records).to_csv(args.out / f'{name}.csv', index=False)
    packages = ['numpy', 'pandas', 'scikit-learn', 'scipy', 'lightgbm'] + (['xgboost'] if args.standard_benchmark else [])
    meta = dict(seed=seed, bootstrap=args.bootstrap, candidates=list(search_space), training_weighted=not args.unweighted_training, design_input_supplied=bool(args.design), status='revision analysis', features=features, known_proxies=PROXIES, runtime=platform.python_version(), packages={n: version(n) for n in packages})
    (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LASI fairness mitigation analysis')
    for field in ('processed', 'source', 'out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--design', type=Path, help='Verified prim_key, globally unique psu, and stratum')
    parser.add_argument('--household-clusters', action='store_true')
    parser.add_argument('--unweighted-training', action='store_true')
    parser.add_argument('--extended', action='store_true')
    parser.add_argument('--standard-benchmark', action='store_true')
    parser.add_argument('--seed', type=int, default=20261123)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--n-iter', type=int, default=7)
    args = parser.parse_args()
    if not args.design and (not args.household_clusters):
        parser.error('Supply --design with PSU and stratum identifiers, or add --household-clusters to resample households')
    run(args)
