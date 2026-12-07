import config
import json, pathlib
import numpy as np
import pandas as pd
R3 = R5 = config.RESULTS
P = R3 / 'primary'
SEL = pd.read_csv(P / 'benchmark.csv').query('selected').set_index('outcome').family.to_dict()
AXN = {'caste': 'Caste', 'MPCE_quintile_label': 'MPCE quintile', 'region': 'Region', 'residence': 'Residence'}
ON = {'outpatient': 'Outpatient care', 'hospitalization': 'Hospitalization'}
sp = pd.read_csv(P / 'spillover.csv')
sp = sp[(sp.family == sp.outcome.map(SEL)) & (sp.target_axis != sp.audited_axis) & ~sp.method.isin(['baseline', 'f2', 'youden'])]
cs = pd.read_csv(R5 / 'exp_f_constrained_spillover' / 'constrained_spillover.csv')
cs = cs[(cs.target_axis != cs.audited_axis) & (cs.method != 'baseline')]
allsp = pd.concat([sp[cs.columns.intersection(sp.columns)], cs[cs.columns.intersection(sp.columns)]], ignore_index=True)
rows = []
for o in ON:
    for t in AXN:
        z = allsp[(allsp.outcome == o) & (allsp.target_axis == t)]
        rows.append(dict(outcome=ON[o], target_axis=AXN[t], comparisons=len(z), wider=int((z.delta_estimate > 0).sum()), narrower=int((z.delta_estimate < 0).sum()), wider_ci=int((z.delta_ci_low > 0).sum()), narrower_ci=int((z.delta_ci_high < 0).sum())))
s12 = pd.DataFrame(rows)
s12.to_csv(R5 / 'S12_spillover_all12.csv', index=False)
tot = s12.groupby('outcome')[['comparisons', 'wider', 'narrower', 'wider_ci', 'narrower_ci']].sum()
o_, h_ = (tot.loc['Outpatient care'], tot.loc['Hospitalization'])
assert o_.comparisons == 144 and h_.comparisons == 144
NUM = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}
tail = f'but the paired interval excluded no change for only {NUM.get(int(o_.wider_ci), o_.wider_ci)} widening for each outcome' if o_.wider_ci == h_.wider_ci else f'but paired intervals excluded no change for only {o_.wider_ci} and {h_.wider_ci} of these widenings, respectively'
sent = f'On non-target axes, including the constrained learner, gaps widened in {o_.wider} of {o_.comparisons} outpatient and {h_.wider} of {h_.comparisons} hospitalization comparisons, {tail} (supplementary table S12).'
(R5 / 'spillover_summary.json').write_text(json.dumps(dict(sentence=sent, totals=tot.to_dict()), indent=1, default=int), encoding='utf-8')
print(sent)
FN = {'lightgbm': 'LightGBM', 'xgboost': 'XGBoost', 'logistic': 'Logistic regression', 'random_forest': 'Random forest', 'gradient_boosting': 'Gradient boosting', 'adaboost': 'AdaBoost'}
rows = []
for seed in (20261124, 20261125, 20261126):
    d = R5 / f'repeat_{seed}'
    b = pd.read_csv(d / 'benchmark.csv')
    f = pd.read_csv(d / 'fairness.csv')
    dm = pd.read_csv(d / 'decision_metrics.csv')
    for o, axis, m, lab in (('outpatient', 'region', 'eo', 'Region EOdet'), ('hospitalization', 'MPCE_quintile_label', 'rw', 'MPCE RW')):
        fam = b.query('outcome == @o and selected').family.iloc[0]
        auroc = b.query("outcome == @o and selected and metric == 'auroc'").estimate.iloc[0]
        g = f[(f.outcome == o) & (f.family == fam) & (f.axis == axis) & (f.policy == 'operating') & (f.metric == 'eo_gap')].set_index('method').estimate
        ba = dm[(dm.outcome == o) & (dm.family == fam) & (dm.axis == axis) & (dm.policy == 'operating')].set_index('method').balanced_accuracy
        rows.append(dict(seed=seed, outcome=ON[o], family=FN[fam], evaluation_auroc=auroc, setting=lab, eo_gap_baseline=g['baseline'], eo_gap_after=g[m], change=g[m] - g['baseline'], ba_baseline=ba['baseline'], ba_after=ba[m]))
rp = pd.DataFrame(rows)
rp.to_csv(R5 / 'S11b_repeat6.csv', index=False)
print(rp.round(3).to_string())
op, hp = (rp[rp.outcome == 'Outpatient care'], rp[rp.outcome == 'Hospitalization'])
persist = (rp.change < 0).all()
fams = {o: sorted(set(z.family)) for o, z in rp.groupby('outcome')}
sent = 'Repeating the full analysis, including the six-family model search, in three further household-grouped partitions ' + ('reproduced both highlighted reductions' if persist else 'did not reproduce both highlighted reductions in every partition') + f' (outpatient regional gap {op.eo_gap_baseline.min():.3f}–{op.eo_gap_baseline.max():.3f} at baseline and {op.eo_gap_after.min():.3f}–{op.eo_gap_after.max():.3f} after region-specific thresholds; hospitalization consumption gap {hp.eo_gap_baseline.min():.3f}–{hp.eo_gap_baseline.max():.3f} and {hp.eo_gap_after.min():.3f}–{hp.eo_gap_after.max():.3f} after reweighing).'
(R5 / 'repeat6_summary.json').write_text(json.dumps(dict(sentence=sent, persist=bool(persist), families={k: v for k, v in fams.items()}), indent=1), encoding='utf-8')
print(sent)
