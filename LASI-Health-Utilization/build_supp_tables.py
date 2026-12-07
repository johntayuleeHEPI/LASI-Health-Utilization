import config
import json, pathlib, ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = config.RESULTS
P, X = (R / 'primary', R / 'extra' / 'analysis_additions')
SH = R / 'extra' / 'SHAP_mpce_complete'
H = pathlib.Path(__file__).resolve().parents[2]
RUNS, OUT = (config.RESULTS, config.RESULTS / 'tables')
OUT.mkdir(parents=True, exist_ok=True)
FIG = config.RESULTS / 'figures'
AX = {'caste': 'Caste', 'MPCE_quintile_label': 'MPCE quintile', 'region': 'Region', 'residence': 'Residence', 'gender': 'Sex', 'age_band': 'Age group', 'education': 'Education', 'caste+gender': 'Caste x sex', 'caste+MPCE_quintile_label': 'Caste x MPCE', 'caste+region': 'Caste x region', 'caste+MPCE_quintile_label+gender+region': 'Caste x MPCE x sex x region', 'overall': 'Overall'}
OUTC = {'outpatient': 'Outpatient care', 'hospitalization': 'Hospitalization'}
FAM = {'lightgbm': 'LightGBM', 'logistic': 'Logistic regression', 'random_forest': 'Random forest', 'gradient_boosting': 'Gradient boosting', 'adaboost': 'AdaBoost', 'xgboost': 'XGBoost'}
METH = {'baseline': 'Baseline', 'group': 'GBal', 'cell': 'CBal', 'rw': 'RW', 'loss_reweight': 'LossRW', 'direct_exclusion': 'Direct', 'proxy_exclusion': 'Proxy', 'weighted_eo_reduction_0.02': 'C02', 'weighted_eo_reduction_0.05': 'C05', 'dp': 'DP', 'tpr': 'TPR', 'eo': 'EOdet', 'randomized_eo': 'EOrand', 'f2': 'F2 (comparator)', 'youden': 'Youden (comparator)'}
STAGE = {'group': 'Pre', 'cell': 'Pre', 'rw': 'Pre', 'loss_reweight': 'Pre', 'direct_exclusion': 'Pre', 'proxy_exclusion': 'Pre', 'weighted_eo_reduction_0.02': 'In', 'weighted_eo_reduction_0.05': 'In', 'dp': 'Post', 'tpr': 'Post', 'eo': 'Post', 'randomized_eo': 'Post', 'f2': 'Comparator', 'youden': 'Comparator', 'baseline': 'Baseline'}
LEV = {'0.0': 'Urban', '1.0': 'Rural', '1 Male': 'Male', '2 Female': 'Female'}

def lab(df):
    df = df.copy()
    for c, m in (('outcome', OUTC), ('family', FAM), ('axis', AX), ('target_axis', AX), ('audited_axis', AX), ('method', METH)):
        if c in df:
            df[c] = df[c].map(lambda v: m.get(v, v))
    if 'level' in df:
        df['level'] = df['level'].astype(str).map(lambda v: ' | '.join((LEV.get(z, z) for z in v.split(' | '))))
    return df

def suppress(df, cols):
    df = df.copy()
    for raw, eff in (('events', 'effective_events'), ('non_events', 'effective_non_events'), ('events', 'event_clusters'), ('non_events', 'non_event_clusters')):
        if raw in df and eff in df:
            small = pd.to_numeric(df[raw], errors='coerce') < 10
            df[eff] = df[eff].astype(object)
            df.loc[small, eff] = 'suppressed'
    for c in cols:
        if c in df:
            df[c] = df[c].astype(object)
            df.loc[pd.to_numeric(df[c], errors='coerce') < 10, c] = '<10'
    return df
tables = {}
key = {}
feat = json.loads((P / 'manifest.json').read_text())['features']
import sys as _sys
_sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from feature_dictionary import DIC
import run_revision as _rr
BLK = {**{c: 'Demographic/geographic' for c in _rr.DEMO}, **{c: 'Socioeconomic/household' for c in _rr.SOCIAL}, **{c: 'Health, function, behaviour' for c in _rr.HEALTH}}
assert set(feat) == set(DIC), set(feat) ^ set(DIC)
s1 = pd.DataFrame([dict(variable=f, label=DIC[f][0], block=BLK[f], timing_relative_to_12_month_window=DIC[f][1]) for f in feat])
tables['S1_feature_dictionary'] = s1
tables['S2_partitions'] = lab(pd.read_csv(P / 'splits.csv'))
b = pd.read_csv(P / 'benchmark.csv')
bb = b.pivot_table(index=['outcome', 'family', 'selected'], columns='metric', values='estimate').reset_index()
for m in ('auroc', 'average_precision'):
    lo = b[b.metric == m].set_index(['outcome', 'family'])
    bb[f'{m}_ci'] = [f"{lo.loc[(o, f), 'ci_low']:.3f} to {lo.loc[(o, f), 'ci_high']:.3f}" for o, f in zip(bb.outcome, bb.family)]
cv = pd.read_csv(P / 'cv_search.csv')
cvb = cv.groupby(['outcome', 'family']).agg(cv_auroc_primary=('mean_cv_auroc', 'max'), configs_primary=('mean_cv_auroc', 'size')).reset_index()
s3 = bb.merge(cvb, on=['outcome', 'family'])
tables['S3_benchmark'] = lab(s3)
SEL = b[b.selected].groupby('outcome').family.first().to_dict()
key['selected'] = SEL
tables['S4b_loss_weights'] = lab(pd.read_csv(P / 'loss_weights.csv'))
th = pd.read_csv(P / 'thresholds.csv')
th = th[~th.method.str.startswith('weighted_eo_reduction')]
tables['S5_thresholds'] = lab(th)
_cms = pd.read_csv(RUNS / 'exp_b_constrained_balanced_selected' / 'constrained_mixtures.csv')
_cms['family'] = _cms.outcome.map(SEL)
cm = pd.concat([_cms, pd.read_csv(RUNS / 'exp_b_constrained_balanced' / 'constrained_mixtures.csv').assign(family='logistic')])
cm = cm[cm.method.str.endswith('balanced')].assign(method=lambda z: z.method.str[:3])
tables['S5b_constrained_mixtures'] = lab(cm)
sup = pd.read_csv(P / 'subgroup_support.csv')
tables['S6_subgroup_support'] = suppress(lab(sup), ['events', 'non_events', 'event_clusters', 'non_event_clusters'])
f = pd.read_csv(P / 'fairness.csv')
base = f[(f.method == 'baseline') & (f.policy == 'operating')][['outcome', 'family', 'axis', 'metric', 'estimate', 'ci_low', 'ci_high', 'valid_replicates']]
tables['S7_baseline_gaps'] = lab(base)
sw = pd.read_csv(P / 'baseline_threshold_sweep.csv')
tables['S7b_threshold_sweep'] = lab(sw)
im = pd.read_csv(P / 'intersectional_metrics.csv')
tables['S8_additional_axes_intersections'] = suppress(lab(im), ['events', 'non_events'])
gr = pd.read_csv(P / 'group_rates.csv')
ov = gr[gr.level == 'Overall'].pivot_table(index=['outcome', 'family', 'axis', 'method', 'policy'], columns='metric', values='estimate').reset_index()
ovd = gr[(gr.level == 'Overall') & gr.metric.isin(['balanced_accuracy', 'tpr', 'selection'])]
ovd = ovd.pivot_table(index=['outcome', 'family', 'axis', 'method', 'policy'], columns='metric', values=['delta_estimate', 'delta_ci_low', 'delta_ci_high'])
ovd.columns = [f'{b_}_{a_}' for a_, b_ in ovd.columns]
ovd = ovd.reset_index()
fe = f[f.metric.isin(['eo_gap', 'tpr_gap', 'fpr_gap', 'selection_gap'])]
fe = fe.pivot_table(index=['outcome', 'family', 'axis', 'method', 'policy'], columns='metric', values=['estimate', 'ci_low', 'ci_high', 'delta_estimate', 'delta_ci_low', 'delta_ci_high'])
fe.columns = [f'{b_}_{a_}' for a_, b_ in fe.columns]
fe = fe.reset_index()
s9 = fe.merge(ov, on=['outcome', 'family', 'axis', 'method', 'policy'], how='left').merge(ovd, on=['outcome', 'family', 'axis', 'method', 'policy'], how='left')
s9 = s9[~s9.method.str.startswith('weighted_eo_reduction')]
add = []
for fam0, d_ in (('selected', 'exp_b_constrained_balanced_selected'), ('logistic', 'exp_b_constrained_balanced')):
    c = pd.read_csv(RUNS / d_ / 'constrained_paired.csv')
    c = c[c.method.str.endswith('balanced')]
    for _, r in c.iterrows():
        fam = SEL[r.outcome] if fam0 == 'selected' else fam0
        row = dict(outcome=r.outcome, family=fam, axis=r.axis, policy='operating', method={'C02_balanced': 'weighted_eo_reduction_0.02', 'C05_balanced': 'weighted_eo_reduction_0.05'}[r.method])
        for m in ('eo_gap', 'tpr_gap', 'fpr_gap', 'selection_gap'):
            row |= {f'{m}_estimate': r[m], f'{m}_ci_low': r[f'{m}_lo'], f'{m}_ci_high': r[f'{m}_hi'], f'{m}_delta_estimate': r[f'd_{m}'], f'{m}_delta_ci_low': r[f'd_{m}_lo'], f'{m}_delta_ci_high': r[f'd_{m}_hi']}
        for m in ('balanced_accuracy', 'tpr', 'fpr', 'ppv', 'selection', 'fp_per_1000', 'fn_per_1000'):
            row[m] = r[m]
        for m in ('balanced_accuracy', 'tpr', 'selection'):
            row |= {f'{m}_delta_estimate': r[f'd_{m}'], f'{m}_delta_ci_low': r[f'd_{m}_lo'], f'{m}_delta_ci_high': r[f'd_{m}_hi']}
        row['specificity'] = 1 - r['fpr']
        add.append(row)
s9 = pd.concat([s9, pd.DataFrame(add)], ignore_index=True)
s9['stage'] = s9.method.map(STAGE)
tables['S9_all_estimates'] = lab(s9)
ref = pd.read_csv(P / 'reference_comparisons.csv')
ref = ref[~ref.method.str.startswith('weighted_eo_reduction')]
radd = []
for fam0, d_ in (('selected', 'exp_b_constrained_balanced_selected'), ('logistic', 'exp_b_constrained_balanced')):
    c = pd.read_csv(RUNS / d_ / 'constrained_paired.csv')
    c = c[c.method.str.endswith('balanced')]
    for _, r in c.iterrows():
        fam = SEL[r.outcome] if fam0 == 'selected' else fam0
        radd.append(dict(outcome=r.outcome, family=fam, axis=r.axis, method={'C02_balanced': 'weighted_eo_reduction_0.02', 'C05_balanced': 'weighted_eo_reduction_0.05'}[r.method], metric='balanced_accuracy_advantage_at_equal_gap', estimate=r.ref_margin if np.isfinite(r.ref_margin) else np.nan, ci_low=r.ref_margin_lo, ci_high=r.ref_margin_hi, valid_replicates=r.ref_valid))
ref = pd.concat([ref, pd.DataFrame(radd)], ignore_index=True)
tables['S10_reference_comparison'] = lab(ref)
r = ref[(ref.family == ref.outcome.map(SEL)) & ~ref.method.isin(['baseline', 'f2', 'youden']) & ref.estimate.notna()]
key['reference'] = {o: dict(comparable=int(len(z)), above_point=int((z.estimate > 0).sum()), above_ci=int((z.ci_low > 0).sum())) for o, z in r.groupby('outcome')}
key['reference']['total'] = dict(comparable=int(len(r)), above_point=int((r.estimate > 0).sum()), above_ci=int((r.ci_low > 0).sum()))
tw = pd.read_csv(R / 'training_weight_contrast.csv')
tables['S11a_training_weights'] = lab(tw[tw.policy == 'operating'])
rep = []
for seed in (20261124, 20261125, 20261126):
    d_ = R / f'repeat_{seed}'
    bm = pd.read_csv(d_ / 'benchmark.csv')
    ff = pd.read_csv(d_ / 'fairness.csv')
    for o, a, m in (('outpatient', 'region', 'eo'), ('hospitalization', 'MPCE_quintile_label', 'rw')):
        for fam in ('lightgbm', 'logistic'):
            z = ff[(ff.outcome == o) & (ff.axis == a) & (ff.method == m) & (ff.family == fam) & (ff.metric == 'eo_gap') & (ff.policy == 'operating')]
            if len(z):
                rep.append(dict(seed=seed, outcome=o, family=fam, selected=bool(bm[(bm.outcome == o) & (bm.family == fam)].selected.iloc[0]), evaluation_auroc=bm[(bm.outcome == o) & (bm.family == fam) & (bm.metric == 'auroc')].estimate.iloc[0], target_axis=a, method=m, eo_gap=z.estimate.iloc[0], change_from_baseline=z.delta_estimate.iloc[0]))
tables['S11b_repeat_partitions'] = lab(pd.DataFrame(rep))
tables['S11c_recorded_count_sensitivity'] = lab(pd.read_csv(X / 'raw_count_sensitivity.csv'))
tables['S11d_split_comparison'] = lab(pd.read_csv(RUNS / 'exp_a_split_comparison' / 'auroc_decomposition.csv'))
tables['S11f_feature_blocks_bp'] = lab(pd.read_csv(X / 'paired_ablation.csv'))
tables['S11g_calibration'] = suppress(lab(pd.read_csv(X / 'calibration.csv')), ['events', 'non_events'])
nb = pd.read_csv(P / 'hypothetical_net_benefit.csv')
nb = nb[~nb.method.str.startswith('weighted_eo_reduction') & ~nb.method.str.startswith('null_')]
tables['S13_hypothetical_net_benefit'] = lab(nb)
z = nb[(nb.method == 'baseline') & (nb.family == nb.outcome.map(SEL)) & (nb.policy == 'operating') & (nb.axis == 'caste')]
key['net_benefit_baseline'] = z[['outcome', 'cost_threshold', 'net_benefit', 'flag_all']].round(4).to_dict('records')
sp = pd.read_csv(P / 'spillover.csv')
tables['S12_spillover'] = lab(sp[~sp.method.str.startswith('weighted_eo_reduction')])
g = gr[(gr.policy == 'operating') & ((gr.outcome == 'outpatient') & (gr.axis == 'region') & gr.method.isin(['baseline', 'eo']) | (gr.outcome == 'hospitalization') & (gr.axis == 'MPCE_quintile_label') & gr.method.isin(['baseline', 'rw']))]
g = g[g.family == g.outcome.map(SEL)]
tables['FigS4_group_rates'] = lab(g)
tables['FigS7_shap_before_after'] = pd.read_csv(SH / 'shap_aggregate.csv')
ds = pd.read_csv(P / 'descriptive.csv')
cr = ds[(ds.outcome == 'outpatient') & (ds.axis == 'caste+region')].copy()
cr[['caste', 'region']] = cr.level.str.split(' \\| ', regex=True, expand=True)
pt = cr.pivot_table(index='caste', columns='region', values='weight_share', aggfunc='sum')
share = (pt.div(pt.sum(axis=1), axis=0) * 100).round(1)
ptn = cr.pivot_table(index='caste', columns='region', values='n', aggfunc='sum')
tables['S8b_caste_by_region'] = share.reset_index()
key['ST_in_NE_weighted_pct'] = float(share.loc['Scheduled tribe', 'Northeast'])
key['ST_in_NE_unweighted_pct'] = float((ptn.loc['Scheduled tribe', 'Northeast'] / ptn.loc['Scheduled tribe'].sum() * 100).round(1))
key['NE_share_ST_unweighted_pct'] = float((ptn.loc['Scheduled tribe', 'Northeast'] / ptn['Northeast'].sum() * 100).round(1))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, layout='constrained')
col = {'caste': '#4278b6', 'MPCE_quintile_label': '#de8a38', 'region': '#3a9b70', 'residence': '#d85d55'}
for ax, o in zip(axs, OUTC):
    z = sw[(sw.outcome == o) & (sw.family == SEL[o])]
    for a_, c_ in col.items():
        q = z[z.axis == a_].sort_values('cutoff')
        ax.plot(q.cutoff, q.eo_gap, color=c_, lw=1.8, label=AX[a_])
    cut = th[(th.outcome == o) & (th.family == SEL[o]) & (th.method == 'baseline') & (th.policy == 'operating')].cutoff.iloc[0]
    ax.axvline(cut, ls='--', color='#555', lw=1)
    ax.text(cut, 0.02, f' baseline {cut:.3f}', fontsize=8, color='#333')
    ax.set(title=OUTC[o], xlabel='Probability threshold', xlim=(0, 1))
    ax.grid(alpha=0.2)
    ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel('Equalized-odds gap')
axs[1].legend(frameon=False, fontsize=8.5)
fig.savefig(FIG / 'supp_threshold_sweep.png', dpi=300, facecolor='white')
with pd.ExcelWriter(OUT / 'Supplementary_data_tables.xlsx') as xw:
    readme = pd.DataFrame({'sheet': list(tables), 'rows': [len(t) for t in tables.values()]})
    readme.to_excel(xw, sheet_name='README', index=False)
    for k, t in tables.items():
        t.to_excel(xw, sheet_name=k[:31], index=False)
        t.to_csv(OUT / f'{k}.csv', index=False)
(OUT / 'key_numbers.json').write_text(json.dumps(key, indent=1, default=str))
print(json.dumps(key, indent=1, default=str))
