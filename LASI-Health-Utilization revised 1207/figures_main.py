import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

def tree_contrib(fit, Xm):
    if hasattr(fit, 'booster_'):
        z = fit.booster_.predict(Xm.astype(np.float64), pred_contrib=True, num_threads=4)
        raw = fit.booster_.predict(Xm, raw_score=True, num_threads=4)
    else:
        import xgboost as xgb
        dm = xgb.DMatrix(Xm)
        b = fit.get_booster()
        z = b.predict(dm, pred_contribs=True)
        raw = b.predict(dm, output_margin=True)
    z = z.toarray() if hasattr(z, 'toarray') else np.asarray(z)
    return (np.asarray(z, dtype=np.float64), np.asarray(raw, dtype=np.float64))
from scipy.stats import gaussian_kde
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
root, processed, source, out = map(Path, sys.argv[1:])
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
RUNS = root
from run_revision import CAT, DEMO, SOCIAL, HEALTH, OUTCOMES, WEIGHT, fitted_matrix, prepare, scores
from core import partitions, support, score_metrics
out.mkdir(parents=True, exist_ok=True)
primary = root / 'primary'
seed = json.loads((primary / 'manifest.json').read_text())['seed']
d = prepare(SimpleNamespace(processed=processed, source=source, design=None))
w = d[WEIGHT].to_numpy()
h = d.hhid.to_numpy()
tr, va, te = partitions(h, seed)
i, j = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3).split(va, groups=h[va]))
folds = (va[i], va[j], te)
features = DEMO + SOCIAL + HEALTH
cat = [c for c in features if c in CAT]
num = [c for c in features if c not in CAT]
imp = SimpleImputer(strategy='median', add_indicator=True)
prep = ColumnTransformer([('num', make_pipeline(imp, StandardScaler()), num), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat)], sparse_threshold=1.0).fit(d[features].iloc[tr])
X = prep.transform(d[features]).astype(np.float32)
im = prep.named_transformers_['num'].steps[0][1]
mapping = np.asarray([c for c, s in zip(num, im.statistics_) if not np.isnan(s)] + [num[j] for j in im.indicator_.features_] + [c for c, levels in zip(cat, prep.named_transformers_['cat'].categories_) for _ in levels])
assert len(mapping) == X.shape[1]
bench = pd.read_csv(primary / 'benchmark.csv')
cv = pd.read_csv(primary / 'cv_search.csv')
fair = pd.read_csv(primary / 'fairness.csv')
dec = pd.read_csv(primary / 'decision_metrics.csv')
ref = pd.read_csv(primary / 'random_reference.csv')
group = pd.read_csv(primary / 'group_rates.csv')
axis_names = {'caste': 'Caste', 'MPCE_quintile_label': 'MPCE quintile', 'region': 'Region', 'residence': 'Residence'}
onames = {'outpatient': 'Outpatient care', 'hospitalization': 'Hospitalization'}
families = dict(zip(['logistic', 'random_forest', 'gradient_boosting', 'adaboost', 'lightgbm', 'xgboost'], ['Logistic regression', 'Random forest', 'Gradient boosting', 'AdaBoost', 'LightGBM', 'XGBoost']))
palette = ['#4278b6', '#de8a38', '#3a9b70', '#d85d55', '#7b58a5', '#795c4e']
label = {'MPCE_quintile_label': 'MPCE quintile', 'grip': 'Grip strength', 'gender': 'Sex', 'state': 'State', 'chr_heart': 'Chronic heart disease', 'chr_lung': 'Chronic lung disease', 'bone_joint': 'Bone or joint condition', 'selfrated': 'Self-rated health', 'hypertension_self': 'Reported hypertension', 'adl': 'Activities of daily living', 'iadl': 'Instrumental activities of daily living', 'working_status': 'Working status', 'bmi': 'Body mass index', 'vision_self': 'Self-reported vision', 'public_HI': 'Public health insurance', 'private_HI': 'Private health insurance', 'hhsize': 'Household size', 'hh_head_sex': 'Household head sex', 'martial_status': 'Marital status'}
from feature_dictionary import DIC as _DIC
label = {**{k: v[0] for k, v in _DIC.items()}, **label, 'pa_moderate': 'Weekly moderate activity', 'pa_minute2': 'Minutes of moderate activity', 'angina pectoris': 'Angina', 'cesd2': 'Depressive symptom (CES-D item 2)'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, name):
    fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.12)
    plt.close(fig)

def tidy(a):
    a.set_axisbelow(True)
    a.grid(alpha=0.19)
roc, axs = plt.subplots(1, 2, figsize=(12.2, 4.65), sharex=True, sharey=True, layout='constrained')
import seaborn as sns

def july_shap(o, mat, fvals, imp, path):
    top = list(np.argsort(imp)[::-1][:10])
    names = [label.get(features[k], features[k].replace('_', ' ').capitalize()) for k in top]
    rng = np.random.default_rng(seed)
    take = rng.choice(np.arange(mat.shape[0]), size=min(900, mat.shape[0]), replace=False)
    long = pd.DataFrame([dict(feature=n, shap_value=mat[i, k], feature_value=fvals[features[k]][i]) for k, n in zip(top, names) for i in take])
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7), gridspec_kw={'width_ratios': [1.0, 1.35]}, constrained_layout=True)
    axes[0].barh(names[::-1], [imp[k] for k in top][::-1], color='#7C7C7C')
    axes[0].set_xlabel('Mean absolute SHAP value')
    axes[0].set_ylabel('')
    axes[0].set_title('Global importance')
    axes[0].grid(axis='x', alpha=0.2)
    sns.violinplot(data=long, y='feature', x='shap_value', order=names, ax=axes[1], inner=None, linewidth=0.55, color='#DFE7FF', cut=0, density_norm='width')
    sc = axes[1].scatter(long['shap_value'], pd.Categorical(long['feature'], categories=names, ordered=True).codes + np.random.default_rng(seed).normal(0, 0.055, len(long)), c=long['feature_value'], cmap='coolwarm', s=5, alpha=0.38, linewidth=0, rasterized=True)
    axes[1].axvline(0, color='#4B5563', linewidth=0.9)
    axes[1].set_xlabel('SHAP value')
    axes[1].set_ylabel('')
    axes[1].set_title('Direction and distribution')
    axes[1].grid(axis='x', alpha=0.2)
    cb = fig.colorbar(sc, ax=axes[1], shrink=0.82, pad=0.02)
    cb.set_label('Feature value')
    cb.set_ticks([0, 1])
    cb.set_ticklabels(['Low', 'High'])
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
heat, hs = plt.subplots(1, 2, figsize=(11, 3.75), layout='constrained')
selection = {}
extra = []
shap_rows = []
for oi, (o, (column, _, _)) in enumerate(OUTCOMES.items()):
    print(o, flush=True)
    y = d[column].gt(0).astype(int).to_numpy()
    selected = bench.query('outcome == @o and selected').family.iloc[0]
    selection[o] = selected
    for (family, name), color in zip(families.items(), palette):
        q = cv.query('outcome == @o and family == @family').sort_values('mean_cv_auroc', ascending=False, kind='stable')
        fit = fitted_matrix(X, y, w[tr], tr, family, ast.literal_eval(q.params.iloc[0]), seed)
        _, p = scores(fit, X, y, w, folds)
        q = bench.query('outcome == @o and family == @family').set_index('metric')
        for k, v in score_metrics(y[te], p, w[te]).items():
            np.testing.assert_allclose(v, q.estimate[k], atol=1e-10, rtol=0)
        row = q.loc['auroc']
        fpr, tpr, _ = roc_curve(y[te], p, sample_weight=w[te])
        t = f'{name}  {row.estimate:.3f} ({row.ci_low:.3f}–{row.ci_high:.3f})'
        axs[oi].plot(fpr, tpr, color=color, lw=2.35 if family == selected else 1.35, label=t)
        if family != selected:
            continue
        z, raw_margin = tree_contrib(fit, X[te])
        np.testing.assert_allclose(z.sum(axis=1), raw_margin, atol=0.0001, rtol=1e-05)
        mat = np.stack([z[:, :-1][:, mapping == k].sum(axis=1) for k in features]).T
        imp = np.average(abs(mat), axis=0, weights=w[te])
        shap_rows.extend(((o, k, v) for k, v in zip(features, imp)))
        top = np.argsort(imp)[-10:]
        raw = d[features].iloc[te]
        fvals = {}
        for k in features:
            col = raw[k]
            if k in CAT:
                cats = sorted(col.astype(str).unique())
                if k == 'MPCE_quintile_label':
                    cats = [c for c in ['Lowest', 'Lower middle', 'Middle', 'Upper middle', 'Highest'] if c in cats] + [c for c in cats if c not in ['Lowest', 'Lower middle', 'Middle', 'Upper middle', 'Highest']]
                codes = pd.Categorical(col.astype(str), categories=cats).codes.astype(float)
                v = codes / max(codes.max(), 1)
            else:
                x = pd.to_numeric(col, errors='coerce').to_numpy(float)
                lo, hi = np.nanpercentile(x, [1, 99]) if np.isfinite(x).any() else (0, 1)
                v = np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros(len(x))
                v = np.where(np.isfinite(v), v, 0.5)
            fvals[k] = v
        july_shap(o, mat, fvals, imp, out / f'fig4_shap_{o}.png')
        for axis in axis_names:
            levels = d[axis].to_numpy()[te]
            vals = [score_metrics(y[te][levels == q['level']], p[levels == q['level']], w[te][levels == q['level']])['auroc'] for q in support(y[te], w[te], levels, h[te]) if q['stable']]
            extra.append((o, axis, max(vals) - min(vals)))
    a = axs[oi]
    a.plot([0, 1], [0, 1], '--', color='#a3a9b0', lw=1)
    a.set(xlabel='False-positive rate', ylabel='True-positive rate', title=onames[o], xlim=(0, 1), ylim=(0, 1.01))
    a.legend(loc='lower right', fontsize=8, title='AUROC (95% CI)', title_fontsize=8)
    tidy(a)
    print(f'{o}: ROC metrics reproduced for all candidate families; TreeSHAP additivity verified', flush=True)
save(roc, 'fig1_roc')
import matplotlib.image as mpimg
comp, cax = plt.subplots(2, 1, figsize=(13.8, 11.4), constrained_layout=True)
for ax_, o_, t_ in zip(cax, ['outpatient', 'hospitalization'], ['Any outpatient care', 'Any hospitalization']):
    ax_.imshow(mpimg.imread(out / f'fig4_shap_{o_}.png'))
    ax_.axis('off')
    ax_.set_title(t_, loc='left', fontweight='bold', fontsize=12, pad=6)
save(comp, 'fig4_shap')
pd.DataFrame(shap_rows, columns=['outcome', 'predictor', 'weighted_mean_abs_shap']).to_csv(out / 'baseline_shap_summary.csv', index=False)
ag = pd.DataFrame(extra, columns=['outcome', 'axis', 'auroc_gap'])
ag.to_csv(out / 'baseline_auroc_gaps.csv', index=False)
for i, (o, ax) in enumerate(zip(onames, hs)):
    y = fair[(fair.outcome == o) & (fair.family == selection[o]) & (fair.method == 'baseline') & (fair.policy == 'operating')]
    y = y.pivot(index='axis', columns='metric', values='estimate').join(ag[ag.outcome == o].set_index('axis').auroc_gap)
    v = y.loc[list(axis_names), ['auroc_gap', 'selection_gap', 'eo_gap', 'fpr_gap']].to_numpy()
    pix = ax.imshow(v, cmap='YlOrRd', vmin=0, vmax=0.45, aspect='auto')
    ax.set_yticks(range(4), list(axis_names.values()))
    ax.set_xticks(range(4), ['AUROC gap', 'Demographic parity gap', 'Equalized odds gap', 'FPR gap'], rotation=30, ha='right', rotation_mode='anchor')
    for k in range(1, 4):
        ax.axvline(k - 0.5, color='white', lw=1.2)
        ax.axhline(k - 0.5, color='white', lw=1.2)
    ax.set_title(onames[o], weight='bold')
    ax.tick_params(length=0)
    for x in range(4):
        for yy in range(4):
            ax.text(x, yy, f'{v[yy, x]:.3f}', ha='center', va='center', color='white' if v[yy, x] > 0.265 else '#262322')
heat.colorbar(pix, ax=list(hs), label='Maximum between-group difference', shrink=0.9)
save(heat, 'fig2_heatmap')
methods = {'group': 'GBal', 'cell': 'CBal', 'rw': 'RW', 'loss_reweight': 'LossRW', 'direct_exclusion': 'Direct', 'proxy_exclusion': 'Proxy', 'dp': 'DP', 'tpr': 'TPR', 'eo': 'EOdet', 'randomized_eo': 'EOrand', 'weighted_eo_reduction_0.02': 'C02', 'weighted_eo_reduction_0.05': 'C05'}
stage_spec = {'Pre-processing': ('#3675cd', 's'), 'In-processing': ('#df674c', 'o'), 'Post-processing': ('#289565', '^')}
stage_by = {m: list(stage_spec)[0 if i < 6 else 2 if i < 10 else 1] for i, m in enumerate(methods)}
for common, filename in [(False, 'fig3_tradeoff'), (True, 'supp_logistic')]:
    fig, axs = plt.subplots(4, 2, figsize=(13.6, 19.6), layout='constrained')
    for i, (axis, al) in enumerate(axis_names.items()):
        for j, (o, title) in enumerate(onames.items()):
            ax = axs[i, j]
            fam = 'logistic' if common else selection[o]

            def subset(df):
                return df[(df.outcome == o) & (df.axis == axis) & (df.family == fam) & (df.policy == 'operating')]
            f = subset(fair).query("metric == 'eo_gap'").rename(columns={'estimate': 'eo_gap'})
            p = f[['method', 'eo_gap']].merge(subset(dec)[['method', 'balanced_accuracy']], on='method')
            p = p[p.method.isin(['baseline', *methods]) & ~p.method.str.startswith('weighted_eo_reduction')].dropna()
            cdir = RUNS / ('exp_b_constrained_balanced' if fam == 'logistic' else 'exp_b_constrained_balanced_selected')
            cp = pd.read_csv(cdir / 'constrained_paired.csv')
            cp = cp[(cp.outcome == o) & (cp.axis == axis) & cp.method.str.endswith('_balanced')]
            cp = cp.assign(method=cp.method.map({'C02_balanced': 'weighted_eo_reduction_0.02', 'C05_balanced': 'weighted_eo_reduction_0.05'}))[['method', 'eo_gap', 'balanced_accuracy']]
            p = pd.concat([p, cp], ignore_index=True)
            rr = subset(ref).pivot(index='method', columns='metric', values='estimate').sort_values('eo_gap')
            xx, yy = (p.eo_gap.to_numpy(), p.balanced_accuracy.to_numpy())
            frontier = np.array([not np.any((xx <= x) & (yy >= y) & ((xx < x) | (yy > y))) for x, y in zip(xx, yy)])
            p.assign(non_dominated=frontier, outcome=o, axis=axis, family=fam).to_csv(out / f'{filename}_points_{o}_{axis}.csv', index=False)
            bx, by = p.loc[p.method == 'baseline', ['eo_gap', 'balanced_accuracy']].iloc[0]
            x0 = max(0, min(xx.min(), rr.eo_gap.min()) - 0.025)
            x1 = max(xx.max(), rr.eo_gap.max()) + 0.035
            y0 = min(yy.min(), rr.balanced_accuracy.min()) - 0.016
            y1 = max(yy.max(), rr.balanced_accuracy.max()) + 0.03
            for xl, xr, yl, yr, c in ((x0, bx, by, y1, '#e6f5ec'), (x0, bx, y0, by, '#fbf4da'), (bx, x1, y0, by, '#fcebea'), (bx, x1, by, y1, '#f3f5fa')):
                ax.fill_between([xl, xr], yl, yr, color=c, lw=0, zorder=0)
            ax.axhline(by, color='#8e969e', lw=0.75)
            ax.axvline(bx, color='#8e969e', lw=0.75)
            ax.plot(rr.eo_gap, rr.balanced_accuracy, '--', color='#738093', lw=1.35)
            ax.scatter(xx[frontier], yy[frontier], facecolors='none', edgecolors='#3a4756', s=150, lw=1, zorder=4)
            for st, (c, m) in stage_spec.items():
                q = p[p.method.map(stage_by) == st]
                ax.scatter(q.eo_gap, q.balanced_accuracy, marker=m, color=c, s=70, edgecolors='white', lw=0.6, zorder=5)
            ax.scatter([bx], [by], marker='D', color='#273746', s=85, edgecolors='white', lw=0.6, zorder=6)
            placed = []
            sx, sy = (x1 - x0, y1 - y0)
            offs = [(6, 6), (6, -9), (-6, 6), (-6, -9), (0, 11), (0, -12), (9, 0), (-9, 0), (8, 16), (-8, 16), (8, -18), (-8, -18), (0, 22), (0, -24)]
            q = p[p.method != 'baseline'].sort_values(['eo_gap'])
            for _, r in q.iterrows():
                best = None
                for dx, dy in offs:
                    tx, ty = (r.eo_gap + dx / 420 * sx * 1.9, r.balanced_accuracy + dy / 400 * sy * 1.9)
                    cost = 3 * sum((1 for ax_, ay_ in placed if abs(ax_ - tx) < 0.11 * sx and abs(ay_ - ty) < 0.055 * sy)) + 0.02 * (abs(dx) + abs(dy)) / 10
                    cost += 100 * (ty > y1 - 0.045 * sy or ty < y0 + 0.03 * sy or (tx > x1 - 0.07 * sx and dx >= 0) or (tx < x0 + 0.07 * sx and dx <= 0))
                    cost += 2 * sum((1 for xx_, yy_ in zip(xx, yy) if abs(xx_ - tx) < 0.04 * sx and abs(yy_ - ty) < 0.022 * sy))
                    if best is None or cost < best[0]:
                        best = (cost, dx, dy, tx, ty)
                _, dx, dy, tx, ty = best
                placed.append((tx, ty))
                ax.annotate(methods[r.method], (r.eo_gap, r.balanced_accuracy), xytext=(dx, dy), textcoords='offset points', ha='left' if dx > 0 else 'right' if dx < 0 else 'center', va='center', fontsize=10, color='#262f38', zorder=8, bbox={'fc': 'white', 'ec': 'none', 'pad': 0.5, 'alpha': 0.7})
            ax.set(xlim=(x0, x1), ylim=(y0, y1))
            ax.set_title(f'{al} | {title}', fontsize=13)
            ax.tick_params(labelsize=11)
            if j == 0:
                ax.set_ylabel('Balanced accuracy', fontsize=12)
            if i == 3:
                ax.set_xlabel('Equalized-odds gap', fontsize=12)
            tidy(ax)
    handles = [Line2D([], [], ls='', marker=m, color=c, label=k, ms=7) for k, (c, m) in stage_spec.items()]
    handles.extend([Line2D([], [], ls='', marker='D', color='#273746', label='Baseline', ms=6), Line2D([], [], ls='', marker='o', mfc='none', color='#3a4756', label='Non-dominated', ms=7), Line2D([], [], ls='--', color='#738093', label='Random-decision reference')])
    fig.legend(handles=handles, loc='outside lower center', ncols=3, frameon=False, fontsize=12)
    save(fig, filename)
fig, axs = plt.subplots(2, 2, figsize=(10.4, 5.7), layout='constrained')
for i, (o, axis, method) in enumerate([('outpatient', 'region', 'eo'), ('hospitalization', 'MPCE_quintile_label', 'rw')]):
    for j, (metric, tag, color) in enumerate([('tpr', 'Sensitivity', '#3675cd'), ('fpr', 'False-positive rate', '#c85445')]):
        ax = axs[i, j]
        ga = group[(group.outcome == o) & (group.axis == axis) & (group.family == selection[o]) & (group.method == method) & (group.policy == 'operating') & (group.metric == metric) & (group.level != 'Overall')].dropna(subset=['delta_estimate'])
        ga = ga.sort_values('level')
        yy = np.arange(len(ga))
        ax.axvline(0, ls='--', lw=1, color='#798694')
        ax.hlines(yy, ga.delta_ci_low, ga.delta_ci_high, color=color, lw=1.5)
        ax.scatter(ga.delta_estimate, yy, c=color, s=42, zorder=3)
        ax.set_yticks(yy, ga.level)
        ax.set(xlabel='Change relative to baseline', title=f'{onames[o]}: {tag.lower()}')
        tidy(ax)
save(fig, 'supp_error_rates')
