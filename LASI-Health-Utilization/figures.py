import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
HERE = pathlib.Path(__file__).resolve()
RUNS = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
P, X = (RUNS / 'primary', RUNS / 'extra' / 'analysis_additions')
SH = RUNS / 'extra' / 'SHAP_mpce_complete' / 'shap_aggregate.csv'
POINTS = OUT
W = 7.5
INK, MUTED, REF, GRID = ('#000000', '#555555', '#8a8a8a', '#e3e3e3')
C = ['#2F5D8A', '#D0893A', '#3E8E7E', '#8A6BB0', '#7f7f7f', '#A8505F']
AX = {'caste': ('Caste', C[0], 'o'), 'MPCE_quintile_label': ('MPCE quintile', C[1], 's'), 'region': ('Region', C[2], '^'), 'residence': ('Residence', C[3], 'D')}
MK = ['o', 's', '^', 'D', 'v', 'P']
OUTC = {'outpatient': 'Outpatient care', 'hospitalization': 'Hospitalization'}
RES = {'0.0': 'Urban', '1.0': 'Rural', '0': 'Urban', '1': 'Rural'}
MPCE_ORDER = ['Lowest', 'Lower middle', 'Middle', 'Upper middle', 'Highest']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.titlesize': 9.5, 'axes.labelsize': 9.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'axes.titleweight': 'normal', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK, 'axes.linewidth': 0.7, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'legend.frameon': False})
SEL = pd.read_csv(P / 'benchmark.csv').query('selected').set_index('outcome').family.to_dict()

def sel(df):
    return df[df.family == df.outcome.map(SEL)]

def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.5)

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.06)
    plt.close(fig)

def lev(x):
    return RES.get(str(x), str(x))
fig, (a, b) = plt.subplots(2, 1, figsize=(W, 9.6), gridspec_kw={'height_ratios': [1, 1.08], 'hspace': 0.06})
for ax in (a, b):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

def box(ax, x, y, w, h, text, weight='normal', fs=9.3, ls='-'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc='white', ec=INK, lw=0.8, ls=ls))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, weight=weight, color=INK, linespacing=1.25)

def arrow(ax, x0, y0, x1, y1, ls='-', rad=0):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, ls=ls, shrinkA=1, shrinkB=1, mutation_scale=10, connectionstyle=f'arc3,rad={rad}'))
a.text(0, 9.95, 'A  Participant flow', fontsize=10.5, weight='bold', va='top')
mx, bw, bh = (3.0, 5.0, 1.2)
steps = [8.85, 6.55, 4.25, 1.95]
texts = ['LASI Wave 1 individual respondents\nn = 72,262', 'Aged 45 years or older\nn = 65,575', 'Answered the interview themselves\nn = 64,867', 'Analytic cohort\nn = 64,018']
for k, (y, t) in enumerate(zip(steps, texts)):
    box(a, mx, y, bw, bh, t, weight='bold' if k == 3 else 'normal')
for y0, y1 in zip(steps[:-1], steps[1:]):
    arrow(a, mx, y0 - bh / 2, mx, y1 + bh / 2)
for y0, y1, t in zip(steps[:-1], steps[1:], ['Spouses younger than 45 years\nn = 6,687', 'Proxy interview (n = 694) or\nproxy status missing (n = 14)', 'Missing outpatient or\nhospitalization count\nn = 849']):
    ym = (y0 + y1) / 2
    box(a, 7.95, ym, 3.7, 1.35, t, fs=8.8)
    arrow(a, mx, ym, 6.1, ym)
a.text(mx, 0.9, 'Partitions (households kept within one partition): training n = 38,426;\nvalidation n = 12,689; evaluation n = 12,903', ha='center', va='top', fontsize=8.5, color=INK, linespacing=1.35)
b.text(0, 9.95, 'B  What the outcome label records', fontsize=10.5, weight='bold', va='top')
box(b, 2.0, 8.75, 3.3, 0.9, 'Underlying health need')
box(b, 7.4, 8.75, 4.4, 0.9, 'Access: caste, consumption,\nregion, residence, cost', fs=8.8)
box(b, 2.9, 6.85, 4.2, 0.95, 'Care received\n(12 months before interview)', fs=8.8)
box(b, 2.9, 4.95, 4.2, 0.95, 'Measurement: recall,\nprovider mix', fs=8.8)
box(b, 2.9, 3.05, 4.2, 0.85, 'Reported use (label)', weight='bold', fs=8.8)
box(b, 8.15, 5.6, 3.3, 1.35, 'Predictors measured at\ninterview (diagnoses\ndepend on prior care)', fs=8.8)
box(b, 8.15, 3.05, 3.3, 0.85, 'Model score and threshold', fs=8.8)
box(b, 5.5, 1.1, 7.6, 1.0, 'Hypothetical record-review flag, audited against\nthe reported label, not against need', fs=8.8)
arrow(b, 2.0, 8.3, 2.5, 7.33)
arrow(b, 6.1, 8.3, 3.8, 7.33)
arrow(b, 3.6, 8.42, 6.55, 6.1, rad=-0.18)
arrow(b, 2.9, 6.37, 2.9, 5.43)
arrow(b, 2.9, 4.47, 2.9, 3.48)
arrow(b, 8.15, 8.3, 8.15, 6.28, ls='--')
arrow(b, 5.0, 6.7, 6.5, 6.0, ls='--')
arrow(b, 8.15, 4.92, 8.15, 3.48)
arrow(b, 8.15, 2.62, 7.3, 1.62)
arrow(b, 2.9, 2.62, 3.7, 1.62)
b.text(0.2, 0.1, 'Dashed arrows: access and care in the same wave can shape the predictors.', fontsize=8.3, color=INK)
save(fig, 'supp_cohort_diagram')
rel = sel(pd.read_csv(X / 'reliability.csv'))
rel = rel[rel.n >= 10]
rowsx = [('overall', 'Overall')] + [(k, v[0]) for k, v in AX.items()]
fig = plt.figure(figsize=(W, 9.6), layout='constrained')
gs = fig.add_gridspec(5, 3, width_ratios=[1, 1, 0.55])
for i, (a_, an) in enumerate(rowsx):
    order = sorted(rel[rel.axis == a_].level.unique(), key=lambda l: MPCE_ORDER.index(l) if l in MPCE_ORDER else str(lev(l)))
    if a_ == 'residence':
        order = sorted(order, key=lambda l: lev(l) != 'Urban')
    handles = []
    for j, (o, on) in enumerate(OUTC.items()):
        ax = fig.add_subplot(gs[i, j])
        lim = 1.0 if o == 'outpatient' else 0.65
        z = rel[(rel.outcome == o) & (rel.axis == a_)]
        ax.plot([0, lim], [0, lim], ls='--', color=REF, lw=0.8)
        for k, l in enumerate(order):
            q = z[z.level == l].sort_values('predicted')
            col, mk = (INK, 'o') if a_ == 'overall' else (C[k], MK[k])
            if len(q):
                ax.plot(q.predicted, q.observed, marker=mk, ms=3, lw=1, color=col)
            if j == 0:
                handles.append(Line2D([], [], color=col, marker=mk, ms=3, lw=1, label=lev(l)))
        ax.set(xlim=(0, lim), ylim=(0, lim))
        ax.set_xticks(np.arange(0, lim + 1e-09, 0.2 if o == 'outpatient' else 0.1))
        if i == 0:
            ax.set_title(on)
        if j == 0:
            ax.set_ylabel(f'{an}\nObserved rate')
        if i == 4:
            ax.set_xlabel('Predicted probability')
        tidy(ax)
    lg = fig.add_subplot(gs[i, 2])
    lg.axis('off')
    if a_ != 'overall':
        lg.legend(handles=handles, loc='center left', fontsize=8.2, handlelength=1.6, labelspacing=0.35)
save(fig, 'supp_calibration')
sw = sel(pd.read_csv(P / 'baseline_threshold_sweep.csv'))
thr = sel(pd.read_csv(P / 'thresholds.csv'))
fig, A = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True, layout='constrained')
for ax, (o, on) in zip(A, OUTC.items()):
    for a_, (an, c, m) in AX.items():
        q = sw[(sw.outcome == o) & (sw.axis == a_)].sort_values('cutoff')
        ax.plot(q.cutoff, q.eo_gap, color=c, lw=1.2, marker=m, ms=3, markevery=4, label=an)
    t = thr[(thr.outcome == o) & (thr.method == 'baseline') & (thr.policy == 'operating')].cutoff.iloc[0]
    ax.axvline(t, ls='--', color=MUTED, lw=0.8)
    ax.text(t + 0.02, 0.445, f'Youden threshold\n{t:.3f}', fontsize=8, color=MUTED, va='top')
    ax.set(xlim=(0, 1), ylim=(0, 0.46), title=on, xlabel='Probability threshold')
    tidy(ax)
A[0].set_ylabel('Equalized-odds gap')
A[1].legend(loc='upper right')
save(fig, 'supp_threshold_sweep')
gr = pd.read_csv(P / 'group_rates.csv')
fig, A = plt.subplots(2, 2, figsize=(W, 5.0), layout='constrained')
for i, (o, axis, method, ttl, order) in enumerate([('outpatient', 'region', 'eo', 'Outpatient care, region-targeted EOdet', ['Central', 'East', 'North', 'Northeast', 'South', 'West']), ('hospitalization', 'MPCE_quintile_label', 'rw', 'Hospitalization, MPCE-targeted RW', MPCE_ORDER)]):
    for j, (metric, tag) in enumerate([('tpr', 'Sensitivity'), ('fpr', 'False-positive rate')]):
        ax = A[i, j]
        g = gr[(gr.outcome == o) & (gr.axis == axis) & (gr.family == SEL[o]) & (gr.method == method) & (gr.policy == 'operating') & (gr.metric == metric)].set_index('level').reindex(order)
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color=REF, lw=0.8, ls='--')
        ax.hlines(y, g.delta_ci_low, g.delta_ci_high, color=C[0], lw=1.6)
        ax.scatter(g.delta_estimate, y, color=C[0], s=22, zorder=3, edgecolor='white', lw=0.5)
        ax.set_yticks(y, order)
        ax.set_title(f'{tag}: {ttl}', fontsize=8.6, loc='left')
        if i == 1:
            ax.set_xlabel('Change from baseline (95% CI)')
        tidy(ax)
save(fig, 'supp_error_rates')

def place_labels(fig, items, xcol, ycol, names, fs):
    pt = fig.dpi / 72
    ang = np.deg2rad(np.arange(0, 360, 22.5))
    cands = [(r * np.cos(t), r * np.sin(t)) for r in (6, 10, 14, 19, 26, 33) for t in ang]
    for ax, p in items:
        tr = ax.transData
        bb = ax.get_window_extent()
        pts = tr.transform(p[[xcol, ycol]].to_numpy())
        boxes = []
        for idx in p.index[p.method != 'baseline']:
            lab = names[p.loc[idx, 'method']]
            x, y = tr.transform((p.loc[idx, xcol], p.loc[idx, ycol]))
            w, h = (len(lab) * fs * 0.6 * pt, fs * 1.2 * pt)
            best = None
            for dx, dy in cands:
                cx, cy = (x + dx * pt, y + dy * pt)
                x0 = cx if dx > 1 else cx - w if dx < -1 else cx - w / 2
                r = (x0, cy - h / 2, x0 + w, cy + h / 2)
                cost = 0.0
                for q in boxes:
                    cost += 10 * max(0, min(r[2], q[2]) - max(r[0], q[0])) * max(0, min(r[3], q[3]) - max(r[1], q[1]))
                for px, py in pts:
                    cost += 6 * max(0, min(r[2], px + 4 * pt) - max(r[0], px - 4 * pt)) * max(0, min(r[3], py + 4 * pt) - max(r[1], py - 4 * pt))
                if r[0] < bb.x0 + 2 or r[2] > bb.x1 - 2 or r[1] < bb.y0 + 2 or (r[3] > bb.y1 - 2):
                    cost += 10000000.0
                cost += (dx * dx + dy * dy) ** 0.5 * pt * 8
                if best is None or cost < best[0]:
                    best = (cost, dx, dy, r)
            _, dx, dy, r = best
            boxes.append(r)
            far = (dx * dx + dy * dy) ** 0.5 > 12
            ax.annotate(lab, (p.loc[idx, xcol], p.loc[idx, ycol]), xytext=(dx, dy), textcoords='offset points', ha='left' if dx > 1 else 'right' if dx < -1 else 'center', va='center', fontsize=fs, color=INK, zorder=8, arrowprops=dict(arrowstyle='-', color=REF, lw=0.5, shrinkA=0, shrinkB=3) if far else None)
METHODS = {'group': 'GBal', 'cell': 'CBal', 'rw': 'RW', 'loss_reweight': 'LossRW', 'direct_exclusion': 'Direct', 'proxy_exclusion': 'Proxy', 'dp': 'DP', 'tpr': 'TPR', 'eo': 'EOdet', 'randomized_eo': 'EOrand', 'weighted_eo_reduction_0.02': 'C02', 'weighted_eo_reduction_0.05': 'C05'}
STAGE = {'Pre-processing': (C[0], 's'), 'In-processing': (C[1], 'o'), 'Post-processing': (C[2], '^')}
STAGE_BY = {m: list(STAGE)[0 if i < 6 else 2 if i < 10 else 1] for i, m in enumerate(METHODS)}
ref = pd.read_csv(P / 'random_reference.csv')

def tradeoff(prefix, name, family_of):
    fig, A = plt.subplots(4, 2, figsize=(W, 9.9), layout='constrained')
    items = []
    for i, (axis, (al, _, _)) in enumerate(AX.items()):
        for j, (o, on) in enumerate(OUTC.items()):
            ax = A[i, j]
            p = pd.read_csv(POINTS / f'{prefix}_points_{o}_{axis}.csv')
            fam = family_of(o)
            rr = ref[(ref.outcome == o) & (ref.axis == axis) & (ref.family == fam) & (ref.policy == 'operating')]
            rr = rr.pivot(index='method', columns='metric', values='estimate').sort_values('eo_gap')
            xx, yy = (p.eo_gap.to_numpy(), p.balanced_accuracy.to_numpy())
            front = p.non_dominated.to_numpy().astype(bool)
            bx, by = p.loc[p.method == 'baseline', ['eo_gap', 'balanced_accuracy']].iloc[0]
            x0 = max(0, min(xx.min(), rr.eo_gap.min()) - 0.025)
            x1 = max(xx.max(), rr.eo_gap.max()) + 0.035
            y0 = min(yy.min(), rr.balanced_accuracy.min()) - 0.016
            y1 = max(yy.max(), rr.balanced_accuracy.max()) + 0.03
            for xl, xr, yl, yr, c in ((x0, bx, by, y1, '#eef2ee'), (x0, bx, y0, by, '#f6f4ee'), (bx, x1, y0, by, '#f6eeee'), (bx, x1, by, y1, '#f4f4f4')):
                ax.fill_between([xl, xr], yl, yr, color=c, lw=0, zorder=0)
            ax.axhline(by, color=REF, lw=0.6)
            ax.axvline(bx, color=REF, lw=0.6)
            ax.plot(rr.eo_gap, rr.balanced_accuracy, '--', color=MUTED, lw=1)
            ax.scatter(xx[front], yy[front], facecolors='none', edgecolors=INK, s=70, lw=0.7, zorder=4)
            for st, (c, m) in STAGE.items():
                q = p[p.method.map(STAGE_BY) == st]
                ax.scatter(q.eo_gap, q.balanced_accuracy, marker=m, color=c, s=30, edgecolors='white', lw=0.4, zorder=5)
            ax.scatter([bx], [by], marker='D', color=INK, s=32, edgecolors='white', lw=0.4, zorder=6)
            ax.set(xlim=(x0, x1), ylim=(y0, y1))
            ax.set_title(f'{al}, {on.lower()}', loc='left')
            if j == 0:
                ax.set_ylabel('Balanced accuracy')
            if i == 3:
                ax.set_xlabel('Equalized-odds gap')
            tidy(ax)
            items.append((ax, p))
    handles = [Line2D([], [], ls='', marker=m, color=c, label=k, ms=5) for k, (c, m) in STAGE.items()]
    handles += [Line2D([], [], ls='', marker='D', color=INK, label='Baseline', ms=4.5), Line2D([], [], ls='', marker='o', mfc='none', color=INK, label='Non-dominated', ms=6), Line2D([], [], ls='--', color=MUTED, label='Random-decision reference')]
    fig.legend(handles=handles, loc='outside lower center', ncols=3)
    fig.canvas.draw()
    fig.set_layout_engine('none')
    place_labels(fig, items, 'eo_gap', 'balanced_accuracy', METHODS, 7.3)
    save(fig, name)
tradeoff('fig3_tradeoff', 'fig3_tradeoff', lambda o: SEL[o])
tradeoff('supp_logistic', 'supp_logistic', lambda o: 'logistic')
rr = sel(pd.read_csv(X / 'score_randomization.csv'))
mm = sel(pd.read_csv(X / 'score_reference_methods.csv'))
fig, A = plt.subplots(4, 2, figsize=(W, 8.8), layout='constrained')
items = []
for i, (a_, (an, _, _)) in enumerate(AX.items()):
    for j, (o, on) in enumerate(OUTC.items()):
        ax = A[i, j]
        k = rr[(rr.axis == a_) & (rr.outcome == o)].groupby('dose')[['eo_gap', 'auroc']].mean()
        p = mm[(mm.axis == a_) & (mm.outcome == o)].reset_index(drop=True)
        bx, by = p.loc[p.method == 'baseline', ['eo_gap', 'auroc']].iloc[0]
        ax.plot(k.eo_gap, k.auroc, '--', color=MUTED, lw=1, marker='o', ms=3, mfc='white', mec=MUTED)
        q = p[p.method != 'baseline']
        ax.scatter(q.eo_gap, q.auroc, color=C[0], marker='s', s=24, edgecolor='white', lw=0.4, zorder=3)
        ax.scatter([bx], [by], color=INK, marker='D', s=26, zorder=4, edgecolor='white', lw=0.4)
        ax.set_title(f'{an}, {on.lower()}', loc='left')
        ax.set_ylim((0.49, 0.79) if o == 'outpatient' else (0.5, 0.72))
        if j == 0:
            ax.set_ylabel('AUROC')
        if i == 3:
            ax.set_xlabel('Equalized-odds gap')
        tidy(ax)
        items.append((ax, p))
fig.legend(handles=[Line2D([], [], ls='--', color=MUTED, marker='o', mfc='white', mec=MUTED, ms=3.5, label='Score permutation'), Line2D([], [], ls='', marker='s', color=C[0], ms=4.5, label='Pre-processing settings'), Line2D([], [], ls='', marker='D', color=INK, ms=4.5, label='Baseline')], loc='outside lower center', ncols=3)
fig.canvas.draw()
fig.set_layout_engine('none')
place_labels(fig, items, 'eo_gap', 'auroc', METHODS, 7)
save(fig, 'supp_score_reference')
sys.path.insert(0, str(HERE.parent))
from feature_dictionary import DIC
NAMES = {'MPCE_quintile_label': 'MPCE quintile', 'selfrated': 'Self-rated health', 'working_status': 'Working status', 'vision_self': 'Self-reported vision', 'angina pectoris': 'Angina', 'cesd2': 'Depressive symptoms\n(CES-D item 2)', 'salary_per_mon': 'Monthly earnings', 'hypertension_self': 'Reported hypertension'}
sh = pd.read_csv(SH)
top = sh.query("method == 'baseline' and subgroup == 'Overall'").nlargest(8, 'mean_absolute').feature.tolist()
fig, A = plt.subplots(1, 3, figsize=(W, 3.9), sharex=True, sharey=True, layout='constrained')
for ax, (g, gt) in zip(A, [('Overall', 'All participants'), ('Lowest', 'Lowest MPCE quintile'), ('Highest', 'Highest MPCE quintile')]):
    q = sh[sh.subgroup == g].pivot(index='feature', columns='method', values='mean_absolute').reindex(top)
    y = np.arange(len(top))[::-1]
    ax.barh(y + 0.19, q.baseline, 0.36, color=C[0], label='Baseline')
    ax.barh(y - 0.19, q.rw, 0.36, color='#b9c3cf', label='MPCE-targeted reweighing')
    for yy, v in zip(y, q.rw):
        if v < 1e-09:
            ax.text(0.004, yy - 0.19, '0', va='center', fontsize=7.5, color=MUTED)
    ax.set_yticks(y, [NAMES.get(f, DIC.get(f, (f,))[0]) for f in top])
    ax.set_xticks([0, 0.1, 0.2])
    ax.set_title(f'{gt}\n(n = {int(sh[sh.subgroup == g].n.iloc[0]):,})', loc='left')
    ax.set_xlabel('Mean |SHAP| (log-odds)')
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
fig.legend(*A[0].get_legend_handles_labels(), loc='outside upper center', ncols=2)
save(fig, 'supp_shap_mpce')
pa = sel(pd.read_csv(X / 'paired_ablation.csv'))
pa = pa[pa.cohort == 'complete']
blocks, ticks = (['D', 'D+S', 'full'], ['D', 'D+S', 'D+S+H'])
fig, A = plt.subplots(2, 4, figsize=(W, 4.6), layout='constrained')
for i, (o, on) in enumerate(OUTC.items()):
    for j, (metric, lbl, by_axis) in enumerate([('auroc', 'AUROC', False), ('average_precision', 'Average\nprecision', False), ('eo_gap', 'Equalized-odds\ngap', True), ('selection_gap', 'Selection-rate\ngap', True)]):
        ax = A[i, j]
        if by_axis:
            for a_, (an, c, m) in AX.items():
                q = pa[(pa.outcome == o) & (pa.axis == a_) & (pa.metric == metric)].set_index('method').reindex(blocks)
                ax.plot(ticks, q.estimate, color=c, marker=m, ms=4, lw=1.1, label=an)
            ax.set_ylim(0, 0.6)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
        else:
            q = pa[(pa.outcome == o) & (pa.axis == 'overall') & (pa.metric == metric)].set_index('method').reindex(blocks)
            ax.errorbar(ticks, q.estimate, yerr=[q.estimate - q.ci_low, q.ci_high - q.estimate], color=INK, marker='o', ms=4, lw=1.1, capsize=2.5)
        if i == 0:
            ax.set_title(lbl)
        if j == 0:
            ax.set_ylabel(on)
        ax.set_xlim(-0.35, 2.35)
        ax.tick_params(axis='x', labelsize=8)
        tidy(ax)
fig.legend(*A[0, 2].get_legend_handles_labels(), loc='outside lower center', ncols=4)
save(fig, 'supp_features')
print('figures written to', OUT)
