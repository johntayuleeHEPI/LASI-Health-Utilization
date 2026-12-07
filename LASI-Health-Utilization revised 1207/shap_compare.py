import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
root, processed, source, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_revision import CAT, DEMO, SOCIAL, HEALTH, WEIGHT, prepare, fitted_matrix, model_matrix, scores, weight_factor
from core import partitions, score_metrics
out.mkdir(exist_ok=False)
primary = root / 'primary'
seed = json.loads((primary / 'manifest.json').read_text())['seed']
d = prepare(SimpleNamespace(processed=processed, source=source, design=None))
h, w = (d.hhid.to_numpy(), d[WEIGHT].to_numpy())
train, val, test = partitions(h, seed)
a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3).split(val, groups=h[val]))
folds = (val[a], val[b], test)
y = d.inpatient_care_num.gt(0).astype(int).to_numpy()
g = d.MPCE_quintile_label.to_numpy()
features = DEMO + SOCIAL + HEALTH
cat = [c for c in features if c in CAT]
num = [c for c in features if c not in CAT]
prep = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat)], sparse_threshold=1.0).fit(d[features].iloc[train])
X = prep.transform(d[features]).astype(np.float32)
assert (X != model_matrix(d[features], train)).nnz == 0
imp = prep.named_transformers_['num'].steps[0][1]
mapping = [c for c, s in zip(num, imp.statistics_) if not np.isnan(s)]
mapping += [num[j] for j in imp.indicator_.features_]
mapping += [c for c, levels in zip(cat, prep.named_transformers_['cat'].categories_) for _ in levels]
assert len(mapping) == X.shape[1]
cv = pd.read_csv(primary / 'cv_search.csv')
FAMILY = pd.read_csv(primary / 'benchmark.csv').query("outcome == 'hospitalization' and selected").family.iloc[0]
settings = cv.query("outcome == 'hospitalization' and family == @FAMILY").sort_values('mean_cv_auroc', ascending=False, kind='stable')
assert settings.selected_family.all()
params = ast.literal_eval(settings.params.iloc[0])
reported = pd.read_csv(primary / 'score_metrics.csv')
drivers = pd.read_csv(primary / 'gap_drivers.csv').query("outcome == 'hospitalization' and family == @FAMILY and axis == 'MPCE_quintile_label' and metric == 'tpr'")
levels = list(dict.fromkeys([v for row in drivers.set_index('method').loc[['baseline', 'rw']].itertuples() for v in (row.low, row.high)]))
labels = {'MPCE_quintile_label': 'MPCE quintile', 'grip': 'Grip strength', 'gender': 'Sex', 'chr_heart': 'Chronic heart disease', 'chr_lung': 'Chronic lung disease', 'bone_joint': 'Bone or joint condition', 'selfrated': 'Self-rated health', 'hypertension_self': 'Reported hypertension', 'bmi': 'Body mass index', 'adl': 'Activities of daily living', 'iadl': 'Instrumental activities of daily living', 'martial_status': 'Marital status', 'hhsize': 'Household size', 'hh_head_sex': 'Household head sex', 'public_HI': 'Public health insurance', 'private_HI': 'Private health insurance', 'vision_self': 'Self-reported vision'}
rows, checks = ([], [])
for method in ('baseline', 'rw'):
    weight = w[train].copy()
    if method == 'rw':
        weight *= weight_factor(y[train], g[train], weight, 'rw')
    fit = fitted_matrix(X, y, weight, train, FAMILY, params, seed)
    _, pred = scores(fit, X, y, w, folds)
    actual = score_metrics(y[test], pred, w[test])
    expected = reported[(reported.outcome == 'hospitalization') & (reported.family == FAMILY) & (reported.method == method) & (reported.axis == ('overall' if method == 'baseline' else 'MPCE_quintile_label'))].iloc[0]
    np.testing.assert_allclose(list(actual.values()), [expected[k] for k in actual], atol=1e-10, rtol=0)
    c, raw = tree_contrib(fit, X[test])
    np.testing.assert_allclose(c.sum(axis=1), raw, rtol=1e-05, atol=0.0001)
    checks.append(dict(method=method, max_additivity_error=float(abs(c.sum(axis=1) - raw).max()), **actual))
    for level in ['Overall', *levels]:
        mask = np.ones(len(test), bool) if level == 'Overall' else g[test] == level
        for feature in features:
            vec = c[:, :-1][:, np.asarray(mapping) == feature].sum(axis=1)[mask]
            rows.append(dict(method=method, subgroup=level, n=int(mask.sum()), feature=feature, label=labels.get(feature, feature.replace('_', ' ').capitalize()), mean_absolute=np.average(abs(vec), weights=w[test][mask]), mean_signed=np.average(vec, weights=w[test][mask]), mean_model_base=np.average(c[mask, -1], weights=w[test][mask])))
p = pd.DataFrame(rows)
p.to_csv(out / 'shap_aggregate.csv', index=False)
pd.DataFrame(checks).to_csv(out / 'shap_verification.csv', index=False)
top = p.query("method == 'baseline' and subgroup == 'Overall'").nlargest(8, 'mean_absolute').label.iloc[::-1].tolist()
fig, axs = plt.subplots(2, 3, figsize=(10, 6.7), sharex=True, layout='constrained')
for ax, group in zip(axs.flat, ['Overall', *levels]):
    z = p[p.subgroup == group].pivot(index='label', columns='method', values='mean_absolute').reindex(top)
    ix = np.arange(len(z))
    ax.barh(ix - 0.18, z.baseline, 0.32, color='.18', label='Baseline')
    ax.barh(ix + 0.18, z.rw, 0.32, color='.66', label='MPCE reweighing')
    ax.set_yticks(ix, top, fontsize=8)
    ax.set_title(group, fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
axs.flat[-1].axis('off')
axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(), loc='center', frameon=False)
fig.supxlabel('Weighted mean absolute grouped TreeSHAP (raw log-odds)', fontsize=10)
fig.savefig(out / 'supp_shap_mpce.png', dpi=260)
plt.close(fig)
print('Matched score metrics and TreeSHAP additivity for both fits.', flush=True)
