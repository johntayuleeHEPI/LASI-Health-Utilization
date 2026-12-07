import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def main(root):
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['bootstrap'] >= 0
    splits = pd.read_csv(root / 'splits.csv')
    assert set(splits.groupby('outcome').n.apply(lambda n: n.iloc[:3].sum())) == {64018}
    assert set(splits.loc[splits.partition == 'evaluation'].n).issubset(range(11500, 14001))
    search = pd.read_csv(root / 'cv_search.csv')
    for _, g in search.groupby('outcome'):
        assert g.loc[g.selected_family, 'mean_cv_auroc'].max() == g.mean_cv_auroc.max()
    f = pd.read_csv(root / 'fairness.csv')
    assert f.valid_replicates.between(0, manifest['bootstrap']).all()
    z = f.pivot(index=['outcome', 'family', 'axis', 'method', 'policy'], columns='metric', values='estimate')
    np.testing.assert_allclose(z.eo_gap, np.maximum(z.tpr_gap, z.fpr_gap))
    baselines = f[f.method == 'baseline']
    for k in ('delta_estimate', 'delta_ci_low', 'delta_ci_high'):
        assert baselines[k].dropna().abs().max() == 0.0
    ref = pd.read_csv(root / 'random_reference.csv')
    end = ref[ref.method == 'null_100']
    np.testing.assert_allclose(end.loc[end.metric == 'balanced_accuracy', 'estimate'], 0.5, atol=1e-10)
    np.testing.assert_allclose(end.loc[end.metric == 'eo_gap', 'estimate'], 0.0, atol=1e-10)
    thresholds = pd.read_csv(root / 'thresholds.csv')
    keys = ['outcome', 'family', 'axis', 'method', 'level', 'policy']
    np.testing.assert_allclose(thresholds.groupby(keys).probability.sum(), 1.0)
    c = pd.read_csv(root / 'benchmark.csv')
    assert c[c.metric.isin(['auroc', 'average_precision', 'brier'])].estimate.between(0, 1).all()
    if (root / 'constrained_mixtures.csv').stat().st_size > 4:
        c = pd.read_csv(root / 'constrained_mixtures.csv')
        np.testing.assert_allclose(c.groupby(['outcome', 'family', 'axis', 'method']).probability.sum(), 1.0)
        limit = c.method.str.rsplit('_', n=1).str[-1].astype(float)
        assert (c.validation_max_moment <= limit + 1e-08).all()
    print('Checked sample reconciliation, development selection, paired deltas, EO definition, null endpoints and mixture feasibility.')
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    main(p.parse_args().root)
