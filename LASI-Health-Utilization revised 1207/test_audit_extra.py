import sys, pathlib, itertools, unittest
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
pass
sys.path.insert(0, str(HERE))
import run_revision as rr
from core import rates, paired_decisions, randomized_eo
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
import exp_b_constrained_balanced as eb

class Extra(unittest.TestCase):

    def test_reweighing_factors_by_hand(self):
        y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        g = np.array(['a', 'a', 'a', 'a', 'b', 'b', 'b', 'b'])
        w = np.array([1, 2, 1, 1, 3, 1, 1, 2], float)
        W = w.sum()
        f = rr.weight_factor(y, g, w, 'rw')
        for lev in 'ab':
            for c in (0, 1):
                m = (g == lev) & (y == c)
                expected = w[g == lev].sum() / W * (w[y == c].sum() / W) / (w[m].sum() / W)
                np.testing.assert_allclose(f[m], expected)
        fg = rr.weight_factor(y, g, w, 'group')
        np.testing.assert_allclose(fg[g == 'a'], W / w[g == 'a'].sum())
        fc = rr.weight_factor(y, g, w, 'cell')
        m = (g == 'b') & (y == 1)
        np.testing.assert_allclose(fc[m], W / w[m].sum())
        ww = w * f
        p_a = np.average(y[g == 'a'], weights=ww[g == 'a'])
        p_b = np.average(y[g == 'b'], weights=ww[g == 'b'])
        self.assertAlmostEqual(p_a, p_b)

    def test_random_reference_is_linear(self):
        rng = np.random.default_rng(1)
        n = 400
        y = rng.integers(0, 2, n)
        g = np.repeat(['a', 'b'], n // 2)
        h = np.arange(n)
        z0 = (rng.random(n) < np.where(g == 'a', 0.7, 0.4)).astype(float)
        s = 0.5
        pols = [z0] + [(1 - k) * z0 + k * s for k in (0.25, 0.5, 1.0)]
        st = paired_decisions(y, np.ones(n), g, h, pols, ['a', 'b'], 5, 1)
        e, b = (st['eo_gap'][0], st['balanced_accuracy'][0, 0])
        for j, k in enumerate((0.25, 0.5, 1.0), start=1):
            self.assertAlmostEqual(e[j], (1 - k) * e[0])
            self.assertAlmostEqual(b[j], 0.5 + (b[0] - 0.5) * (1 - k))

    def test_threshold_rule_keeps_scores(self):
        rng = np.random.default_rng(2)
        p = rng.random(200)
        y = (rng.random(200) < p).astype(int)
        g = np.repeat(['a', 'b'], 100)
        from sklearn.metrics import roc_auc_score
        before = roc_auc_score(y, p)
        dec = np.where(g == 'a', p >= 0.3, p >= 0.6)
        self.assertEqual(roc_auc_score(y, p), before)
        self.assertNotEqual(rates(y, dec.astype(float), np.ones(200))['selection'], rates(y, (p >= 0.5).astype(float), np.ones(200))['selection'])

    def test_eo_moment_equals_group_rate_difference(self):
        rng = np.random.default_rng(3)
        n = 300
        y = rng.integers(0, 2, n)
        g = rng.choice(['a', 'b', 'c'], n)
        w = rng.random(n) + 0.5
        dec = rng.integers(0, 2, n).astype(float)
        for a, b in itertools.combinations('abc', 2):
            for c in (0, 1):
                ma, mb = ((g == a) & (y == c), (g == b) & (y == c))
                row = w * ma / w[ma].sum() - w * mb / w[mb].sum()
                ra = rates(y[g == a], dec[g == a], w[g == a])
                rb = rates(y[g == b], dec[g == b], w[g == b])
                key = 'tpr' if c == 1 else 'fpr'
                self.assertAlmostEqual(row @ dec, ra[key] - rb[key])

    def _toy(self, prevalence):
        rng = np.random.default_rng(4)
        n = 3000
        g = rng.choice(['a', 'b'], n)
        x = np.column_stack([rng.normal(size=n), (g == 'a').astype(float)])
        logit = -np.log(1 / prevalence - 1) + 1.2 * x[:, 0] + 0.8 * x[:, 1]
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        idx = np.arange(n)
        return (x, y, g, np.ones(n), idx[:1500], idx[1500:2200], idx[2200:])

    def test_constrained_learner(self):
        for prev in (0.07, 0.55):
            x, y, g, w, tr, va, te = self._toy(prev)

            def fit_cost(label, cost):
                m = DummyClassifier(strategy='constant', constant=label[0]) if np.all(label == label[0]) else LogisticRegression(C=1.0)
                return m.fit(x[tr], label, sample_weight=cost / cost.mean())
            pol_b, mix_b = eb.constrained(x, y, w, tr, va, te, (g[tr], g[va]), ['a', 'b'], fit_cost, True)
            pol_a, _ = eb.constrained(x, y, w, tr, va, te, (g[tr], g[va]), ['a', 'b'], fit_cost, False)
            for name, p in pol_b.items():
                tol = 0.02 if 'C02' in name else 0.05
                self.assertLessEqual(max((r['validation_max_moment'] for r in mix_b if r['method'] == name)), tol + 1e-09)
                r = rates(y[te], p, w[te])
                self.assertGreater(r['balanced_accuracy'], 0.5)
                self.assertTrue(0.02 < r['selection'] < 0.98)
            if prev < 0.1:
                self.assertTrue(all((rates(y[te], p, w[te])['selection'] < 0.02 for p in pol_a.values())))
if __name__ == '__main__':
    unittest.main()
