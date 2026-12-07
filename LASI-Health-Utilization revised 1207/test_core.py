import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from core import paired_decisions, partitions, randomized_eo, rates, score_draws, threshold
from audit_sources import caste_categories

class AuditTests(unittest.TestCase):

    def test_caste_codes_keep_recorded_answer_when_screen_missing(self):
        c = caste_categories(pd.Series([None, '3 No caste', None, '4 Do not know']), pd.Series(['2 Scheduled tribe', None, None, None]))
        self.assertEqual(c.tolist(), ['Scheduled tribe', 'No caste or tribe', 'Unknown or missing', 'Unknown or missing'])

    def setUp(self):
        self.y = np.tile([0, 1, 0, 1], 8)
        self.p = np.tile([0.1, 0.2, 0.2, 0.8, 0.7, 0.4, 0.1, 0.6], 4)
        self.w = np.arange(1, 33).astype(float)
        self.g = np.repeat(['a', 'b'], 16)
        self.h = np.repeat(np.arange(16), 2)

    def test_partitions_are_grouped(self):
        a, b, c = partitions(self.h, 2)
        self.assertEqual(len(set(np.r_[a, b, c])), len(self.h))
        self.assertFalse(set(self.h[a]) & set(self.h[b]))
        self.assertFalse(set(self.h[a]) & set(self.h[c]))
        self.assertFalse(set(self.h[b]) & set(self.h[c]))

    def test_weighted_scores_with_ties(self):
        out = score_draws(self.y, self.w, self.p, self.h, 20, 4)
        self.assertAlmostEqual(out['auroc'][0], roc_auc_score(self.y, self.p, sample_weight=self.w))
        self.assertAlmostEqual(out['average_precision'][0], average_precision_score(self.y, self.p, sample_weight=self.w))
        self.assertAlmostEqual(out['brier'][0], np.average((self.y - self.p) ** 2, weights=self.w))

    def test_identical_policy_has_zero_paired_change(self):
        x = (self.p >= 0.5).astype(float)
        out = paired_decisions(self.y, self.w, self.g, self.h, [x, x], ['a', 'b'], 40, 2)
        np.testing.assert_array_equal(out['eo_gap'][:, 0], out['eo_gap'][:, 1])
        self.assertAlmostEqual(out['tpr'][0, 0, 0], rates(self.y, x, self.w)['tpr'])

    def test_weighted_eo_matches_group_rates(self):
        fitted = randomized_eo(self.y, self.p, self.w, self.g, ['a', 'b'])
        obs = []
        for l in ('a', 'b'):
            m = self.g == l
            cut, pr = fitted[l]
            self.assertAlmostEqual(sum(pr), 1.0)
            r = rates(self.y[m], (self.p[m, None] >= cut) @ pr, self.w[m])
            obs.append([r['tpr'], r['fpr']])
        np.testing.assert_allclose(*obs, atol=1e-08)

    def test_youden_optimizes_validation(self):
        q = threshold(self.y, self.p, self.w)
        result = rates(self.y, self.p >= q, self.w)['balanced_accuracy']
        for c in np.r_[self.p, 1]:
            self.assertGreaterEqual(result + 1e-12, rates(self.y, self.p >= c, self.w)['balanced_accuracy'])
if __name__ == '__main__':
    unittest.main()
