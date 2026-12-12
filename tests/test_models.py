"""Numerical, split-integrity and paired-resampling checks with synthetic inputs."""
import unittest
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from example import compare
from gdpa import descriptors, metrics, ridge, adaptation


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.z = rng.normal(size=(60, 14))
        self.s = rng.normal(size=(60, 9))
        self.y = self.s[:, 0] + rng.normal(size=60)
        self.folds = np.arange(60) % 5
        self.train, self.test = next(ridge.splits(np.arange(60), self.folds))

    def test_dual_matches_primal(self):
        i, j = self.train, self.test
        z, zt = ridge.standard(self.z, i, j)
        s, st = ridge.standard(self.s, i, j)
        blocks = ridge.kernels(self.z, self.s, i, j)
        for q in (.1, 1., 10.):
            yhat, u, v = ridge.dual(blocks, self.y[i], 3., q)
            x = np.c_[z / np.sqrt(q), s]
            xt = np.c_[zt / np.sqrt(q), st]
            expected = Ridge(alpha=3., solver="cholesky").fit(x, self.y[i]).predict(xt)
            np.testing.assert_allclose(yhat, expected, atol=1e-10)
            np.testing.assert_allclose(yhat, self.y[i].mean() + u + v)

    def test_outer_labels_do_not_affect_selection_or_predictions(self):
        def run(y):
            args = (self.z, self.s, y, self.folds, self.train, self.test)
            p, diag = ridge.banded(*args)
            return np.r_[p, diag["lambda_s"], diag["ratio"],
                         next(ridge.pca_controls(*args))[1]]
        altered = self.y.copy()
        altered[self.test] += 2000
        np.testing.assert_array_equal(run(altered), run(self.y))

    def test_exclude_holdout(self):
        self.folds[0] = -1
        with self.assertRaises(ValueError):
            compare(self.z, self.s, self.y, self.folds)

    def test_bootstrap_keeps_rows_paired(self):
        y = np.repeat(np.arange(12), 2)
        p = self.y[:len(y)]
        observed, boot = metrics.paired_bootstrap(np.c_[y, p, p], np.random.default_rng(811))
        np.testing.assert_allclose(observed, spearmanr(y, p).statistic)
        result = metrics.interval(boot[:, 0] - boot[:, 1])
        self.assertEqual(result, dict(ci95_low=0., ci95_high=0., n_bootstrap_valid=10000))

    def test_structure_alignment_and_patch(self):
        a = self.s[:, :3]
        b = a[:, [2, 0, 1]] + 3.
        rotation, shift = descriptors.superposition(a, b)
        self.assertLess(descriptors.rmsd(a, b @ rotation + shift), 1e-10)
        self.assertEqual(descriptors.largest_patch([2, 4, 5], [[0,1], [0,1], [2]], [0,1,2]), 6.)

    def test_tiebreak_and_epoch_rounding(self):
        records = [dict(mae=1., epochs=k) for k in [2, 4, 5, 6]]
        self.assertEqual(adaptation.choose({(4, .001): records, (2, .0003): records}), ((2, .0003), 5))
        fit, val = adaptation.early_split(self.train, self.folds)
        self.assertFalse(set(self.folds[fit]) & set(self.folds[val]))
        self.assertFalse(set(self.test) & set(np.r_[fit, val]))
