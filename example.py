"""A complete CPU example with random inputs. No downloads or biological data."""
import numpy as np
from scipy.stats import spearmanr

from gdpa.ridge import banded, ridge_predict, splits


def compare(z, s, y, folds):
    """Compare feature blocks on predefined outer folds, with tuning inside each split."""
    z, s, y, folds = map(np.asarray, (z, s, y, folds))
    if z.ndim != 2 or s.ndim != 2 or y.ndim != 1 or folds.shape != y.shape:
        raise ValueError("Expected 2D blocks and 1D targets and fold assignments")
    if not all(len(a) == len(y) and np.isfinite(a).all() for a in (z, s, y, folds)):
        raise ValueError("Provide matched, finite rows for one endpoint")
    if not np.issubdtype(folds.dtype, np.integer) or folds.min() < 0 or len(np.unique(folds)) < 3:
        raise ValueError("Use at least three development folds and exclude held-out panels")
    result = []
    for train, test in splits(np.arange(len(y)), folds):
        base, _ = ridge_predict(s, y, folds, train, test)
        shared, _ = banded(z, s, y, folds, train, test, ratios=(1.0,))
        joint, _ = banded(z, s, y, folds, train, test)
        rho = [spearmanr(y[test], p).statistic for p in (base, shared, joint)]
        if not np.isfinite(rho).all():
            raise ValueError("Rank correlation is undefined for a constant or singleton fold")
        result.append(rho)
    return np.asarray(result)


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    z = rng.normal(size=(100, 32))
    s = rng.normal(size=(100, 9))
    y = s[:, 0] + 0.35 * z[:, 0] + rng.normal(size=100)
    scores = compare(z, s, y, np.arange(100) % 5)
    print("Synthetic example | mean within-fold Spearman correlation")
    for label, rho in zip(("Structure", "Shared", "Banded"), scores.mean(0)):
        print(f"{label:10} {rho:.4f}")
    print(f"Banded minus structure: {(scores[:, 2]-scores[:, 0]).mean():+.4f}")
