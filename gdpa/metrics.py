"""Paired row bootstrap with midranks and percentile intervals."""
import numpy as np
from scipy.stats import rankdata


BOOTSTRAPS = 10_000


def estimate_spearman(draws):
    """draws axes are replicate, antibody and (label, predictions)."""
    ranked = rankdata(draws, method="average", axis=1)
    centered = ranked - ranked.mean(axis=1, keepdims=True)
    products = (centered[:, :, :1] * centered[:, :, 1:]).sum(axis=1)
    lengths = np.sqrt((centered ** 2).sum(axis=1))
    denominator = lengths[:, :1] * lengths[:, 1:]
    rho = np.full_like(products, np.nan)
    return np.divide(products, denominator, out=rho, where=denominator > 0)


def paired_bootstrap(values, rng):
    model_count = values.shape[1] - 1
    if len(values) < 3:
        return np.full(model_count, np.nan), np.full((BOOTSTRAPS, model_count), np.nan)
    observed = estimate_spearman(values[None, :, :])[0]
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    boot = np.concatenate([estimate_spearman(values[batch])
                           for batch in np.array_split(indices, 40)])
    return observed, boot


def interval(values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {"ci95_low": np.nan, "ci95_high": np.nan, "n_bootstrap_valid": 0}
    low, high = np.quantile(valid, (0.025, 0.975))
    return {"ci95_low": float(low), "ci95_high": float(high), "n_bootstrap_valid": int(len(valid))}
