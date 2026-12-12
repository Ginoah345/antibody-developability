"""Ridge baselines, fold-local PCA and two-block kernel ridge."""
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline


GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)


def ridge_predict(features, target, folds, training_rows, prediction_rows):
    is_sparse = sparse.issparse(features)
    regressor = make_pipeline(StandardScaler(with_mean=not is_sparse), Ridge(solver="lsqr"))
    groups = folds[training_rows]
    if len(np.unique(groups)) < 2:
        raise ValueError("Ridge tuning requires two or more training-side sequence folds")
    search = GridSearchCV(
        regressor, {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
        cv=PredefinedSplit(groups), scoring="neg_mean_absolute_error", n_jobs=1, error_score="raise",
    )
    search.fit(features[training_rows], target[training_rows])
    return search.predict(features[prediction_rows]), {"alpha": search.best_params_["ridge__alpha"]}


def splits(rows, fold):
    for k in np.unique(fold[rows]):
        val = fold[rows] == k
        yield rows[~val], rows[val]


def standard(x, tr, te):
    scaler = StandardScaler().fit(x[tr])
    return scaler.transform(x[tr]), scaler.transform(x[te])


def kernels(z, s, tr, te, permutation=None):
    a, b = standard(z.astype(float, copy=False), tr, te)
    c, d = standard(s, tr, te)
    if permutation is not None:
        c = np.random.default_rng(permutation).permutation(c, axis=0)
    return a @ a.T, b @ a.T, c @ c.T, d @ c.T


def dual(blocks, y, alpha, ratio):
    z, zt, s, st = blocks
    intercept = y.mean()
    coeff = solve(z / ratio + s + alpha * np.eye(len(y)), y - intercept, assume_a="pos")
    u = zt @ coeff / ratio
    v = st @ coeff
    return intercept + u + v, u, v


def banded(z, s, y, fold, tr, te, permutation=None, ratios=GRID):
    params = [(a, r) for a in GRID for r in ratios]
    losses = []
    for i, j in splits(tr, fold):
        blocks = kernels(z, s, i, j, permutation)
        losses.append([np.abs(dual(blocks, y[i], a, r)[0] - y[j]).mean() for a, r in params])
    mean = np.mean(losses, axis=0)
    a, r = params[np.argmin(mean)]
    blocks = kernels(z, s, tr, te, permutation)
    pred, u, v = dual(blocks, y[tr], a, r)
    diag = dict(
        lambda_s=a,
        lambda_z=a * r,
        ratio=r,
        inner_mae=mean.min(),
        alpha_edge=a in (GRID[0], GRID[-1]),
        ratio_edge=r in (GRID[0], GRID[-1]),
        z_sd=u.std(),
        s_sd=v.std(),
        corr=np.corrcoef(u, v)[0, 1] if u.std() * v.std() else np.nan,
    )
    for name, k, x in [("z", blocks[0], z), ("s", blocks[2], s)]:
        diag[name + "_trace"] = k.trace()
        diag[name + "_columns"] = x.shape[1]
        diag[name + "_effective_rank"] = k.trace() ** 2 / max(np.sum(k * k), 1e-30)
    return pred, diag


def pca_controls(z, s, y, fold, tr, te):
    # Compute principal axes once per split. No outer information enters inner folds.
    designs = []
    for i, j in [*splits(tr, fold), (tr, te)]:
        a, b = standard(z.astype(float), i, j)
        p = PCA(n_components=min(64, *a.shape), svd_solver="full").fit(a)
        rank = sum(p.singular_values_ > p.singular_values_[0] * max(a.shape) * np.finfo(float).eps)
        designs.append((i, j, p.transform(a), p.transform(b), *standard(s, i, j), rank))
    for d in (8, 16, 32, 64):
        if d > min(x[-1] for x in designs):
            continue
        for fusion in (False, True):
            losses = []
            for i, j, a, b, c, e, _ in designs:
                # Unit scale on retained scores, fit on training scores only.
                scaler = StandardScaler().fit(a[:, :d])
                x, w = scaler.transform(a[:, :d]), scaler.transform(b[:, :d])
                if fusion:
                    x, w = np.c_[x, c], np.c_[w, e]
                k = x @ x.T

                def predict(alpha):
                    return y[i].mean() + w @ x.T @ solve(
                        k + alpha * np.eye(len(i)), y[i] - y[i].mean(), assume_a="pos"
                    )

                if i is tr:
                    alpha = GRID[np.argmin(np.mean(losses, axis=0))]
                    yield "pca" + str(d) + ("_3d" if fusion else ""), predict(alpha), dict(alpha=alpha)
                else:
                    losses.append([np.abs(predict(a0) - y[j]).mean() for a0 in GRID])
