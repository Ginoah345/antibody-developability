"""Shared nested-CV estimators and permutation protocol. No data access at import."""
from pathlib import Path
import hashlib
import json
import os
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ALPHAS = (.01, .1, 1., 10., 100., 1000., 10000.)

def digest(p):
    with Path(p).open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def atomic(path, content):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(content)
    os.replace(tmp, path)

def save_json(path, obj):
    atomic(path, json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode())

def guard(out, config):
    out.mkdir(exist_ok=True, parents=True)
    path = out / 'run.json'
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(config)):
            raise ValueError(f'Configuration or inputs changed. Use a fresh output directory: {out}')
    elif any(out.iterdir()):
        raise ValueError(f'Refusing unversioned cache: {out}')
    else:
        save_json(path, config)

def fingerprint(paths):
    return {str(p): digest(p) for p in sorted(set(paths)) if p.is_file()}

def groups_for_fold(she_clusters, fold):
    labels = np.random.default_rng(260214 + int(fold)).permutation(np.unique(she_clusters))
    other = [v for v in range(5) if v != fold]
    mapping = {v: other[i % 4] for i, v in enumerate(labels)}
    return np.array([mapping[v] for v in she_clusters], dtype=int)

def kmer_design(train, test):
    # Fit the vocabulary only on this split, including during inner tuning.
    # max_features alone leaves boundary ties dependent on the NumPy sorting implementation.
    counts = Counter()
    for word in train:
        word = str(word).lower()
        counts.update(word[i:i+3] for i in range(len(word)-2))
    vocab = sorted(counts,key=lambda term:(-counts[term],term))[:2000]
    vectorizer = CountVectorizer(analyzer='char', ngram_range=(3, 3), vocabulary=vocab)
    a = vectorizer.transform(train).toarray()
    return a, vectorizer.transform(test).toarray(), vectorizer.get_feature_names_out()

def nested_ridge(x, y, src, groups, test, words=None, test_words=None):
    """Equal source mass, per-source normalization, inner source-macro MAE."""
    y, src, groups = map(np.asarray, (y, src, groups))
    if not np.isfinite(y).all() or len(np.unique(groups)) < 2:
        raise ValueError('Invalid training labels or inner groups')
    def solve(ix, va, grid):
        fitting = va is None
        a, b = x[ix], test if fitting else x[va]
        if words is not None:
            km, kv, _ = kmer_design(words[ix], test_words if fitting else words[va])
            a, b = np.hstack([a, km]), np.hstack([b, kv])
        a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
        scaler = StandardScaler().fit(a)
        a, b = scaler.transform(a), scaler.transform(b)
        ys = np.empty(len(ix))
        weights = np.empty(len(ix))
        stats = {}
        for k in np.unique(src):
            mask = src[ix] == k
            if not mask.any():
                raise ValueError('Training split lost a source')
            obs = y[ix][mask]
            mu, sd = obs.mean(), max(obs.std(), 1e-6)
            stats[k] = (mu, sd)
            ys[mask] = (obs - mu) / sd
            weights[mask] = len(ix) / (len(np.unique(src)) * mask.sum())
        errors = []
        for alpha in grid:
            p = Ridge(alpha=alpha, solver='lsqr', tol=1e-4).fit(a, ys, sample_weight=weights).predict(b)
            if fitting:
                return p * stats[0][1] + stats[0][0]
            errors.append(np.mean([np.abs(p[src[va] == k] -
                (y[va][src[va] == k] - stats[k][0]) / stats[k][1]).mean()
                for k in np.unique(src[va])]))
        return errors
    cv = [solve(np.flatnonzero(groups != k), np.flatnonzero(groups == k), ALPHAS)
          for k in np.unique(groups)]
    alpha = ALPHAS[int(np.argmin(np.mean(cv, axis=0)))]
    return solve(np.arange(len(y)), None, [alpha]), alpha

def permuted_tm(frame, y, pid):
    """A single label mapping per permutation shared by all overlapping outer fits."""
    y = np.asarray(y).copy()
    if pid < 0:
        return y
    rng = np.random.default_rng(90000 + pid)
    for ix in frame.reset_index(drop=True).groupby(
            ['fold','isotype','light_isotype'], sort=True).indices.values():
        rows = ix[np.isfinite(y[ix])]
        y[rows] = rng.permutation(y[rows])
    return y

def permutation_test(frame, data, src, ridge, seeds, n_perm, path, trainer):
    """Identical fitting code, seeds, fixed splits and metric on both sides."""
    import pandas as pd
    import models3
    from scipy.stats import spearmanr
    from copy import copy
    if len(seeds) == 0 or n_perm < 1:
        raise ValueError('Empty experiment')
    folds = [next(v[1:3] for v in models3.subsets(frame, src, f, 0) if v[0] == 310)
             for f in range(5)]
    values = {}
    for pid in range(-1, n_perm):
        # Identity goes through the same code as each null draw.
        d = copy(data)
        d['y'] = data['y'].copy()
        d['y'][:, 1] = permuted_tm(frame, d['y'][:, 1], pid)
        scores = []
        for f, (tr, te) in enumerate(folds):
            cache = path / f'perm_{pid}_fold{f}.json'
            if cache.exists():
                r = json.loads(cache.read_text())['rho']
            else:
                net = np.mean([trainer(d, src, tr, te, seed)[0] for seed in seeds], axis=0)
                obs = frame.hic.to_numpy()[te]
                valid = np.isfinite(obs)
                base = ridge.loc[frame.sample_id.to_numpy()[te]].to_numpy()
                r = float(spearmanr(obs[valid], (.5*(base+net))[valid]).statistic)
                save_json(cache, {'rho': r})
            scores.append(r)
        values[pid] = float(np.mean(scores))
        print('permutation', pid, 'of', n_perm, values[pid], flush=True)
    count = sum(values[i] >= values[-1] for i in range(n_perm))
    save_json(path/'permutation.json', dict(observed=values[-1], ge=count, n=n_perm,
              seeds=list(seeds), p_upper=(count+1)/(n_perm+1)))
    return pd.DataFrame([dict(perm_id=i, blend_rho=values[i]) for i in range(n_perm)])
