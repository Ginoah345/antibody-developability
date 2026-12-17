"""Platform-agnostic benchmark runner for antibody developability prediction.

Evaluates all linear, deep multimodal, ablation, capacity-sweep, and public baseline models
under a single leakage-free protocol:
  - 49-point inner-CV BandedRidge grid
  - 20-seed DualView-Net / Hybrid-Blend / ablation ensembles
  - 50 within-class Tm2 permutations
  - 20-replicate cross-source scaling curves
  - 18-configuration DualView-Net capacity sweep
  - Public non-PLM and PLM baselines (ESM-2 650M, IgBert, AbLang-2 Seq-Only)
  - 10,000-replicate paired cluster bootstrap and OOD mechanism attribution

Usage:
  python src/benchmark/run_unified_benchmark.py \
      --data-dir ./data \
      --cache-dir ./cache \
      --out-dir ./results
"""
import argparse
import gc
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELING_DIR = REPO_ROOT / "src" / "modeling"
if MODELING_DIR.is_dir():
    sys.path.insert(0, str(MODELING_DIR))

SEEDS_20 = (
    11, 29, 47, 71, 97,
    101, 131, 157, 193, 227,
    257, 283, 313, 349, 383,
    419, 449, 487, 521, 563,
)
RIDGE_GRID_49 = list(product(
    (0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
    (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
))
NET_SWEEP_18 = list(product((8, 16, 32), (36, 72), (1e-3, 1e-2, 5e-2)))
ALPHA_7 = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
N_PERMS = 50
N_CURVE_REPS = 20
BOOT_REPS = 10000

OUT = Path("results")
CKPT = OUT / "ckpt"

KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
WW = {
    "W": 1.85, "F": 1.13, "Y": 0.94, "L": 0.56, "I": 0.31, "C": 0.24, "M": 0.23,
    "V": -0.07, "P": -0.45, "T": -0.14, "S": -0.13, "A": -0.17, "G": -0.01,
    "N": -0.42, "Q": -0.58, "H": -0.96, "K": -0.99, "R": -0.81, "D": -1.23, "E": -2.02,
}


def parse_args():
    ap = argparse.ArgumentParser(description="Run unified antibody developability benchmark.")
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="Directory containing gdpa1_train.csv, shehata_features.csv, shehata_labels.csv, "
                         "aintibody_panel.csv, aintibody_events.csv, aintibody_labels.csv")
    ap.add_argument("--cache-dir", type=Path, required=True,
                    help="Directory containing precomputed AbLang-2 and dual-view 3D feature caches "
                         "(gdpa1/, shehata_inputs.npz, aintibody/)")
    ap.add_argument("--out-dir", type=Path, default=Path("results"),
                    help="Output directory for aggregate benchmark CSVs and checkpoints")
    ap.add_argument("--boot-reps", type=int, default=10000,
                    help="Number of paired cluster-bootstrap replicates (default: 10000)")
    return ap.parse_args()


def atomic_npz(path: Path, **arrays):
    tmp_p = path.with_suffix(".tmp.npz")
    np.savez(tmp_p, **arrays)
    os.replace(tmp_p, path)


def atomic_json(path: Path, obj):
    tmp_p = path.with_suffix(".tmp.json")
    tmp_p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp_p, path)


def atomic_csv(path: Path, df: pd.DataFrame):
    tmp_p = path.with_suffix(".tmp.csv")
    df.to_csv(tmp_p, index=False)
    os.replace(tmp_p, path)


def load_all_cached_data(data_dir: Path, cache_dir: Path):
    """Load GDPa1 (246), Shehata (328), and AIntibody (444) cached multimodal tensors."""
    import features as ft, fit, learn

    gd = pd.read_csv(data_dir / "gdpa1_train.csv").assign(cluster=lambda x: x.fv_sha256, near=0)
    she = pd.read_csv(data_dir / "shehata_features.csv").merge(
        pd.read_csv(data_dir / "shehata_labels.csv"), on="sample_id", validate="1:1"
    ).assign(tm2=np.nan)
    she["cluster"] = "she_" + she["cluster"].astype(str)

    ft.CACHE = cache_dir / "gdpa1"
    ft.BOLTZ = ft.CACHE / "boltz_11"
    a_gd = fit.arrays(gd, ft.load(gd))

    with np.load(cache_dir / "shehata_inputs.npz", allow_pickle=False) as d3:
        ix = np.cumsum(d3["lengths"])[:-1]
        she = she.set_index("fv_sha256").loc[d3["keys"]].reset_index()
        b_she = fit.arrays(she, [
            d3["seq"], d3["local"], d3["glob"],
            np.split(d3["res"], ix, axis=1), np.split(d3["group"], ix),
            d3["regions"], d3["support"],
        ])
    df_dev = pd.concat([gd, she], ignore_index=True)
    d_dev = learn.join(a_gd, b_she)
    src_dev = np.r_[np.zeros(len(gd), int), np.ones(len(she), int)]

    ft.CACHE = cache_dir / "aintibody"
    ft.BOLTZ = ft.CACHE / "boltz_11"
    pan = pd.read_csv(data_dir / "aintibody_panel.csv")
    xt = pan[pan["available"] == 1].reset_index(drop=True).assign(hic=np.nan, tm2=np.nan)
    assert len(xt) == 444
    xt_data = fit.arrays(xt, ft.load(xt))
    assert xt_data["support"].all()

    d_full = learn.join(d_dev, xt_data)
    d_full["_width"] = d_dev["res"].shape[3]
    src_full = np.r_[src_dev, np.zeros(len(xt), int)]

    events = pd.read_csv(data_dir / "aintibody_events.csv")
    assay = pd.read_csv(data_dir / "aintibody_labels.csv")
    ext_meta = events.merge(assay, on="event", validate="1:1").groupby(
        ["sample_id", "bucket"], as_index=False
    ).agg(
        hic=("hic", "median"),
        strict=("strict", "min"),
        replicates=("event", "size"),
        cluster=("group_id", "first"),
        family=("family", "first"),
    )
    return gd, she, df_dev, d_dev, src_dev, xt, d_full, src_full, ext_meta


def ridge_49(d, src, tr, te, groups, arm="equal"):
    import learn as old, residual
    def solve(available, test, grid):
        y = d["y"][:, 0].astype(float)
        use = available[np.isfinite(y[available])]
        mu, sd = old.transform(d["y"], src, use)
        ys = (y - mu[:, 0]) / sd[:, 0]
        x, g, _ = residual.design(d, use)
        a, c = np.unique(src[use], return_counts=True)
        w = np.ones(len(use))
        if arm != "row":
            for k, cnt in zip(a, c):
                w[src[use] == k] = len(use) / (len(a) * cnt)
        errs = []
        for alpha, ratio in grid:
            z = np.column_stack((g, x * ratio))
            reg = Ridge(alpha=alpha, solver="lsqr").fit(z[use], ys[use], sample_weight=w)
            p = reg.predict(z[test])
            if len(grid) == 1:
                return p * sd[test, 0] + mu[test, 0]
            errs.append(np.mean([abs(p - ys[test])[src[test] == k].mean() for k in np.unique(src[test])]))
        return errs

    errors = []
    for k in np.unique(groups[tr]):
        ix, va = tr[groups[tr] != k], tr[groups[tr] == k]
        va = va[np.isfinite(d["y"][va, 0])]
        errors.append(solve(ix, va, RIDGE_GRID_49))
    best = RIDGE_GRID_49[int(np.argmin(np.mean(errors, axis=0)))]
    return solve(tr, te, [best]), dict(alpha=best[0], ratio=best[1])


def train_dualview(d, src, tr, te, seed, width=8, epochs=36, wd=0.01,
                   task=None, adapt=False, aux_weight=0.5, hic_gdpa_share=0.5,
                   y_tm_override=None):
    import fit, models3 as m, network
    use, full = m.parts(d, src, tr, te, "equal")
    x, v, scale, y, mu, sd, comps, _ = full
    if y_tm_override is not None:
        y = y.clone()
        y[:, 1] = torch.as_tensor(y_tm_override, dtype=torch.float32)
        comps = []
        for a in np.unique(src[use]):
            target = y.clone()
            target[src[use] != a] = float("nan")
            comps += fit.pairs(target, x["meta"], False, x["support"])

    hic_comps = [c for c in comps if c[0] == 0]
    tm_comps = [c for c in comps if c[0] == 1]
    eff_aux = 0.0 if (task == 0 or len(tm_comps) == 0) else aux_weight
    hic_total = 1.0 - eff_aux

    weights = []
    for c in comps:
        if c[0] == 0:
            if len(hic_comps) == 1:
                weights.append(hic_total)
            else:
                is_gdpa = bool((src[use][c[2].numpy()] == 0).all())
                weights.append(hic_total * (hic_gdpa_share if is_gdpa else (1.0 - hic_gdpa_share)))
        else:
            weights.append(eff_aux / max(len(tm_comps), 1))

    torch.manual_seed(seed)
    net = network.Net("B2", x["seq"].shape[-1], width)
    offset = torch.nn.Parameter(torch.zeros(2))
    params = list(net.parameters()) + ([offset] if adapt else [])
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=wd)
    mask = torch.tensor(src[use], dtype=torch.float32)

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        out, _ = net(x, scale)
        if adapt:
            def adjust(t):
                h = t[:, 0] + mask * (offset[0] + 0.5 * offset[1].tanh() * t[:, 0])
                return torch.stack([h, t[:, 1]], 1)
            out = tuple(adjust(t) for t in out[:4]) + (out[4],)
        loss = sum(wt * fit.objective(out, y, [c], "B2") for wt, c in zip(weights, comps) if wt > 0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    with torch.no_grad():
        out, _ = net.eval()(v, scale)
        pred_all = out[0].numpy() * sd[te] + mu[te]
        return pred_all[:, 0], pred_all[:, 1]


def train_local_head(d, src, tr, te, groups, seeds):
    import learn as old, models3 as m
    use, full = m.parts(d, src, tr, te, "equal")
    oof = np.full((len(seeds), len(tr), 4, 2), np.nan)
    for k in np.unique(groups[tr]):
        held = groups[tr] == k
        va = tr[held]
        train_ix, inner = m.parts(d, src, tr[~held], va, "equal")
        for j, s in enumerate(seeds):
            oof[j, held] = old.train("B2", s, inner, train_ix, va)[0]
    preds = []
    for j, s in enumerate(seeds):
        b, _ = old.train("B2", s, full, use, te)
        corr, _ = old.train("local", s, full, use, te, oof[j], b)
        preds.append(corr[:, 0, 0])
    return np.asarray(preds)


def biophys_vector(vh: str, vl: str) -> np.ndarray:
    vh, vl = str(vh).strip().upper(), str(vl).strip().upper()
    fv = vh + vl
    feats = []
    for s in (vh, vl, fv):
        L = max(len(s), 1)
        gravy = sum(KD.get(c, 0.0) for c in s) / L
        ww = sum(WW.get(c, 0.0) for c in s) / L
        arom = sum(c in "FWY" for c in s) / L
        hyd = sum(c in "AVILMFWY" for c in s) / L
        pos = sum(c in "KR" for c in s)
        neg = sum(c in "DE" for c in s)
        his = sum(c == "H" for c in s)
        net_q = pos + 0.1 * his - neg
        feats.extend([L, gravy, ww, arom, hyd, pos / L, neg / L, net_q, net_q / L])
    q_vh = sum(c in "KR" for c in vh) + 0.1 * sum(c == "H" for c in vh) - sum(c in "DE" for c in vh)
    q_vl = sum(c in "KR" for c in vl) + 0.1 * sum(c == "H" for c in vl) - sum(c in "DE" for c in vl)
    feats.extend([abs(q_vh - q_vl), q_vh * q_vl, len(vh) / max(len(vl), 1)])
    return np.asarray(feats, dtype=np.float32)


def fit_ridge_public(X_tr, y_tr, src_tr, grp_tr, X_te):
    def solve(ix, va, alphas):
        ys = np.empty(len(ix), float)
        mu0, sd0 = 0.0, 1.0
        for s in np.unique(src_tr[ix]):
            m_s = src_tr[ix] == s
            mu = y_tr[ix][m_s].mean()
            sd = max(y_tr[ix][m_s].std(), 1e-6)
            ys[m_s] = (y_tr[ix][m_s] - mu) / sd
            if s == 0:
                mu0, sd0 = mu, sd
        sc = StandardScaler().fit(X_tr[ix])
        Z_ix = sc.transform(X_tr[ix])
        Z_va = sc.transform(X_tr[va]) if va is not None else sc.transform(X_te)
        a, c = np.unique(src_tr[ix], return_counts=True)
        w = np.ones(len(ix))
        for k, cnt in zip(a, c):
            w[src_tr[ix] == k] = len(ix) / (len(a) * cnt)
        if len(alphas) == 1:
            reg = Ridge(alpha=alphas[0], solver="lsqr").fit(Z_ix, ys, sample_weight=w)
            return reg.predict(Z_va) * sd0 + mu0
        y_va_s = np.empty(len(va), float)
        for s in np.unique(src_tr[va]):
            m_tr = src_tr[ix] == s
            mu = y_tr[ix][m_tr].mean()
            sd = max(y_tr[ix][m_tr].std(), 1e-6)
            m_va = src_tr[va] == s
            y_va_s[m_va] = (y_tr[va][m_va] - mu) / sd
        errs = []
        for al in alphas:
            p = Ridge(alpha=al, solver="lsqr").fit(Z_ix, ys, sample_weight=w).predict(Z_va)
            errs.append(np.mean([np.abs(p - y_va_s)[src_tr[va] == k].mean() for k in np.unique(src_tr[va])]))
        return errs

    n = len(X_tr)
    errs = []
    for k in np.unique(grp_tr):
        ix = np.flatnonzero(grp_tr != k)
        va = np.flatnonzero(grp_tr == k)
        errs.append(solve(ix, va, ALPHA_7))
    best_a = ALPHA_7[int(np.argmin(np.mean(errs, axis=0)))]
    return solve(np.arange(n), None, [best_a])


def extract_hf_plm(model_name, vhs, vls, paired=False, batch_size=16):
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    mdl = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    def encode_list(seqs):
        out = []
        with torch.no_grad():
            for i in range(0, len(seqs), batch_size):
                enc = tok(seqs[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=320).to(device)
                h = mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)
                out.append(pooled.cpu().numpy())
        return np.vstack(out)

    if paired:
        sep = tok.sep_token or "[SEP]"
        seqs = [" ".join(list(vh)) + f" {sep} " + " ".join(list(vl)) for vh, vl in zip(vhs, vls)]
        emb = encode_list(seqs)
    else:
        eh = encode_list(list(vhs))
        el = encode_list(list(vls))
        emb = np.hstack([eh, el])
    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb.astype(np.float32)


def run_unified_bootstrap(gdpa_df, gdpa_preds, ext_meta, ext_preds, contrasts_list):
    from evaluate2 import estimate, metrics
    rng = np.random.default_rng(20261216)
    score_rows, contrast_rows = [], []

    models_gd = sorted(gdpa_preds.keys())
    for subset in ("all", "IgG1"):
        sub = gdpa_df.dropna(subset=["hic"]).copy()
        if subset != "all":
            sub = sub[sub["isotype"] == subset].copy()
        pieces = []
        for f, grp in sub.groupby("fold"):
            ids = grp["sample_id"].values
            y = grp["hic"].values
            p_dict = {m: gdpa_preds[m].loc[ids].values for m in models_gd}
            pieces.append(metrics(y, p_dict, grp["fv_sha256"].values, 0.2, 1, BOOT_REPS, rng))
        for met in ("rho", "mae", "hits", "precision", "enrichment", "selected_mean"):
            op = np.sum if met in ("hits", "seats") else np.mean
            agg = {m: op([pc[m][met] for pc in pieces], axis=0) for m in models_gd}
            for m, vals in agg.items():
                score_rows.append(dict(eval_set="gdpa1_cv", subset=subset, n=len(sub), model=m, metric=met, **estimate(vals)))
            for a, b in contrasts_list:
                if a in agg and b in agg:
                    contrast_rows.append(dict(eval_set="gdpa1_cv", subset=subset, contrast=f"{a} - {b}", metric=met, **estimate(agg[a] - agg[b])))

    models_ex = sorted(ext_preds.keys())
    ub = ext_meta[ext_meta.groupby("sample_id")["bucket"].transform("nunique") == 1].copy()
    for subset, frame in [("unique_bucket", ub), ("strict", ub[ub["strict"] == 1].copy())]:
        pieces = []
        for bkt, grp in frame.groupby("bucket"):
            ids = grp["sample_id"].values
            y = grp["hic"].values
            p_dict = {m: ext_preds[m].loc[ids].values for m in models_ex}
            pieces.append(metrics(y, p_dict, grp["cluster"].values, 0.2, 1, BOOT_REPS, rng))
        for met in ("rho", "hits", "precision", "enrichment", "selected_mean"):
            op = np.sum if met in ("hits", "seats") else np.mean
            agg = {m: op([pc[m][met] for pc in pieces], axis=0) for m in models_ex}
            for m, vals in agg.items():
                score_rows.append(dict(eval_set="external", subset=subset, n=len(frame), model=m, metric=met, **estimate(vals)))
            for a, b in contrasts_list:
                if a in agg and b in agg:
                    contrast_rows.append(dict(eval_set="external", subset=subset, contrast=f"{a} - {b}", metric=met, **estimate(agg[a] - agg[b])))

    return pd.DataFrame(score_rows), pd.DataFrame(contrast_rows)


def main():
    global OUT, CKPT, BOOT_REPS
    args = parse_args()
    OUT = args.out_dir.resolve()
    CKPT = OUT / "ckpt"
    BOOT_REPS = args.boot_reps
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    torch.set_num_threads(2)
    import models3 as m
    gd, she, df_dev, d_dev, src_dev, xt, d_full, src_full, ext_meta = load_all_cached_data(args.data_dir, args.cache_dir)
    n_dev = len(df_dev)
    ext_idx = np.arange(n_dev, n_dev + len(xt))
    she_idx = np.arange(len(gd), n_dev)
    src0_full = np.zeros_like(src_full)
    print(f"[INIT] Loaded cached tensors in {time.time()-t0:.1f}s: GDPa1={len(gd)}, Shehata={len(she)}, AIntibody={len(xt)}", flush=True)

    gdpa_preds, ext_fold_preds, she_fold_preds = {}, {}, {}

    def init_model(name):
        if name not in gdpa_preds:
            gdpa_preds[name] = pd.Series(np.nan, index=gd["sample_id"].values, dtype=float)
            ext_fold_preds[name] = []

    core_names = [
        "D0_BandedRidge", "D0_DualViewNet", "D0_HybridBlend", "D0_HybridLocal",
        "D310_BandedRidge", "D310_DualViewNet", "D310_HybridBlend", "D310_HybridLocal",
        "D310_DualViewNet_Tuned", "D310_HybridBlend_Tuned",
        "D310_HybridCalib", "D310_AblSolo", "D310_AblReweight", "D310_AblCatProxy",
    ]
    for nm in core_names:
        init_model(nm)
    for nm in ["D0_BandedRidge", "D0_DualViewNet", "D0_HybridBlend", "D0_HybridLocal"]:
        she_fold_preds[nm] = []

    ridge_meta_log, tuned_net_log = [], []
    single_seed_net_oof = {s: pd.Series(np.nan, index=gd["sample_id"].values, dtype=float) for s in SEEDS_20}
    single_seed_blend_oof = {s: pd.Series(np.nan, index=gd["sample_id"].values, dtype=float) for s in SEEDS_20}

    # ==================== 1. CORE + TUNED + ABLATIONS (CHECKPOINTED PER FOLD!) ====================
    for f in range(5):
        ck_npz = CKPT / f"core_fold{f}.npz"
        ck_meta = CKPT / f"core_fold{f}.json"
        _, tr0, te0, grp0 = next(v for v in m.subsets(df_dev, src_dev, f, 0) if v[0] == 0)
        _, tr1, te1, grp1 = next(v for v in m.subsets(df_dev, src_dev, f, 0) if v[0] == 310)
        ids_te = df_dev.sample_id.values[te0]
        n_te, n_she = len(te0), len(she_idx)

        if ck_npz.exists() and ck_meta.exists():
            print(f"[FOLD {f}/4] RESUMING from local checkpoint {ck_npz.name}", flush=True)
            meta_f = json.loads(ck_meta.read_text(encoding="utf-8"))
            ridge_meta_log.extend(meta_f["ridge"])
            tuned_net_log.append(meta_f["tuned"])
            with np.load(ck_npz, allow_pickle=False) as z:
                for nm in ["D0_BandedRidge", "D0_DualViewNet", "D0_HybridBlend", "D0_HybridLocal"]:
                    arr = z[nm]
                    gdpa_preds[nm].loc[ids_te] = arr[:n_te]
                    she_fold_preds[nm].append(arr[n_te:n_te + n_she])
                    ext_fold_preds[nm].append(arr[n_te + n_she:])
                for nm in [
                    "D310_BandedRidge", "D310_DualViewNet", "D310_HybridBlend", "D310_HybridLocal",
                    "D310_DualViewNet_Tuned", "D310_HybridBlend_Tuned",
                    "D310_HybridCalib", "D310_AblSolo", "D310_AblReweight", "D310_AblCatProxy",
                ]:
                    arr = z[nm]
                    gdpa_preds[nm].loc[ids_te] = arr[:n_te]
                    ext_fold_preds[nm].append(arr[n_te:])
                b1_te_seeds = z["b1_te_seeds"]
                a1_te = z["D310_BandedRidge"][:n_te]
                for j, s in enumerate(SEEDS_20):
                    single_seed_net_oof[s].loc[ids_te] = b1_te_seeds[j]
                    single_seed_blend_oof[s].loc[ids_te] = 0.5 * (a1_te + b1_te_seeds[j])
            continue

        tf = time.time()
        test0 = np.r_[te0, she_idx, ext_idx]
        a0, par0 = ridge_49(d_full, src0_full, tr0, test0, grp0, "equal")
        b0 = np.mean([train_dualview(d_full, src0_full, tr0, test0, s)[0] for s in SEEDS_20], axis=0)
        c0_raw = train_local_head(d_full, src0_full, tr0, test0, grp0, SEEDS_20).mean(0)

        test1 = np.r_[te1, ext_idx]
        a1, par1 = ridge_49(d_full, src_full, tr1, test1, grp1, "equal")
        b1_seeds = np.asarray([train_dualview(d_full, src_full, tr1, test1, s)[0] for s in SEEDS_20])
        b1 = b1_seeds.mean(0)
        c1_raw = train_local_head(d_full, src_full, tr1, test1, grp1, SEEDS_20).mean(0)

        best_cfg, best_in = None, -1e9
        for cfg in NET_SWEEP_18:
            w_c, ep_c, wd_c = cfg
            ir = []
            for k in np.unique(grp1[tr1]):
                ix, va = tr1[grp1[tr1] != k], tr1[grp1[tr1] == k]
                va_gd = va[(src_dev[va] == 0) & np.isfinite(df_dev.hic.values[va])]
                pv = np.mean([train_dualview(d_dev, src_dev, ix, va_gd, s, w_c, ep_c, wd_c)[0] for s in SEEDS_20[:2]], axis=0)
                ir.append(spearmanr(df_dev.hic.values[va_gd], pv).statistic)
            sc = float(np.mean(ir))
            if sc > best_in:
                best_in, best_cfg = sc, cfg
        w_b, ep_b, wd_b = best_cfg
        b1_tuned = np.mean([train_dualview(d_full, src_full, tr1, test1, s, w_b, ep_b, wd_b)[0] for s in SEEDS_20], axis=0)

        m6_net = np.mean([train_dualview(d_full, src_full, tr1, test1, s, task=0, adapt=True)[0] for s in SEEDS_20], axis=0)
        solo_net = np.mean([train_dualview(d_full, src_full, tr1, test1, s, task=0, adapt=False)[0] for s in SEEDS_20], axis=0)
        rew_net = np.mean([train_dualview(d_full, src_full, tr1, test1, s, task=0, hic_gdpa_share=0.75)[0] for s in SEEDS_20], axis=0)

        tm_valid = tr1[np.isfinite(d_dev["y"][tr1, 1])]
        cat_reg = Ridge(alpha=1.0).fit(d_dev["meta"][tm_valid], d_dev["y"][tm_valid, 1])
        y_tm_proxy = np.full(len(tr1), np.nan, dtype=np.float32)
        tm_mask = np.isfinite(d_dev["y"][tr1, 1])
        raw_proxy = cat_reg.predict(d_dev["meta"][tr1[tm_mask]])
        y_tm_proxy[tm_mask] = (raw_proxy - raw_proxy.mean()) / max(raw_proxy.std(), 1e-6)
        cat_net = np.mean([train_dualview(d_full, src_full, tr1, test1, s, y_tm_override=y_tm_proxy)[0] for s in SEEDS_20], axis=0)

        saved_arrays = {
            "D0_BandedRidge": a0,
            "D0_DualViewNet": b0,
            "D0_HybridBlend": 0.5 * (a0 + b0),
            "D0_HybridLocal": 0.5 * (a0 + c0_raw),
            "D310_BandedRidge": a1,
            "D310_DualViewNet": b1,
            "D310_HybridBlend": 0.5 * (a1 + b1),
            "D310_HybridLocal": 0.5 * (a1 + c1_raw),
            "D310_DualViewNet_Tuned": b1_tuned,
            "D310_HybridBlend_Tuned": 0.5 * (a1 + b1_tuned),
            "D310_HybridCalib": 0.5 * (a1 + m6_net),
            "D310_AblSolo": 0.5 * (a1 + solo_net),
            "D310_AblReweight": 0.5 * (a1 + rew_net),
            "D310_AblCatProxy": 0.5 * (a1 + cat_net),
            "b1_te_seeds": b1_seeds[:, :n_te],
        }
        meta_f = {
            "ridge": [dict(regime="D0", fold=f, **par0), dict(regime="D310", fold=f, **par1)],
            "tuned": dict(fold=f, width=w_b, epochs=ep_b, wd=wd_b, inner_rho=best_in),
        }
        atomic_npz(ck_npz, **saved_arrays)
        atomic_json(ck_meta, meta_f)

        ridge_meta_log.extend(meta_f["ridge"])
        tuned_net_log.append(meta_f["tuned"])
        for nm in ["D0_BandedRidge", "D0_DualViewNet", "D0_HybridBlend", "D0_HybridLocal"]:
            arr = saved_arrays[nm]
            gdpa_preds[nm].loc[ids_te] = arr[:n_te]
            she_fold_preds[nm].append(arr[n_te:n_te + n_she])
            ext_fold_preds[nm].append(arr[n_te + n_she:])
        for nm in [
            "D310_BandedRidge", "D310_DualViewNet", "D310_HybridBlend", "D310_HybridLocal",
            "D310_DualViewNet_Tuned", "D310_HybridBlend_Tuned",
            "D310_HybridCalib", "D310_AblSolo", "D310_AblReweight", "D310_AblCatProxy",
        ]:
            arr = saved_arrays[nm]
            gdpa_preds[nm].loc[ids_te] = arr[:n_te]
            ext_fold_preds[nm].append(arr[n_te:])
        for j, s in enumerate(SEEDS_20):
            single_seed_net_oof[s].loc[ids_te] = b1_seeds[j, :n_te]
            single_seed_blend_oof[s].loc[ids_te] = 0.5 * (a1[:n_te] + b1_seeds[j, :n_te])

        print(f"[FOLD {f}/4] Saved checkpoint in {time.time()-tf:.1f}s | Ridge={par1} | TunedNet=({w_b},{ep_b},{wd_b})", flush=True)

    atomic_csv(OUT / "unified_ridge_params.csv", pd.DataFrame(ridge_meta_log))
    atomic_csv(OUT / "unified_tuned_net_params.csv", pd.DataFrame(tuned_net_log))

    seed20_rows = []
    gd_ok = gd.dropna(subset=["hic"])
    for s in SEEDS_20:
        rn = np.mean([spearmanr(g["hic"], single_seed_net_oof[s].loc[g["sample_id"]]).statistic for _, g in gd_ok.groupby("fold")])
        rb = np.mean([spearmanr(g["hic"], single_seed_blend_oof[s].loc[g["sample_id"]]).statistic for _, g in gd_ok.groupby("fold")])
        seed20_rows.append(dict(seed=s, net_rho=rn, blend_rho=rb))
    atomic_csv(OUT / "unified_20seeds_dispersion.csv", pd.DataFrame(seed20_rows))

    # ==================== 2. HYBRID-RESIDAUX (M7, CHECKPOINTED PER FOLD!) ====================
    init_model("D310_HybridResidAux")
    init_model("D310_HybridResidAux_Net")
    m7_grid = list(product((0.10, 0.25, 0.50), (0.0, 0.5, 1.0)))
    m7_log = []
    for f in range(5):
        ck_m7 = CKPT / f"m7_fold{f}.npz"
        ck_m7_meta = CKPT / f"m7_fold{f}.json"
        _, tr1, te1, grp1 = next(v for v in m.subsets(df_dev, src_dev, f, 0) if v[0] == 310)
        ids_te = df_dev.sample_id.values[te1]
        a1 = gdpa_preds["D310_BandedRidge"].loc[ids_te].values
        a1_ext = ext_fold_preds["D310_BandedRidge"][f]

        if ck_m7.exists() and ck_m7_meta.exists():
            print(f"[M7 FOLD {f}/4] RESUMING from checkpoint", flush=True)
            m7_log.append(json.loads(ck_m7_meta.read_text(encoding="utf-8")))
            with np.load(ck_m7, allow_pickle=False) as z:
                p_m7_net = z["p_m7_net"]
        else:
            def make_resid_tm(ix, lam):
                tm_m = np.isfinite(d_dev["y"][ix, 1])
                y_out = np.full(len(ix), np.nan, dtype=np.float32)
                oof_cat = np.zeros(tm_m.sum())
                ix_tm = ix[tm_m]
                for kk in np.unique(grp1[ix_tm]):
                    in_k = grp1[ix_tm] != kk
                    va_k = grp1[ix_tm] == kk
                    reg_c = Ridge(alpha=1.0).fit(d_dev["meta"][ix_tm[in_k]], d_dev["y"][ix_tm[in_k], 1])
                    oof_cat[va_k] = reg_c.predict(d_dev["meta"][ix_tm[va_k]])
                resid = d_dev["y"][ix_tm, 1] - lam * oof_cat
                y_out[tm_m] = (resid - resid.mean()) / max(resid.std(), 1e-6)
                return y_out

            best_m7, best_sc = None, -1e9
            for w_a, lam in m7_grid:
                ir = []
                for k in np.unique(grp1[tr1]):
                    ix, va = tr1[grp1[tr1] != k], tr1[grp1[tr1] == k]
                    va_gd = va[(src_dev[va] == 0) & np.isfinite(df_dev.hic.values[va])]
                    ytm = make_resid_tm(ix, lam)
                    pn = np.mean([train_dualview(d_dev, src_dev, ix, va_gd, s, aux_weight=w_a, y_tm_override=ytm)[0] for s in SEEDS_20[:2]], axis=0)
                    ir.append(spearmanr(df_dev.hic.values[va_gd], pn).statistic)
                sc = float(np.mean(ir))
                if sc > best_sc:
                    best_sc, best_m7 = sc, (w_a, lam)
            w_a, lam = best_m7
            meta_m7 = dict(fold=f, w_aux=w_a, lam=lam, inner_rho=best_sc)
            ytm_full = make_resid_tm(tr1, lam)
            p_m7_net = np.mean([train_dualview(d_full, src_full, tr1, np.r_[te1, ext_idx], s, aux_weight=w_a, y_tm_override=ytm_full)[0] for s in SEEDS_20], axis=0)
            atomic_npz(ck_m7, p_m7_net=p_m7_net)
            atomic_json(ck_m7_meta, meta_m7)
            m7_log.append(meta_m7)
            print(f"[M7 FOLD {f}/4] Saved checkpoint (w_aux={w_a}, lam={lam})", flush=True)

        gdpa_preds["D310_HybridResidAux_Net"].loc[ids_te] = p_m7_net[:len(te1)]
        gdpa_preds["D310_HybridResidAux"].loc[ids_te] = 0.5 * (a1 + p_m7_net[:len(te1)])
        ext_fold_preds["D310_HybridResidAux_Net"].append(p_m7_net[len(te1):])
        ext_fold_preds["D310_HybridResidAux"].append(0.5 * (a1_ext + p_m7_net[len(te1):]))
    atomic_csv(OUT / "unified_m7_params.csv", pd.DataFrame(m7_log))

    # ==================== 3. 50-PERM ABL-PERMUTE (CHECKPOINTED INCREMENTALLY!) ====================
    ck_perm = CKPT / "perms_progress.csv"
    done_perms = pd.read_csv(ck_perm) if ck_perm.exists() else pd.DataFrame(columns=["perm_id", "blend_rho"])
    done_pids = set(done_perms["perm_id"].astype(int).tolist())
    perm_rows = done_perms.to_dict("records")
    for pid in range(N_PERMS):
        if pid in done_pids:
            continue
        rng_p = np.random.default_rng(90000 + pid)
        fold_bl = []
        for f in range(5):
            _, tr1, te1, _ = next(v for v in m.subsets(df_dev, src_dev, f, 0) if v[0] == 310)
            ids_te = df_dev.sample_id.values[te1]
            a1 = gdpa_preds["D310_BandedRidge"].loc[ids_te].values
            y_tm = d_dev["y"][tr1, 1].copy()
            keys = [tuple(row.tolist()) for row in d_dev["meta"][tr1]]
            for grp_k in set(keys):
                ix_g = [i for i, k in enumerate(keys) if k == grp_k and np.isfinite(y_tm[i])]
                if len(ix_g) > 1:
                    y_tm[ix_g] = rng_p.permutation(y_tm[ix_g])
            ok_tm = np.isfinite(y_tm)
            y_tm_std = np.full(len(tr1), np.nan, dtype=np.float32)
            y_tm_std[ok_tm] = (y_tm[ok_tm] - y_tm[ok_tm].mean()) / max(y_tm[ok_tm].std(), 1e-6)
            p_net = np.mean([train_dualview(d_dev, src_dev, tr1, te1, s, y_tm_override=y_tm_std)[0] for s in SEEDS_20[:5]], axis=0)
            y_te = df_dev.hic.values[te1]
            ok = np.isfinite(y_te)
            fold_bl.append(spearmanr(y_te[ok], 0.5 * (a1[ok] + p_net[ok])).statistic)
        perm_rows.append(dict(perm_id=pid, blend_rho=float(np.mean(fold_bl))))
        if (pid + 1) % 5 == 0 or pid == N_PERMS - 1:
            atomic_csv(ck_perm, pd.DataFrame(perm_rows))
            print(f"[PERM] {len(perm_rows)}/{N_PERMS} done & checkpointed", flush=True)
    atomic_csv(OUT / "unified_50perms.csv", pd.DataFrame(perm_rows).sort_values("perm_id"))

    # ==================== 4. 20-REP SCALING CURVE (CHECKPOINTED INCREMENTALLY!) ====================
    ck_curve = CKPT / "curve_progress.csv"
    done_curve = pd.read_csv(ck_curve) if ck_curve.exists() else pd.DataFrame(columns=["rep", "dose", "ridge_rho", "net_rho", "blend_rho"])
    done_reps = set(done_curve.groupby("rep").filter(lambda g: len(g) == 3)["rep"].astype(int).tolist())
    curve_rows = [r for r in done_curve.to_dict("records") if int(r["rep"]) in done_reps]
    for rep in range(N_CURVE_REPS):
        if rep in done_reps:
            continue
        for dose in (78, 155, 233):
            r_a, r_b, r_b2 = [], [], []
            for f in range(5):
                _, tr_c, te_c, grp_c = next(v for v in m.subsets(df_dev, src_dev, f, rep) if v[0] == dose)
                pa, _ = ridge_49(d_dev, src_dev, tr_c, te_c, grp_c, "equal")
                pb2 = np.mean([train_dualview(d_dev, src_dev, tr_c, te_c, s)[0] for s in SEEDS_20[:5]], axis=0)
                y_te = df_dev.hic.values[te_c]
                ok = np.isfinite(y_te)
                r_a.append(spearmanr(y_te[ok], pa[ok]).statistic)
                r_b2.append(spearmanr(y_te[ok], pb2[ok]).statistic)
                r_b.append(spearmanr(y_te[ok], 0.5 * (pa[ok] + pb2[ok])).statistic)
            curve_rows.append(dict(rep=rep, dose=dose, ridge_rho=np.mean(r_a), net_rho=np.mean(r_b2), blend_rho=np.mean(r_b)))
        atomic_csv(ck_curve, pd.DataFrame(curve_rows))
        print(f"[CURVE] rep {rep + 1}/{N_CURVE_REPS} done & checkpointed", flush=True)
    atomic_csv(OUT / "unified_curve_20reps.csv", pd.DataFrame(curve_rows).sort_values(["rep", "dose"]))

    # ==================== 5. UNIFIED Tm2 (CHECKPOINTED!) ====================
    from evaluate2 import estimate, metrics
    ck_tm = CKPT / "tm2_done.csv"
    if ck_tm.exists():
        print("[TM2] RESUMING from checkpoint", flush=True)
        atomic_csv(OUT / "unified_tm2_scores.csv", pd.read_csv(ck_tm))
    else:
        tm_preds = {nm: pd.Series(np.nan, index=gd["sample_id"].values, dtype=float)
                    for nm in ("Thermal_Cat", "Thermal_Resid", "Thermal_3D", "Thermal_Shared")}
        for f in range(5):
            _, tr1, te1, grp1 = next(v for v in m.subsets(df_dev, src_dev, f, 0) if v[0] == 310)
            ids_te = df_dev.sample_id.values[te1]
            out_t, _ = m.thermal(d_dev, tr1, te1, grp1)
            tm_preds["Thermal_Cat"].loc[ids_te] = out_t["T1"]
            tm_preds["Thermal_Resid"].loc[ids_te] = out_t["T3"]
            tm_preds["Thermal_3D"].loc[ids_te] = out_t["T2"]
            tm_preds["Thermal_Shared"].loc[ids_te] = np.mean(
                [train_dualview(d_dev, src_dev, tr1, te1, s)[1] for s in SEEDS_20], axis=0
            )
        rng_tm = np.random.default_rng(20261217)
        gd_tm = gd.dropna(subset=["tm2"]).copy()
        tm_pieces = []
        for f, grp in gd_tm.groupby("fold"):
            ids = grp["sample_id"].values
            tm_pieces.append(metrics(grp["tm2"].values, {k: tm_preds[k].loc[ids].values for k in tm_preds},
                                     grp["fv_sha256"].values, 0.2, -1, BOOT_REPS, rng_tm))
        tm_rows = []
        for met in ("rho", "mae", "hits"):
            op = np.sum if met == "hits" else np.mean
            agg = {k: op([pc[k][met] for pc in tm_pieces], axis=0) for k in tm_preds}
            for k, vals in agg.items():
                tm_rows.append(dict(model=k, metric=met, **estimate(vals)))
            for b_k in ("Thermal_Resid", "Thermal_3D", "Thermal_Shared"):
                tm_rows.append(dict(model=f"Thermal_Cat - {b_k}", metric=met, **estimate(agg["Thermal_Cat"] - agg[b_k])))
        tm_df = pd.DataFrame(tm_rows)
        atomic_csv(ck_tm, tm_df)
        atomic_csv(OUT / "unified_tm2_scores.csv", tm_df)
        print("[TM2] Complete & checkpointed", flush=True)

    # ==================== 6. PUBLIC NON-PLM & PLM BASELINES (CHECKPOINTED EMBEDDINGS!) ====================
    she310 = she[she["near"] == 0].reset_index(drop=True)
    all_vh = np.r_[gd["vh"].values, she310["vh"].values, xt["vh"].values]
    all_vl = np.r_[gd["vl"].values, she310["vl"].values, xt["vl"].values]
    n_gd, n_s310 = len(gd), len(she310)
    idx_gd = np.arange(n_gd)
    idx_s310 = np.arange(n_gd, n_gd + n_s310)
    idx_xt = np.arange(n_gd + n_s310, len(all_vh))

    X_bp = np.vstack([biophys_vector(h, l) for h, l in zip(all_vh, all_vl)])
    for nm, col_ix in [("Rule_GRAVY", 19), ("Rule_WimleyWhite", 20)]:
        gdpa_preds[nm] = pd.Series(X_bp[idx_gd, col_ix], index=gd["sample_id"].values)
        ext_fold_preds[nm] = [X_bp[idx_xt, col_ix]]

    vec = CountVectorizer(analyzer="char", ngram_range=(3, 3), max_features=2000)
    X_km = vec.fit_transform([f"{h}*{l}" for h, l in zip(all_vh, all_vl)]).toarray().astype(np.float32)
    X_bp_km = np.hstack([X_bp, X_km])

    seq_gd = d_dev["seq"][:n_gd, :2, :].reshape(n_gd, -1)
    seq_s310 = d_dev["seq"][n_gd:][she["near"].values == 0, :2, :].reshape(n_s310, -1)
    seq_xt = d_full["seq"][n_dev:, :2, :].reshape(len(xt), -1)
    X_ablang = np.vstack([seq_gd, seq_s310, seq_xt]).astype(np.float32)

    ck_plm = CKPT / "plm_embeddings.npz"
    if ck_plm.exists():
        print("[PLM] RESUMING ESM-2 & IgBert embeddings from local checkpoint", flush=True)
        with np.load(ck_plm, allow_pickle=False) as zp_emb:
            X_esm2, X_igbert = zp_emb["esm2"], zp_emb["igbert"]
    else:
        print("[PLM] Extracting ESM-2 650M and IgBert embeddings ...", flush=True)
        X_esm2 = extract_hf_plm("facebook/esm2_t33_650M_UR50D", all_vh, all_vl, paired=False, batch_size=16)
        X_igbert = extract_hf_plm("Exscientia/IgBert", all_vh, all_vl, paired=True, batch_size=32)
        atomic_npz(ck_plm, esm2=X_esm2, igbert=X_igbert)
        print("[PLM] Embeddings cached to disk", flush=True)

    rng_s = np.random.default_rng(260214)
    she_cl = she310["cluster"].values
    cl_u = rng_s.permutation(np.unique(she_cl))
    cl_map = {c: i % 4 for i, c in enumerate(cl_u)}
    she_base_grp = np.array([cl_map[c] for c in she_cl])

    feat_sets = {
        "BioPhys_Ridge": X_bp,
        "Kmer_Ridge": X_km,
        "BioPhys_Kmer_Ridge": X_bp_km,
        "AbLang2_SeqOnly": X_ablang,
        "IgBert": X_igbert,
        "ESM2_650M": X_esm2,
    }
    for fname, X_all in feat_sets.items():
        for reg in ("D0", "D310"):
            nm = f"{reg}_{fname}"
            init_model(nm)
            for f in range(5):
                tr_gd = idx_gd[(gd["fold"].values != f) & np.isfinite(gd["hic"].values)]
                te_gd = idx_gd[gd["fold"].values == f]
                other_folds = sorted(k for k in range(5) if k != f)
                if reg == "D0":
                    tr_ix, y_tr = tr_gd, gd["hic"].values[tr_gd]
                    src_tr, grp_tr = np.zeros(len(tr_ix), int), gd["fold"].values[tr_gd]
                else:
                    tr_ix = np.r_[tr_gd, idx_s310]
                    y_tr = np.r_[gd["hic"].values[tr_gd], she310["hic"].values]
                    src_tr = np.r_[np.zeros(len(tr_gd), int), np.ones(n_s310, int)]
                    grp_tr = np.r_[gd["fold"].values[tr_gd], [other_folds[g] for g in she_base_grp]]
                p_all = fit_ridge_public(X_all[tr_ix], y_tr, src_tr, grp_tr, X_all[np.r_[te_gd, idx_xt]])
                gdpa_preds[nm].loc[gd["sample_id"].values[te_gd]] = p_all[:len(te_gd)]
                ext_fold_preds[nm].append(p_all[len(te_gd):])

    init_model("D310_BioPhys_GBR")
    for f in range(5):
        tr_gd = idx_gd[(gd["fold"].values != f) & np.isfinite(gd["hic"].values)]
        te_gd = idx_gd[gd["fold"].values == f]
        tr_ix = np.r_[tr_gd, idx_s310]
        y_gd_tr = gd["hic"].values[tr_gd]
        mu0, sd0 = y_gd_tr.mean(), max(y_gd_tr.std(), 1e-6)
        y_sh = she310["hic"].values
        ys = np.r_[(y_gd_tr - mu0) / sd0, (y_sh - y_sh.mean()) / max(y_sh.std(), 1e-6)]
        w = np.r_[np.full(len(tr_gd), len(tr_ix) / (2 * len(tr_gd))), np.full(n_s310, len(tr_ix) / (2 * n_s310))]
        sc = StandardScaler().fit(X_bp[tr_ix])
        gbr = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42 + f)
        gbr.fit(sc.transform(X_bp[tr_ix]), ys, sample_weight=w)
        p_all = gbr.predict(sc.transform(X_bp[np.r_[te_gd, idx_xt]])) * sd0 + mu0
        gdpa_preds["D310_BioPhys_GBR"].loc[gd["sample_id"].values[te_gd]] = p_all[:len(te_gd)]
        ext_fold_preds["D310_BioPhys_GBR"].append(p_all[len(te_gd):])

    ext_preds = {nm: pd.Series(np.mean(arrs, axis=0), index=xt["sample_id"].values)
                 for nm, arrs in ext_fold_preds.items()}

    # ==================== 7. SHEHATA BLIND EXTERNAL (n=328) ====================
    she_preds = {nm: np.mean(arrs, axis=0) for nm, arrs in she_fold_preds.items()}
    rng_sh = np.random.default_rng(20261218)
    sh_res = metrics(she["hic"].values, she_preds, she["cluster"].values, 0.2, 1, BOOT_REPS, rng_sh)
    sh_rows = []
    for nm, mdict in sh_res.items():
        for met in ("rho", "hits", "precision", "enrichment"):
            sh_rows.append(dict(model=nm, metric=met, **estimate(mdict[met])))
    atomic_csv(OUT / "unified_shehata_blind.csv", pd.DataFrame(sh_rows))

    # ==================== 8. UNIFIED 10,000-REP PAIRED CLUSTER BOOTSTRAP ====================
    print("[BOOT] Running 10,000-rep paired cluster bootstrap across all models...", flush=True)
    contrasts = [
        ("D310_BandedRidge", "D0_BandedRidge"),
        ("D310_HybridBlend", "D0_HybridBlend"),
        ("D310_DualViewNet", "D0_DualViewNet"),
        ("D310_HybridLocal", "D0_HybridLocal"),
        ("D310_BandedRidge", "D310_HybridBlend"),
        ("D310_HybridLocal", "D310_HybridBlend"),
        ("D310_HybridCalib", "D310_HybridBlend"),
        ("D310_HybridResidAux", "D310_HybridBlend"),
        ("D310_HybridResidAux", "D310_HybridResidAux_Net"),
        ("D310_HybridBlend_Tuned", "D310_HybridBlend"),
        ("D310_DualViewNet_Tuned", "D310_DualViewNet"),
        ("D310_HybridBlend", "D310_AblSolo"),
        ("D310_HybridBlend", "D310_AblReweight"),
        ("D310_HybridBlend", "D310_AblCatProxy"),
        ("D310_BandedRidge", "D310_AbLang2_SeqOnly"),
        ("D310_HybridBlend", "D310_AbLang2_SeqOnly"),
        ("D310_BandedRidge", "D310_IgBert"),
        ("D310_HybridBlend", "D310_IgBert"),
        ("D310_BandedRidge", "D310_ESM2_650M"),
        ("D310_HybridBlend", "D310_ESM2_650M"),
        ("D310_BandedRidge", "D310_BioPhys_Kmer_Ridge"),
        ("D310_BandedRidge", "D310_BioPhys_Ridge"),
        ("D310_BandedRidge", "Rule_WimleyWhite"),
        ("D310_ESM2_650M", "D0_ESM2_650M"),
        ("D310_IgBert", "D0_IgBert"),
        ("D310_AbLang2_SeqOnly", "D0_AbLang2_SeqOnly"),
        ("D310_BioPhys_Kmer_Ridge", "D0_BioPhys_Kmer_Ridge"),
    ]
    scores_df, contrasts_df = run_unified_bootstrap(gd, gdpa_preds, ext_meta, ext_preds, contrasts)
    atomic_csv(OUT / "unified_scores.csv", scores_df)
    atomic_csv(OUT / "unified_contrasts.csv", contrasts_df)

    sum_rows = []
    for nm in sorted(ext_preds.keys()):
        def gval(es, sub, met):
            r = scores_df[(scores_df.eval_set == es) & (scores_df.subset == sub) & (scores_df.model == nm) & (scores_df.metric == met)]
            return r.iloc[0] if len(r) else None
        ga, gi = gval("gdpa1_cv", "all", "rho"), gval("gdpa1_cv", "IgG1", "rho")
        er, eh, ee = gval("external", "unique_bucket", "rho"), gval("external", "unique_bucket", "hits"), gval("external", "unique_bucket", "enrichment")
        sum_rows.append(dict(
            model=nm,
            gdpa1_all_rho=round(ga["value"], 4) if ga is not None else np.nan,
            gdpa1_IgG1_rho=round(gi["value"], 4) if gi is not None else np.nan,
            ext_ub_rho=round(er["value"], 4) if er is not None else np.nan,
            ext_ub_ci=f"[{er['low']:.4f}, {er['high']:.4f}]" if er is not None else "",
            ext_ub_hits=round(eh["value"], 1) if eh is not None else np.nan,
            ext_ub_enrich=round(ee["value"], 2) if ee is not None else np.nan,
        ))
    sum_df = pd.DataFrame(sum_rows)
    atomic_csv(OUT / "unified_summary_table.csv", sum_df)

    # ==================== 9. PER-BUCKET, LOO, BUDGETS & OOD ATTRIBUTION ====================
    ub = ext_meta[ext_meta.groupby("sample_id")["bucket"].transform("nunique") == 1].copy()
    for nm in ("D0_BandedRidge", "D0_HybridBlend", "D310_BandedRidge", "D310_HybridBlend",
               "D310_DualViewNet", "D310_HybridLocal", "D310_HybridCalib"):
        ub[nm] = ext_preds[nm].loc[ub["sample_id"].values].values

    bkt_rows = []
    for bkt, g in ub.groupby("bucket"):
        bkt_rows.append(dict(
            bucket=bkt, n=len(g),
            rho_D0_Blend=spearmanr(g["hic"], g["D0_HybridBlend"]).statistic,
            rho_D310_Ridge=spearmanr(g["hic"], g["D310_BandedRidge"]).statistic,
            rho_D310_Blend=spearmanr(g["hic"], g["D310_HybridBlend"]).statistic,
            rho_D310_Net=spearmanr(g["hic"], g["D310_DualViewNet"]).statistic,
            delta_Blend=spearmanr(g["hic"], g["D310_HybridBlend"]).statistic - spearmanr(g["hic"], g["D0_HybridBlend"]).statistic,
            delta_Ridge=spearmanr(g["hic"], g["D310_BandedRidge"]).statistic - spearmanr(g["hic"], g["D0_BandedRidge"]).statistic,
        ))
    bdf = pd.DataFrame(bkt_rows)
    bdf["loo_delta_Blend"] = [bdf.loc[bdf.index != i, "delta_Blend"].mean() for i in bdf.index]
    bdf["loo_delta_Ridge"] = [bdf.loc[bdf.index != i, "delta_Ridge"].mean() for i in bdf.index]
    atomic_csv(OUT / "unified_buckets_loo.csv", bdf)

    def km4(s):
        s = str(s).strip().upper()
        return {s[i:i + 4] for i in range(len(s) - 3)} if len(s) >= 4 else {s}
    gd_vh_k, gd_vl_k = [km4(s) for s in gd["vh"]], [km4(s) for s in gd["vl"]]
    xt_map = xt.set_index("sample_id")
    nn_g = []
    for sid in ub["sample_id"].values:
        qh, ql = km4(xt_map.loc[sid, "vh"]), km4(xt_map.loc[sid, "vl"])
        best = max(0.5 * (len(qh & ph) / len(qh | ph) + len(ql & pl) / len(ql | pl)) for ph, pl in zip(gd_vh_k, gd_vl_k))
        nn_g.append(best)
    ub["nn_gdpa"] = nn_g
    ub["stratum"] = pd.qcut(ub["nn_gdpa"], 3, labels=["Far_OOD", "Mid_OOD", "Near_ID"])

    strata_rows = []
    for st, grp in ub.groupby("stratum", observed=False):
        yn = grp.groupby("bucket")["hic"].transform(lambda s: s.rank(pct=True))
        row = dict(stratum=str(st), n=len(grp))
        for nm in ("D0_HybridBlend", "D310_BandedRidge", "D310_HybridBlend", "D310_DualViewNet"):
            pn = grp.groupby("bucket")[nm].transform(lambda s: s.rank(pct=True))
            row[f"rho_{nm}"] = spearmanr(yn, pn).statistic
        row["delta_Blend_D310_D0"] = row["rho_D310_HybridBlend"] - row["rho_D0_HybridBlend"]
        strata_rows.append(row)
    atomic_csv(OUT / "unified_ood_strata.csv", pd.DataFrame(strata_rows))

    for bkt, idx in ub.groupby("bucket").groups.items():
        sub = ub.loc[idx]
        yr = sub["hic"].rank(pct=True)
        ra = sub["D310_BandedRidge"].rank(pct=True)
        rb = sub["D310_HybridBlend"].rank(pct=True)
        rn = sub["D310_DualViewNet"].rank(pct=True)
        ub.loc[idx, "rerr_Ridge"] = (ra - yr).abs()
        ub.loc[idx, "rerr_Blend"] = (rb - yr).abs()
        ub.loc[idx, "rerr_Net"] = (rn - yr).abs()
        ub.loc[idx, "disagree"] = (ra - rn).abs()

    q75 = ub["disagree"].quantile(0.75)
    hd = ub[ub["disagree"] >= q75]
    dis_res = spearmanr(ub["disagree"], ub["rerr_Net"])
    atomic_csv(OUT / "unified_ood_disagreement.csv", pd.DataFrame([dict(
        n_top25=len(hd), threshold=q75,
        rerr_Ridge=hd["rerr_Ridge"].mean(), rerr_Blend=hd["rerr_Blend"].mean(), rerr_Net=hd["rerr_Net"].mean(),
        frac_Ridge_beats_Net=(hd["rerr_Ridge"] < hd["rerr_Net"]).mean(),
        rho_disagree_net_err=dis_res.statistic, p_disagree_net_err=dis_res.pvalue,
    )]))

    print(f"\n=== ALL UNIFIED EVALUATIONS COMPLETE IN {(time.time()-t0)/60:.1f} MIN ===", flush=True)
    print(sum_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
