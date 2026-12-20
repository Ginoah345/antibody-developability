"""Historical TF-IDF/RidgeCV sensitivity analysis. Use benchmark/revision.py for nested CV.

CPU-only non-PLM baselines. Uses exact training sets (GDPa1 246 + Shehata 310 near==0),
exact official 5-fold split, equal source weighting on D310, source-wise training-only
z-scoring, and exact Phase 3 paired cluster-bootstrap evaluation (10,000 reps).
Accepts standard --data-dir, --pred-dir, and --out-dir CLI arguments.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.sparse import hstack, csr_matrix

import argparse
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "modeling"))
from evaluate2 import metrics, estimate as base_estimate

DATA_DIR = Path("data")
PRED_DIR = Path("results")
OUT = Path("outputs")

AA = list("ACDEFGHIKLMNPQRSTVWY")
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
HYDRO = set("AILMFWV")
AROM = set("FWY")
POS = set("KR")
NEG = set("DE")
POLAR = set("STNQ")


def chain_biophys(seq: str) -> np.ndarray:
    s = str(seq).strip().upper()
    n = max(len(s), 1)
    aa_frac = [s.count(a) / n for a in AA]
    kd_vals = np.array([KD.get(c, 0.0) for c in s], float) if len(s) else np.zeros(1)
    ww_vals = np.array([WW.get(c, 0.0) for c in s], float) if len(s) else np.zeros(1)
    # Sliding-window max hydrophobicity (7-mer patch proxy)
    w = 7
    if len(kd_vals) >= w:
        win_kd = np.convolve(kd_vals, np.ones(w) / w, mode="valid")
        win_ww = np.convolve(ww_vals, np.ones(w) / w, mode="valid")
        max_kd7, p90_kd7 = float(win_kd.max()), float(np.quantile(win_kd, 0.9))
        max_ww7, p90_ww7 = float(win_ww.max()), float(np.quantile(win_ww, 0.9))
    else:
        max_kd7 = p90_kd7 = float(kd_vals.mean())
        max_ww7 = p90_ww7 = float(ww_vals.mean())
    q_pos = sum(1.0 for c in s if c in POS)
    q_neg = sum(1.0 for c in s if c in NEG)
    q_his = sum(1.0 for c in s if c == "H")
    net_q = q_pos + 0.1 * q_his - q_neg
    # Approximate CDR3 proxy region (last 25% before C-term 11 aa)
    c3 = s[max(0, len(s) - 30):max(1, len(s) - 10)] if len(s) > 35 else s
    n_c3 = max(len(c3), 1)
    c3_kd = sum(KD.get(c, 0.0) for c in c3) / n_c3
    c3_ww = sum(WW.get(c, 0.0) for c in c3) / n_c3
    c3_arom = sum(1.0 for c in c3 if c in AROM) / n_c3
    c3_q = (sum(1.0 for c in c3 if c in POS) - sum(1.0 for c in c3 if c in NEG)) / n_c3
    scalars = [
        len(s),
        float(kd_vals.mean()), float(kd_vals.std()), max_kd7, p90_kd7,
        float(ww_vals.mean()), float(ww_vals.std()), max_ww7, p90_ww7,
        sum(1.0 for c in s if c in HYDRO) / n,
        sum(1.0 for c in s if c in AROM) / n,
        sum(1.0 for c in s if c in POLAR) / n,
        q_pos / n, q_neg / n, net_q, net_q / n,
        c3_kd, c3_ww, c3_arom, c3_q,
    ]
    return np.array(aa_frac + scalars, dtype=float)


def fv_biophys(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for r in df.itertuples():
        h = chain_biophys(r.vh)
        l = chain_biophys(r.vl)
        fv_extra = np.array([
            h[20] + l[20],              # fv_len
            0.5 * (h[21] + l[21]),      # mean kd
            0.5 * (h[25] + l[25]),      # mean ww
            h[34] + l[34],              # total net charge
            abs(h[34] - l[34]),         # charge asymmetry
            h[34] * l[34],              # charge product
        ], dtype=float)
        rows.append(np.concatenate([h, l, fv_extra]))
    return np.vstack(rows)


def evaluate_table(t: pd.DataFrame, y: str, external: bool, contrasts: list, reps: int = 10000):
    rng = np.random.default_rng(314015)
    models = sorted(t["model"].unique())
    subsets = {"all": t} if external else {"all": t, "IgG1": t[t["isotype"] == "IgG1"]}
    if external:
        subsets["unique_bucket"] = t[t.groupby("sample_id")["bucket"].transform("nunique") == 1]
        subsets["strict"] = subsets["unique_bucket"].query("strict == 1")
    rows, diff = [], []
    for subset, tab in subsets.items():
        tab = tab.dropna(subset=[y])
        blocks = []
        for f, b in tab.groupby("bucket" if external else "fold"):
            a = b.drop_duplicates("sample_id").set_index("sample_id")
            p = b.pivot(index="sample_id", columns="model", values="pred").loc[a.index, models]
            ps = {m: p[m].to_numpy() for m in models}
            keys = a["cluster"].to_numpy()
            count = 0 if external and subset == "all" else reps
            block = metrics(a[y].values, ps, keys, 0.2, 1 if y == "hic" else -1, count, rng)
            if external:
                for m in models:
                    block[m].pop("mae")
            blocks.append(block)
        allstats = {}
        for m in models:
            allstats[m] = {}
            for k in blocks[0][m]:
                if k == "mae" and m.startswith("Rule_"):
                    continue
                vals = np.asarray([b[m][k] for b in blocks])
                v = (np.sum if k in ("hits", "seats") else np.mean)(vals, axis=0)
                allstats[m][k] = v
                rows.append(dict(eval_set="external" if external else "gdpa1_cv", subset=subset,
                                 n=tab["sample_id"].nunique(), model=m, metric=k,
                                 **base_estimate(v if np.isfinite(v[1:]).any() else v[:1])))
        for a, b in contrasts:
            if a not in models or b not in models:
                continue
            for k, v in allstats[a].items():
                if k == "seats" or k not in allstats[b]:
                    continue
                dv = v - allstats[b][k]
                diff.append(dict(eval_set="external" if external else "gdpa1_cv", subset=subset,
                                 contrast=f"{a} - {b}", metric=k,
                                 **base_estimate(dv if np.isfinite(dv[1:]).any() else dv[:1])))
    return pd.DataFrame(rows), pd.DataFrame(diff)


def fit_predict_fold(X_tr_bio, X_te_bio, vh_tr, vl_tr, vh_te, vl_te, y_tr, src_tr):
    """Fit models on training split only (GDPa1 scale output), equal source weighting when both sources present."""
    # Source-wise z-scoring of labels (matching Phase 3 protocol: return on GDPa1 scale)
    gd_mask = (src_tr == 0)
    mu_gd, sd_gd = float(y_tr[gd_mask].mean()), float(y_tr[gd_mask].std(ddof=0))
    y_norm = np.empty_like(y_tr, dtype=float)
    y_norm[gd_mask] = (y_tr[gd_mask] - mu_gd) / max(sd_gd, 1e-8)
    w = np.ones_like(y_tr, dtype=float)
    if (~gd_mask).any():
        sh_mask = ~gd_mask
        mu_sh, sd_sh = float(y_tr[sh_mask].mean()), float(y_tr[sh_mask].std(ddof=0))
        y_norm[sh_mask] = (y_tr[sh_mask] - mu_sh) / max(sd_sh, 1e-8)
        # Equal total weight per source (exact Phase 3 'equal' arm)
        w[gd_mask] = 0.5 / gd_mask.sum()
        w[sh_mask] = 0.5 / sh_mask.sum()
        w *= len(y_tr)

    alphas = np.logspace(-2, 4, 25)
    # 1. BioPhys Ridge
    sc = StandardScaler()
    Xb_tr = sc.fit_transform(X_tr_bio)
    Xb_te = sc.transform(X_te_bio)
    m_bio_ridge = RidgeCV(alphas=alphas)
    m_bio_ridge.fit(Xb_tr, y_norm, sample_weight=w)
    p_bio_ridge = m_bio_ridge.predict(Xb_te) * sd_gd + mu_gd

    # 2. BioPhys GBR (nonlinear tree baseline)
    m_gbr = HistGradientBoostingRegressor(
        max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=10,
        l2_regularization=1.0, random_state=11
    )
    m_gbr.fit(Xb_tr, y_norm, sample_weight=w)
    p_gbr = m_gbr.predict(Xb_te) * sd_gd + mu_gd

    # 3. Sequence 2-3mer TF-IDF Ridge (VH + VL separate vocabularies)
    vec_h = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, sublinear_tf=True)
    vec_l = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, sublinear_tf=True)
    Xk_tr = hstack([vec_h.fit_transform(vh_tr), vec_l.fit_transform(vl_tr)]).tocsr()
    Xk_te = hstack([vec_h.transform(vh_te), vec_l.transform(vl_te)]).tocsr()
    m_kmer = RidgeCV(alphas=alphas)
    m_kmer.fit(Xk_tr, y_norm, sample_weight=w)
    p_kmer = m_kmer.predict(Xk_te) * sd_gd + mu_gd

    # 4. Combined BioPhys + k-mer Ridge
    Xc_tr = hstack([csr_matrix(Xb_tr * 0.25), Xk_tr]).tocsr()
    Xc_te = hstack([csr_matrix(Xb_te * 0.25), Xk_te]).tocsr()
    m_comb = RidgeCV(alphas=alphas)
    m_comb.fit(Xc_tr, y_norm, sample_weight=w)
    p_comb = m_comb.predict(Xc_te) * sd_gd + mu_gd

    return dict(
        BioPhys_Ridge=p_bio_ridge,
        BioPhys_GBR=p_gbr,
        Kmer_Ridge=p_kmer,
        BioPhys_Kmer_Ridge=p_comb,
    )


def main():
    global DATA_DIR, PRED_DIR, OUT
    ap = argparse.ArgumentParser(description="Run same-protocol public non-PLM baselines.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--pred-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    DATA_DIR, PRED_DIR, OUT = args.data_dir, args.pred_dir, args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)

    gdpa = pd.read_csv(DATA_DIR / "gdpa1_train.csv")
    gdpa["cluster"] = gdpa["fv_sha256"]
    she = pd.read_csv(DATA_DIR / "shehata_features.csv").merge(
        pd.read_csv(DATA_DIR / "shehata_labels.csv"), on="sample_id", validate="1:1"
    )
    she310 = she[she["near"] == 0].reset_index(drop=True)
    panel = pd.read_csv(DATA_DIR / "aintibody_panel.csv")
    panel = panel[panel["available"] == 1].reset_index(drop=True)
    scored4 = pd.read_csv(PRED_DIR / "aintibody_scored.csv")
    oof1 = pd.read_csv(PRED_DIR / "gdpa1_oof.csv")

    X_gd = fv_biophys(gdpa)
    X_sh = fv_biophys(she310)
    X_ext = fv_biophys(panel)

    gd_valid = gdpa["hic"].notna().to_numpy()
    y_gd = gdpa["hic"].to_numpy()
    y_sh = she310["hic"].to_numpy()

    # Zero-shot rules (no training)
    gd_preds = {
        "Rule_GRAVY": X_gd[:, 81],          # mean Fv Kyte-Doolittle GRAVY
        "Rule_WimleyWhite": X_gd[:, 82],    # mean Fv Wimley-White hydrophobicity
    }
    ext_preds = {
        "Rule_GRAVY": X_ext[:, 81],
        "Rule_WimleyWhite": X_ext[:, 82],
    }

    for tag in ("D0", "D310"):
        for base in ("BioPhys_Ridge", "BioPhys_GBR", "Kmer_Ridge", "BioPhys_Kmer_Ridge"):
            gd_preds[f"{tag}_{base}"] = np.full(len(gdpa), np.nan)
            ext_preds[f"{tag}_{base}"] = np.zeros(len(panel), float)

    for f in range(5):
        te_mask = (gdpa["fold"].to_numpy() == f)
        tr_gd = (~te_mask) & gd_valid

        # D0: GDPa1 only
        res0 = fit_predict_fold(
            X_gd[tr_gd], np.vstack([X_gd[te_mask], X_ext]),
            gdpa.loc[tr_gd, "vh"].tolist(), gdpa.loc[tr_gd, "vl"].tolist(),
            gdpa.loc[te_mask, "vh"].tolist() + panel["vh"].tolist(),
            gdpa.loc[te_mask, "vl"].tolist() + panel["vl"].tolist(),
            y_gd[tr_gd], np.zeros(tr_gd.sum(), int),
        )
        n_te = int(te_mask.sum())
        for base, arr in res0.items():
            gd_preds[f"D0_{base}"][te_mask] = arr[:n_te]
            ext_preds[f"D0_{base}"] += arr[n_te:] / 5.0

        # D310: GDPa1 + Shehata 310
        res310 = fit_predict_fold(
            np.vstack([X_gd[tr_gd], X_sh]), np.vstack([X_gd[te_mask], X_ext]),
            gdpa.loc[tr_gd, "vh"].tolist() + she310["vh"].tolist(),
            gdpa.loc[tr_gd, "vl"].tolist() + she310["vl"].tolist(),
            gdpa.loc[te_mask, "vh"].tolist() + panel["vh"].tolist(),
            gdpa.loc[te_mask, "vl"].tolist() + panel["vl"].tolist(),
            np.concatenate([y_gd[tr_gd], y_sh]),
            np.concatenate([np.zeros(tr_gd.sum(), int), np.ones(len(she310), int)]),
        )
        for base, arr in res310.items():
            gd_preds[f"D310_{base}"][te_mask] = arr[:n_te]
            ext_preds[f"D310_{base}"] += arr[n_te:] / 5.0

    # Assemble GDPa1 table including Phase 3 primary models for paired cluster-bootstrap contrasts
    p3_models = ["D0_A", "D0_B", "D310_A", "D310_B", "D310_B2", "D310_C"]
    gd_rows = []
    for m, arr in gd_preds.items():
        tmp = gdpa[["sample_id", "fold", "isotype", "cluster", "hic"]].copy()
        tmp["model"] = m
        tmp["pred"] = arr
        gd_rows.append(tmp)
    p3_gd = oof1[(oof1["arm"] == "equal") & (oof1["rep"] == 0) & (oof1["n"].isin([0, 310]))].copy()
    p3_gd["model"] = "D" + p3_gd["n"].astype(str) + "_" + p3_gd["model"].astype(str)
    p3_gd = p3_gd[p3_gd["model"].isin(p3_models)][["sample_id", "model", "pred"]].merge(
        gdpa[["sample_id", "fold", "isotype", "cluster", "hic"]], on="sample_id", validate="m:1"
    )
    gd_all = pd.concat(gd_rows + [p3_gd], ignore_index=True)

    # Assemble AIntibody external table including Phase 3 primary models
    ext_meta = scored4[["sample_id", "bucket", "hic", "strict", "cluster"]].drop_duplicates(["sample_id", "bucket"])
    ext_rows = []
    for m, arr in ext_preds.items():
        p_df = pd.DataFrame({"sample_id": panel["sample_id"], "model": m, "pred": arr})
        ext_rows.append(ext_meta.merge(p_df, on="sample_id", validate="m:1"))
    p3_ext = scored4[scored4["model"].isin(p3_models + ["M6"])][
        ["sample_id", "bucket", "hic", "strict", "cluster", "model", "pred"]
    ]
    ext_all = pd.concat(ext_rows + [p3_ext], ignore_index=True)

    contrasts = [
        ("D310_A", "D310_BioPhys_Ridge"),
        ("D310_B", "D310_BioPhys_Ridge"),
        ("D310_A", "D310_Kmer_Ridge"),
        ("D310_B", "D310_Kmer_Ridge"),
        ("D310_A", "D310_BioPhys_Kmer_Ridge"),
        ("D310_B", "D310_BioPhys_Kmer_Ridge"),
        ("D310_A", "D310_BioPhys_GBR"),
        ("D310_A", "Rule_WimleyWhite"),
        ("D310_BioPhys_Ridge", "D0_BioPhys_Ridge"),
        ("D310_Kmer_Ridge", "D0_Kmer_Ridge"),
        ("D310_BioPhys_Kmer_Ridge", "D0_BioPhys_Kmer_Ridge"),
    ]
    gd_scores, gd_diff = evaluate_table(gd_all, "hic", external=False, contrasts=contrasts, reps=10000)
    ext_scores, ext_diff = evaluate_table(ext_all, "hic", external=True, contrasts=contrasts, reps=10000)

    all_scores = pd.concat([gd_scores, ext_scores], ignore_index=True)
    all_diff = pd.concat([gd_diff, ext_diff], ignore_index=True)
    all_scores.to_csv(OUT / "local_baselines_scores.csv", index=False)
    all_diff.to_csv(OUT / "local_baselines_contrasts.csv", index=False)

    # Print concise summary table (rho & hits)
    print("=== HISTORICAL TF-IDF SENSITIVITY ANALYSIS ===")
    s_gd = gd_scores[(gd_scores["subset"] == "all") & (gd_scores["metric"] == "rho")].set_index("model")
    s_ig = gd_scores[(gd_scores["subset"] == "IgG1") & (gd_scores["metric"] == "rho")].set_index("model")
    s_ex = ext_scores[(ext_scores["subset"] == "unique_bucket") & (ext_scores["metric"] == "rho")].set_index("model")
    s_ex_h = ext_scores[(ext_scores["subset"] == "unique_bucket") & (ext_scores["metric"] == "hits")].set_index("model")
    order = [
        "Rule_GRAVY", "Rule_WimleyWhite",
        "D0_BioPhys_Ridge", "D310_BioPhys_Ridge",
        "D0_BioPhys_GBR", "D310_BioPhys_GBR",
        "D0_Kmer_Ridge", "D310_Kmer_Ridge",
        "D0_BioPhys_Kmer_Ridge", "D310_BioPhys_Kmer_Ridge",
        "D0_A", "D0_B", "D310_A", "D310_B", "D310_B2", "D310_C",
    ]
    summary = []
    for m in order:
        if m not in s_gd.index:
            continue
        summary.append(dict(
            model=m,
            gdpa1_all_rho=round(s_gd.loc[m, "value"], 4),
            gdpa1_IgG1_rho=round(s_ig.loc[m, "value"], 4),
            ext_ub_rho=round(s_ex.loc[m, "value"], 4),
            ext_ub_ci=f"[{s_ex.loc[m, 'low']:.4f}, {s_ex.loc[m, 'high']:.4f}]",
            ext_ub_hits=round(s_ex_h.loc[m, "value"], 1),
        ))
    sum_df = pd.DataFrame(summary)
    sum_df.to_csv(OUT / "baseline_summary_table.csv", index=False)
    print(sum_df.to_string(index=False))

    print("\n=== KEY PAIRED CONTRASTS (SPEARMAN RHO, 10k CLUSTER BOOTSTRAP) ===")
    d_view = all_diff[(all_diff["metric"] == "rho") & (all_diff["subset"].isin(["all", "unique_bucket"]))].copy()
    d_view = d_view[~((d_view["eval_set"] == "external") & (d_view["subset"] == "all"))]
    print(d_view[["eval_set", "subset", "contrast", "value", "low", "high"]].to_string(index=False))


if __name__ == "__main__":
    main()
