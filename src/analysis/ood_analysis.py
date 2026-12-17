"""Platform-agnostic OOD error & mechanism attribution analysis.

Accepts standard --data-dir, --pred-dir, and --out-dir CLI arguments (tabular statistics only, no plotting).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
import argparse
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "modeling"))
from evaluate2 import estimate as base_estimate

DATA_DIR = Path("data")
PRED_DIR = Path("results")
OUT = Path("outputs")

# Standard physicochemical scales
KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
# Wimley-White octanol-interface hydrophobicity (reversed sign so higher = more hydrophobic)
WW = {
    "W": 1.85, "F": 1.13, "Y": 0.94, "L": 0.56, "I": 0.31, "C": 0.24, "M": 0.23,
    "V": -0.07, "P": -0.45, "T": -0.14, "S": -0.13, "A": -0.17, "G": -0.01,
    "N": -0.42, "Q": -0.58, "H": -0.96, "K": -0.99, "R": -0.81, "D": -1.23, "E": -2.02,
}
AROMATIC = set("FWY")
POS = set("KR")
NEG = set("DE")


def kmers(seq: str, k: int = 4) -> set:
    s = str(seq).strip().upper()
    if len(s) < k:
        return {s} if s else set()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def max_nn_sim(q_vh: set, q_vl: set, pool_vh: list, pool_vl: list):
    best_max = 0.0
    best_mean = 0.0
    best_vh = 0.0
    best_vl = 0.0
    for pvh, pvl in zip(pool_vh, pool_vl):
        svh = jaccard(q_vh, pvh)
        svl = jaccard(q_vl, pvl)
        m = max(svh, svl)
        avg = 0.5 * (svh + svl)
        if m > best_max:
            best_max = m
        if avg > best_mean:
            best_mean = avg
        if svh > best_vh:
            best_vh = svh
        if svl > best_vl:
            best_vl = svl
    return best_vh, best_vl, best_mean, best_max


def seq_props(vh: str, vl: str) -> dict:
    vh = str(vh).strip().upper()
    vl = str(vl).strip().upper()
    fv = vh + vl
    n_vh, n_vl, n_fv = max(len(vh), 1), max(len(vl), 1), max(len(fv), 1)
    q_vh = sum(1.0 for c in vh if c in POS) + 0.1 * sum(1.0 for c in vh if c == "H") - sum(1.0 for c in vh if c in NEG)
    q_vl = sum(1.0 for c in vl if c in POS) + 0.1 * sum(1.0 for c in vl if c == "H") - sum(1.0 for c in vl if c in NEG)
    return dict(
        vh_len=len(vh),
        vl_len=len(vl),
        fv_len=len(fv),
        gravy_fv=sum(KD.get(c, 0.0) for c in fv) / n_fv,
        gravy_vh=sum(KD.get(c, 0.0) for c in vh) / n_vh,
        ww_fv=sum(WW.get(c, 0.0) for c in fv) / n_fv,
        aromatic_fv=sum(1.0 for c in fv if c in AROMATIC) / n_fv,
        aromatic_vh=sum(1.0 for c in vh if c in AROMATIC) / n_vh,
        net_charge_fv=q_vh + q_vl,
        net_charge_vh=q_vh,
        charge_asym=abs(q_vh - q_vl),
    )


def boot_rho_diff(y, p_a, p_b, clusters, reps=5000, seed=20261215):
    """Paired cluster-bootstrap Spearman rho for A, B, and A - B."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    p_a = np.asarray(p_a, float)
    p_b = np.asarray(p_b, float)
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    members = [np.flatnonzero(cl == u) for u in uniq]
    vals_a = np.empty(reps + 1)
    vals_b = np.empty(reps + 1)
    vals_a[0] = spearmanr(y, p_a).statistic
    vals_b[0] = spearmanr(y, p_b).statistic
    for r in range(1, reps + 1):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        ix = np.concatenate([members[d] for d in draw])
        vals_a[r] = spearmanr(y[ix], p_a[ix]).statistic
        vals_b[r] = spearmanr(y[ix], p_b[ix]).statistic
    return (
        base_estimate(vals_a),
        base_estimate(vals_b),
        base_estimate(vals_a - vals_b),
    )


def main():
    global DATA_DIR, PRED_DIR, OUT
    ap = argparse.ArgumentParser(description="Run OOD error and mechanism attribution analysis.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--pred-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    DATA_DIR, PRED_DIR, OUT = args.data_dir, args.pred_dir, args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)

    gdpa = pd.read_csv(DATA_DIR / "gdpa1_train.csv")
    she = pd.read_csv(DATA_DIR / "shehata_features.csv").merge(
        pd.read_csv(DATA_DIR / "shehata_labels.csv"), on="sample_id", validate="1:1"
    )
    she310 = she[she["near"] == 0].reset_index(drop=True)
    panel = pd.read_csv(DATA_DIR / "aintibody_panel.csv")
    panel = panel[panel["available"] == 1].reset_index(drop=True)
    scored = pd.read_csv(PRED_DIR / "aintibody_scored.csv")

    # Unique-bucket AIntibody cohort (n = 443, primary external evaluation set)
    ub = scored[scored.groupby("sample_id")["bucket"].transform("nunique") == 1].copy()
    piv = ub.pivot_table(index=["sample_id", "bucket", "hic", "strict", "cluster", "family"],
                         columns="model", values="pred").reset_index()
    assert len(piv) == 443, f"Expected 443 unique_bucket rows, got {len(piv)}"
    piv = piv.merge(panel[["sample_id", "vh", "vl", "vh_type", "vl_type"]], on="sample_id", validate="1:1")

    # 1. Compute sequence nearest-neighbor similarities (4-mer Jaccard) & biophysical properties
    gd_vh = [kmers(s) for s in gdpa["vh"]]
    gd_vl = [kmers(s) for s in gdpa["vl"]]
    sh_vh = [kmers(s) for s in she310["vh"]]
    sh_vl = [kmers(s) for s in she310["vl"]]

    nn_rows = []
    prop_rows = []
    for r in piv.itertuples():
        qvh, qvl = kmers(r.vh), kmers(r.vl)
        g_vh, g_vl, g_mean, g_max = max_nn_sim(qvh, qvl, gd_vh, gd_vl)
        s_vh, s_vl, s_mean, s_max = max_nn_sim(qvh, qvl, sh_vh, sh_vl)
        c_mean = max(g_mean, s_mean)
        c_max = max(g_max, s_max)
        nn_rows.append(dict(
            nn_gdpa_vh=g_vh, nn_gdpa_vl=g_vl, nn_gdpa_mean=g_mean, nn_gdpa_max=g_max,
            nn_she_vh=s_vh, nn_she_vl=s_vl, nn_she_mean=s_mean, nn_she_max=s_max,
            nn_comb_mean=c_mean, nn_comb_max=c_max,
            nn_gain_mean=c_mean - g_mean,
            nn_gain_max=c_max - g_max,
            shehata_closer=int(s_mean > g_mean),
        ))
        prop_rows.append(seq_props(r.vh, r.vl))
    meta = pd.concat([piv.drop(columns=["vh", "vl"]), pd.DataFrame(nn_rows), pd.DataFrame(prop_rows)], axis=1)

    # Compute biophysical distributions for GDPa1 and Shehata310
    gd_props = pd.DataFrame([seq_props(r.vh, r.vl) for r in gdpa.itertuples()])
    sh_props = pd.DataFrame([seq_props(r.vh, r.vl) for r in she310.itertuples()])

    # Table 1: Domain shift summary (GDPa1 vs Shehata310 vs AIntibody overall & per bucket)
    shift_cols = ["vh_len", "vl_len", "gravy_fv", "ww_fv", "aromatic_fv", "net_charge_fv", "charge_asym"]
    shift_rows = []
    for name, df_p in [("GDPa1 (n=246)", gd_props), ("Shehata_310 (n=310)", sh_props),
                       ("AIntibody_all (n=443)", meta[shift_cols])]:
        row = dict(cohort=name, n=len(df_p))
        for c in shift_cols:
            row[f"{c}_mean"] = df_p[c].mean()
            row[f"{c}_sd"] = df_p[c].std()
        shift_rows.append(row)
    for bkt, grp in meta.groupby("bucket"):
        row = dict(cohort=f"AIntibody_{bkt}", n=len(grp))
        for c in shift_cols:
            row[f"{c}_mean"] = grp[c].mean()
            row[f"{c}_sd"] = grp[c].std()
        row["nn_gdpa_mean"] = grp["nn_gdpa_mean"].mean()
        row["nn_she_mean"] = grp["nn_she_mean"].mean()
        row["nn_comb_mean"] = grp["nn_comb_mean"].mean()
        row["shehata_closer_frac"] = grp["shehata_closer"].mean()
        shift_rows.append(row)
    domain_shift = pd.DataFrame(shift_rows)
    domain_shift.to_csv(OUT / "domain_shift.csv", index=False)

    # Within-bucket percentile rank errors for each model
    models = ["D0_A", "D0_B", "D0_B2", "D0_C", "D310_A", "D310_B", "D310_B2", "D310_C", "M6"]
    for m in models:
        meta[f"rerr_{m}"] = np.nan
    for bkt, idx in meta.groupby("bucket").groups.items():
        sub = meta.loc[idx]
        y_rank = sub["hic"].rank(pct=True)
        for m in models:
            p_rank = sub[m].rank(pct=True)
            meta.loc[idx, f"rerr_{m}"] = (p_rank - y_rank).abs()

    # Table 2: Novelty-stratified performance (tertiles of nn_gdpa_mean AND shehata_closer split)
    meta["gdpa_sim_bin"] = pd.qcut(meta["nn_gdpa_mean"], 3, labels=["Far_OOD (low sim)", "Mid_OOD", "Near_ID (high sim)"])
    strata_rows = []
    for scheme, col in [("gdpa_sim_tertile", "gdpa_sim_bin"), ("shehata_closer", "shehata_closer")]:
        for grp_val, grp in meta.groupby(col, observed=False):
            # Macro-average across buckets present (only buckets with >= 5 samples in stratum)
            # Also compute pooled within-bucket rank-normalized Spearman rho (exact bucket-controlled global rho)
            y_norm = grp.groupby("bucket")["hic"].transform(lambda s: s.rank(pct=True))
            row = dict(scheme=scheme, stratum=str(grp_val), n=len(grp),
                       mean_nn_gdpa=grp["nn_gdpa_mean"].mean(),
                       mean_nn_comb=grp["nn_comb_mean"].mean(),
                       mean_nn_gain=grp["nn_gain_mean"].mean())
            for m in ["D0_A", "D0_B", "D0_B2", "D310_A", "D310_B", "D310_B2", "D310_C", "M6"]:
                p_norm = grp.groupby("bucket")[m].transform(lambda s: s.rank(pct=True))
                row[f"rho_{m}"] = spearmanr(y_norm, p_norm).statistic
                row[f"rerr_{m}"] = grp[f"rerr_{m}"].mean()
            row["delta_D310B_D0B"] = row["rho_D310_B"] - row["rho_D0_B"]
            row["delta_D310A_D0A"] = row["rho_D310_A"] - row["rho_D0_A"]
            row["delta_D310A_D310B"] = row["rho_D310_A"] - row["rho_D310_B"]
            row["delta_D310A_D310B2"] = row["rho_D310_A"] - row["rho_D310_B2"]
            # Paired cluster bootstrap on bucket-rank-normalized y for key contrasts
            pA = grp.groupby("bucket")["D310_A"].transform(lambda s: s.rank(pct=True))
            pB = grp.groupby("bucket")["D310_B"].transform(lambda s: s.rank(pct=True))
            p0B = grp.groupby("bucket")["D0_B"].transform(lambda s: s.rank(pct=True))
            _, _, d_ab = boot_rho_diff(y_norm, pA, pB, grp["cluster"], reps=3000)
            _, _, d_310 = boot_rho_diff(y_norm, pB, p0B, grp["cluster"], reps=3000)
            row["D310A_minus_D310B_low"] = d_ab["low"]
            row["D310A_minus_D310B_high"] = d_ab["high"]
            row["D310B_minus_D0B_low"] = d_310["low"]
            row["D310B_minus_D0B_high"] = d_310["high"]
            strata_rows.append(row)
    novelty_strata = pd.DataFrame(strata_rows)
    novelty_strata.to_csv(OUT / "novelty_strata.csv", index=False)

    # Table 3: Linear vs Neural branch decomposition across GDPa1 internal CV & all 5 AIntibody buckets
    oof1 = pd.read_csv(PRED_DIR / "gdpa1_oof.csv")
    gd_oof = oof1[(oof1["arm"] == "equal") & (oof1["rep"] == 0) & (oof1["n"].isin([0, 310]))].copy()
    gd_oof["mkey"] = "D" + gd_oof["n"].astype(str) + "_" + gd_oof["model"].astype(str)
    gd_piv = gd_oof.pivot(index="sample_id", columns="mkey", values="pred").reset_index().merge(
        gdpa[["sample_id", "fold", "hic"]], on="sample_id", validate="1:1"
    ).dropna(subset=["hic"])
    decomp_rows = []
    # GDPa1 internal 5-fold macro average
    r_gd = {m: np.mean([spearmanr(g["hic"], g[m]).statistic for _, g in gd_piv.groupby("fold")])
            for m in ["D0_A", "D0_B", "D0_B2", "D310_A", "D310_B", "D310_B2", "D310_C"]}
    decomp_rows.append(dict(
        cohort="GDPa1_internal_5fold", n=len(gd_piv),
        nn_gdpa_mean=np.nan, nn_she_mean=np.nan, shehata_closer_frac=np.nan,
        **{f"rho_{k}": v for k, v in r_gd.items()},
        linear_minus_neural=r_gd["D310_A"] - r_gd["D310_B2"],
        linear_minus_blend=r_gd["D310_A"] - r_gd["D310_B"],
        blend_gain_over_linear=r_gd["D310_B"] - r_gd["D310_A"],
        D310B_minus_D0B=r_gd["D310_B"] - r_gd["D0_B"],
    ))
    for bkt, g in meta.groupby("bucket"):
        rb = {m: spearmanr(g["hic"], g[m]).statistic
              for m in ["D0_A", "D0_B", "D0_B2", "D310_A", "D310_B", "D310_B2", "D310_C"]}
        decomp_rows.append(dict(
            cohort=f"AIntibody_{bkt}", n=len(g),
            nn_gdpa_mean=g["nn_gdpa_mean"].mean(),
            nn_she_mean=g["nn_she_mean"].mean(),
            shehata_closer_frac=g["shehata_closer"].mean(),
            **{f"rho_{k}": v for k, v in rb.items()},
            linear_minus_neural=rb["D310_A"] - rb["D310_B2"],
            linear_minus_blend=rb["D310_A"] - rb["D310_B"],
            blend_gain_over_linear=rb["D310_B"] - rb["D310_A"],
            D310B_minus_D0B=rb["D310_B"] - rb["D0_B"],
        ))
    # Overall AIntibody macro average across 5 buckets
    ext_only = pd.DataFrame(decomp_rows[1:])
    decomp_rows.append(dict(
        cohort="AIntibody_macro_5buckets", n=len(meta),
        nn_gdpa_mean=meta["nn_gdpa_mean"].mean(),
        nn_she_mean=meta["nn_she_mean"].mean(),
        shehata_closer_frac=meta["shehata_closer"].mean(),
        **{f"rho_{m}": ext_only[f"rho_{m}"].mean() for m in ["D0_A", "D0_B", "D0_B2", "D310_A", "D310_B", "D310_B2", "D310_C"]},
        linear_minus_neural=ext_only["linear_minus_neural"].mean(),
        linear_minus_blend=ext_only["linear_minus_blend"].mean(),
        blend_gain_over_linear=ext_only["blend_gain_over_linear"].mean(),
        D310B_minus_D0B=ext_only["D310B_minus_D0B"].mean(),
    ))
    branch_decomp = pd.DataFrame(decomp_rows)
    branch_decomp.to_csv(OUT / "branch_decomposition.csv", index=False)

    # Table 4: Biophysical & novelty drivers of OOD rank error and (rerr_D310_B - rerr_D310_A)
    meta["err_B_minus_A"] = meta["rerr_D310_B"] - meta["rerr_D310_A"]
    meta["err_B2_minus_A"] = meta["rerr_D310_B2"] - meta["rerr_D310_A"]
    meta["err_D0B_minus_D310B"] = meta["rerr_D0_B"] - meta["rerr_D310_B"]
    # Also compute branch disagreement
    for bkt, idx in meta.groupby("bucket").groups.items():
        sub = meta.loc[idx]
        meta.loc[idx, "branch_disagree"] = (sub["D310_A"].rank(pct=True) - sub["D310_B2"].rank(pct=True)).abs()

    driver_cols = [
        "nn_gdpa_mean", "nn_she_mean", "nn_comb_mean", "nn_gain_mean",
        "vh_len", "vl_len", "gravy_fv", "ww_fv", "aromatic_fv", "net_charge_fv", "charge_asym",
        "branch_disagree",
    ]
    driver_rows = []
    for target in ["rerr_D310_A", "rerr_D310_B", "rerr_D310_B2", "err_B_minus_A", "err_B2_minus_A", "err_D0B_minus_D310B"]:
        for feat in driver_cols:
            res = spearmanr(meta[feat], meta[target])
            driver_rows.append(dict(target=target, feature=feat, spearman_rho=res.statistic, p_value=res.pvalue))
    error_drivers = pd.DataFrame(driver_rows)
    error_drivers.to_csv(OUT / "error_drivers.csv", index=False)

    # Table 5: When A and B2 disagree strongly (top 25% disagreement), which branch is closer to truth?
    q75 = meta["branch_disagree"].quantile(0.75)
    high_dis = meta[meta["branch_disagree"] >= q75]
    dis_summary = pd.DataFrame([dict(
        subset="Top-25% branch disagreement (A vs B2)",
        n=len(high_dis),
        threshold=q75,
        mean_rerr_D310_A=high_dis["rerr_D310_A"].mean(),
        mean_rerr_D310_B2=high_dis["rerr_D310_B2"].mean(),
        mean_rerr_D310_B=high_dis["rerr_D310_B"].mean(),
        frac_A_beats_B2=(high_dis["rerr_D310_A"] < high_dis["rerr_D310_B2"]).mean(),
        mean_nn_gdpa_high_dis=high_dis["nn_gdpa_mean"].mean(),
        mean_nn_gdpa_rest=meta[meta["branch_disagree"] < q75]["nn_gdpa_mean"].mean(),
        mwu_p_nn_gdpa=mannwhitneyu(high_dis["nn_gdpa_mean"], meta[meta["branch_disagree"] < q75]["nn_gdpa_mean"]).pvalue,
    )])
    dis_summary.to_csv(OUT / "branch_disagreement.csv", index=False)

    print("=== OOD ANALYSIS COMPLETE ===")
    print("\n--- Branch Decomposition ---")
    print(branch_decomp[["cohort", "n", "rho_D310_A", "rho_D310_B", "rho_D310_B2", "linear_minus_blend", "D310B_minus_D0B"]].to_string(index=False))
    print("\n--- Novelty Strata ---")
    print(novelty_strata[["scheme", "stratum", "n", "rho_D0_B", "rho_D310_A", "rho_D310_B", "rho_D310_B2", "delta_D310A_D310B", "delta_D310B_D0B"]].to_string(index=False))
    print("\n--- High Branch Disagreement (Top 25%) ---")
    print(dis_summary.to_string(index=False))


if __name__ == "__main__":
    main()
