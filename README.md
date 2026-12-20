# Structure, Cross-Source Data, and Simplicity: Conditional Drivers of Generalization in Antibody Developability Prediction

[![Paper PDF (V3.2)](https://img.shields.io/badge/Paper-V3.2_PDF-blue)](paper/main.pdf) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Core platform-agnostic modeling code, leakage-free revision benchmark, matched-ensemble permutation test, diagnostics, offline unit tests, and the **V3.2 English manuscript PDF** ([paper/main.pdf](paper/main.pdf)) spanning **1,098 cohort rows (1,097 unique VH/VL pairs)** across **GDPa1**, **GDPa3**, **Shehata**, and **AIntibody**.

## V3.2 Revision Alignment

The PDF ([paper/main.pdf](paper/main.pdf)) and code below are fully synchronized under the V3.2 revision protocol:

- **Cohort accounting & chronology**: 1,098 cohort rows and 1,097 distinct VH/VL pairs (GDPa1: 246 rows / 245 unique Fvs, 242 HIC, 193 $T_{m2}$; Shehata: 328 total, 310 expansion; GDPa3: 80 Fvs, 79 HIC [40$\kappa$/39$\lambda$], 74 $T_{m2}$ [37$\kappa$/37$\lambda$]; AIntibody: 444 unique Fvs, 443 single-bucket HIC [100% $\kappa$]). Only original locked Phase 2/3 exports precede label unsealing; all post-unsealing public baselines, GDPa3 analyses, source-vs.-scale decompositions, and revision recalculations are retrospective evaluations.
- **Leakage-free baselines & direct structural ablation**: Count-based 3-mer vocabularies (top 2,000, count-descending / lexicographic tie-break) are fitted strictly inside each inner and outer training split. `AbLang-2 Seq-Only` and `AbLang-2 PlusGlobal` use identical whole-chain 960D AbLang-2 embeddings, shared LSQR Ridge grids, and whole-cluster inner folds, isolating direct global-3D gains (`PlusGlobal − SeqOnly`: **+0.146** `[+0.088, +0.202]` GDPa1, **+0.051** `[-0.003, +0.110]` GDPa3, **+0.106** `[+0.041, +0.208]` AIntibody under `+Shehata`).
- **Exact architecture implementation**: `BandedRidge` fits primal LSQR on standardized 9D global 3D descriptors and scaled whole-chain embeddings (`[S, r*Z]`), with **no separate metadata columns**. `DualView-Net` injects isotype/VL metadata linearly into its sequence baseline. `Hybrid-Local` uses a **fixed unit gate** (`gate = 1`) in its executed `local` branch. `Gated-3D (M3)` receives sequence baseline and metadata in addition to structural descriptors.
- **Formal matched-ensemble $T_{m2}$ permutation test**: Using identical 20-seed ensembles on both observed (`0.650370`) and 50 within-stratum permutations (null mean `0.650056 ± 0.003565`, q2.5–97.5 `0.6436–0.6562`), 24/50 permutations $\ge$ observed yield one-sided empirical **$p = 25/51 = 0.4902$** (no detectable GDPa1 HIC gain from within-stratum $T_{m2}$ values; auxiliary-head mechanism unresolved).
- **Disagreement diagnostics, stability & $T_{m2}$ boundaries**: Full-cohort AIntibody disagreement–neural-error correlation ($n=443$, $\rho = 0.285$, unadjusted $p = 9.83\times 10^{-10}$) is reported separately from the descriptive top-quartile win fraction (`76/112 = 67.9%`). Coordinate-seed stability reports both mean per-repeat flip rate over 660 comparisons (`DualView-Net` `0.91%`, `M3` `1.21%`, $\Delta = +0.30$ pp, n.s.) and doubly-unchanged pairs (`96.3%–100%` on middle gaps `[0.05, 0.15)`, `100%` on large gaps $\ge 0.15$). On IgG1-only GDPa3 $T_{m2}$ ($n=74$), `Thermal-Cat` ($\rho = 0.333$) outputs only two discrete $\kappa/\lambda$ values.

## Headline V3.2 Revision Results (`+Shehata`, 10k Paired Cluster Bootstrap)

| Model | GDPa1 CV $\rho$ (95% CI) | GDPa3 HIC $\rho$ (95% CI) | AIntibody $\rho$ (95% CI) | Hits (/91) | Enrichment |
|---|---:|---:|---:|---:|---:|
| `Rule: GRAVY` (0-shot) | 0.172 [0.042, 0.295] | 0.194 [-0.057, 0.431] | 0.270 [0.117, 0.368] | 32 | 1.71× |
| `Rule: Wimley-White` (0-shot) | 0.193 [0.060, 0.317] | 0.458 [0.255, 0.631] | 0.577 [0.448, 0.667] | 51 | 2.60× |
| `3-mer Ridge (+Shehata)` | 0.376 [0.254, 0.477] | 0.346 [0.119, 0.535] | 0.219 [0.090, 0.328] | 35 | 1.87× |
| `BioPhys Ridge (+Shehata)` | 0.476 [0.365, 0.565] | 0.503 [0.306, 0.662] | 0.461 [0.363, 0.570] | 48 | 2.66× |
| `BioPhys+3-mer Ridge (+Shehata)` | 0.528 [0.418, 0.611] | 0.482 [0.273, 0.648] | 0.406 [0.266, 0.497] | 45 | 2.42× |
| `IgBert (+Shehata)` | 0.514 [0.402, 0.602] | 0.528 [0.328, 0.689] | 0.519 [0.392, 0.608] | 50 | 2.62× |
| `AbLang-2 Seq-Only (+Shehata)` | 0.459 [0.339, 0.556] | 0.579 [0.400, 0.718] | 0.534 [0.361, 0.614] | 49 | 2.60× |
| `AbLang-2 PlusGlobal (+Shehata)` | 0.604 [0.499, 0.680] | **0.630 [0.463, 0.757]** | 0.640 [0.503, 0.707] | 56 | 2.93× |
| `ESM-2 650M (+Shehata)` | 0.544 [0.435, 0.627] | 0.470 [0.269, 0.628] | 0.602 [0.489, 0.672] | 54 | 2.91× |
| `DualView-Net (+Shehata)` | 0.616 [0.515, 0.691] | 0.616 [0.451, 0.740] | 0.614 [0.467, 0.685] | 54 | 2.76× |
| `Hybrid-Blend (+Shehata)` | **0.650 [0.554, 0.718]** | 0.629 [0.460, 0.756] | 0.664 [0.547, 0.732] | 57 | 2.91× |
| **`BandedRidge (+Shehata)`** | 0.644 [0.545, 0.712] | 0.627 [0.462, 0.754] | **0.677 [0.562, 0.745]** | **60** | **3.06×** |

## Run the Code

Use Python 3.11 or 3.12. The offline unit tests generate synthetic inputs and require no assay files or downloaded model weights.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/benchmark/revision.py fit --data-dir data --out-dir results/cpu
python src/benchmark/revision.py score --data-dir data --out-dir results/cpu --boot-reps 10000
```

The last two commands need authorized tables described below. The first fit requires no external assay labels. Scoring verifies prediction hashes; a changed run fingerprint requires a fresh output directory.

| Input in `data/` | Required fields |
|---|---|
| `gdpa1_train.csv` | `sample_id, fv_sha256, vh, vl, isotype, light_isotype, fold` (0–4), `hic, tm2` |
| `shehata_features.csv` | `sample_id, fv_sha256, vh, vl, isotype, light_isotype, cluster, near` (0 retains), `fold` |
| `shehata_labels.csv` | `sample_id, hic` |
| `gdpa3_panel.csv` | `sample_id, fv_sha256, vh, vl, isotype, light_isotype` |
| `aintibody_panel.csv` | same panel fields plus `available` (1 retains), `vh_type, vl_type` |
| `gdpa3_labels.csv` | `sample_id, fv_sha256, hic, tm2`, optional `near` for sensitivity analysis |
| `aintibody_scoring.csv` | `sample_id, bucket, cluster, hic` (one median per sample and bucket) |
| `anchors.csv` (optional) | `benchmark, sample_id, D310_BandedRidge, D310_HybridBlend, D310_DualViewNet` (`gdpa1_cv`, `gdpa3_ext`, `aintibody_ext`; fixed reference predictions) |

Use `IgG1, IgG2, IgG4` and `Kappa, Lambda` labels. HIC is evaluated within folds or AIntibody buckets (macro-averaged $\rho$, summed hits); bootstrap intervals condition on saved predictions without multiplicity adjustment. Raw hydropathy rules do not receive MAE.

## Additional Analyses

```bash
python src/benchmark/revision.py fit --data-dir data --out-dir results/cached --cache-dir cache
python src/benchmark/revision.py score --data-dir data --out-dir results/cached
python src/benchmark/revision.py permutation --data-dir data --cache-dir cache --out-dir results/pilot --seeds 1 --perms 1
python src/benchmark/revision.py permutation --data-dir data --cache-dir cache --out-dir results/formal --seeds 20 --perms 50
python src/benchmark/diagnostics.py --data-dir data --out-dir results/diagnostics
```

The cached correction uses `data/shehata_inputs.npz` and `cache/{gdpa1,gdpa3,aintibody}/{seq,views}/`. The optional `--plm` fit flag extracts ESM-2 650M and IgBert jointly for all panels. `diagnostics.py` verifies branch-disagreement statistics and coordinate-seed flip rates from `anchors.csv`, `aintibody_scoring.csv`, and `views.csv`.

## Extended Multimodal Benchmark

```bash
python src/benchmark/run_unified_benchmark.py --data-dir data --cache-dir cache --out-dir results/extended
python src/analysis/ood_analysis.py --data-dir data --pred-dir results/extended --out-dir outputs
```

## Paper-to-Code Identifier Mapping

| Paper Model Name | Code Identifier | Description |
|---|---|---|
| `BandedRidge (GDPa1-only / +Shehata)` | `D0_BandedRidge`, `D310_BandedRidge`, `M5_A` | Primal LSQR banded ridge (49-pt CV) on `[S, r*Z]` (9D global 3D + 960D AbLang-2; no separate metadata columns) |
| `DualView-Net (GDPa1-only / +Shehata)` | `D0_DualViewNet`, `D310_DualViewNet`, `B2` | Masked Conv1d + 3D View MLP + gated dual-view neural network (20 seeds; linear metadata in sequence baseline) |
| `Hybrid-Blend (GDPa1-only / +Shehata)` | `D0_HybridBlend`, `D310_HybridBlend`, `M5_B` | 50/50 average of `BandedRidge` and `DualView-Net` |
| `Hybrid-Local` | `D0_HybridLocal`, `D310_HybridLocal`, `M5_C` | `BandedRidge` + cross-fitted local CDR/FR residual head (fixed unit gate `gate = 1`) |
| `Hybrid-Calib` | `D310_HybridCalib`, `M6` | `BandedRidge` + source-calibrated single-task HIC network |
| `Hybrid-ResidAux` | `D310_HybridResidAux`, `M7` | Nested-CV category-debiased residual-auxiliary multi-task network |
| `Gated-3D (M3)` | `M3` | Gated 3D-view neural model (also receives sequence baseline + metadata) |
| `AbLang-2 Seq-Only / PlusGlobal` | `ablang2_seqonly`, `ablang2_plusglobal` | Controlled linear ridge ablation on unified two-chain AbLang-2 embeddings (`±` 9D global 3D) |
| `Abl-Solo / Reweight / CatProxy / Permute` | `E1`, `E2`, `E3`, `E4` | Dual-task mechanistic ablation controls (matched 20-seed 50 within-stratum permutations, $p=0.4902$) |
| `Thermal-Cat / Resid / 3D / Shared` | `T1`, `T3`, `T2`, `shared_tm` | Endpoint-specific vs. shared $T_{m2}$ models |

## Upstream Data Access

No datasets or result tables are distributed in this repository. Please obtain the raw datasets directly under their respective licenses:
- **GDPa1 & GDPa3**: Ginkgo Datapoints Antibody Developability Competition (`ginkgobioworks/abdev-benchmark`)
- **Shehata**: Shehata et al., *Cell Reports* 2019 (DOI: `10.1016/j.celrep.2019.08.056`)
- **AIntibody**: Erasmus et al., *Nature Biotechnology* 2026, Dataset 3 (DOI: `10.1038/s41587-026-03238-6`)
