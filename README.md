# Structure, Cross-Source Data, and Simplicity: What Actually Generalizes in Antibody Developability Prediction?

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-blue)](paper/main.pdf) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Platform-agnostic core modeling code, unified benchmark runner, OOD attribution analysis, and paper PDF for our study across **1,098 unique antibody Fvs** spanning **GDPa1**, **GDPa3**, **Shehata**, and **AIntibody**.

## Headline Results (49-pt BandedRidge, 20 Neural Seeds, 10k Paired Cluster Bootstrap)

| Model | GDPa1 5-Fold CV ($\rho$) | GDPa3 External HIC ($\rho$, 95% CI) | AIntibody External ($\rho$, 95% CI) | AIntibody Hits (/91) | Enrichment |
|---|---:|---:|---:|---:|---:|
| `Rule: GRAVY` (0-shot) | 0.172 | 0.194 [-0.051, 0.422] | 0.270 [0.120, 0.371] | 32 | 1.71× |
| `Rule: Wimley-White` (0-shot) | 0.194 | 0.458 [0.259, 0.623] | 0.577 [0.444, 0.668] | 51 | 2.60× |
| `BioPhys Ridge (+Shehata)` | 0.477 | 0.499 [0.302, 0.657] | 0.459 [0.361, 0.567] | 48 | 2.66× |
| `IgBert (GDPa1-only)` | 0.446 | 0.183 [-0.069, 0.413] | 0.360 [0.265, 0.493] | 42 | 2.11× |
| `IgBert (+Shehata)` | 0.504 | 0.525 [0.329, 0.689] | 0.525 [0.405, 0.615] | 51 | 2.66× |
| `AbLang-2 Seq-Only (GDPa1-only)` | 0.449 | 0.213 [-0.030, 0.437] | 0.401 [0.250, 0.486] | 32 | 1.82× |
| `AbLang-2 Seq-Only (+Shehata)` | 0.459 | 0.541 [0.346, 0.694] | 0.534 [0.363, 0.612] | 49 | 2.60× |
| `ESM-2 650M (GDPa1-only)` | 0.469 | 0.450 [0.251, 0.615] | 0.609 [0.503, 0.681] | 50 | 2.86× |
| `ESM-2 650M (+Shehata)` | 0.547 | 0.467 [0.270, 0.627] | 0.603 [0.489, 0.671] | 54 | 2.91× |
| `DualView-Net (GDPa1-only)` | 0.596 | 0.296 [0.063, 0.505] | 0.578 [0.461, 0.656] | 50 | 2.64× |
| `BandedRidge (GDPa1-only)` | 0.620 | 0.430 [0.228, 0.602] | 0.635 [0.522, 0.717] | 56 | 2.92× |
| `Hybrid-Blend (GDPa1-only)` | 0.630 | 0.354 [0.133, 0.546] | 0.627 [0.510, 0.707] | 53 | 2.73× |
| `DualView-Net (+Shehata)` | 0.616 | 0.616 [0.450, 0.741] | 0.614 [0.470, 0.685] | 54 | 2.76× |
| `Hybrid-Blend (+Shehata)` | **0.650** | **0.629 [0.458, 0.756]** | 0.664 [0.547, 0.732] | 57 | 2.91× |
| **`BandedRidge (+Shehata)`** | 0.644 | 0.627 [0.457, 0.754] | **0.677 [0.563, 0.744]** | **60** | **3.06×** |

- **Full Symmetric $T_{m2}$ Benchmark (GDPa1 CV $n=193$ & GDPa3 External $n=74$, nanoDSF)**: Simple isotype/$\kappa\text{-}\lambda$ category ridge (`Thermal-Cat`) achieves **0.411** on GDPa1 (strictly beating all 7 non-category models by +0.256 to +0.599) and **0.333 [0.109, 0.540]** on external GDPa3 (strictly beating `Thermal-3D` by +0.461, `IgBert` by +0.424, `BioPhys` by +0.411, `Thermal-Shared` by +0.399, and `AbLang-2` by +0.350).

## Quickstart (Platform-Agnostic CLI)

```bash
pip install -r requirements.txt

# 1. Run full multimodal benchmark, ablations, public PLM baselines, and 10k cluster bootstrap (~30 min on 1x GPU)
python src/benchmark/run_unified_benchmark.py \
    --data-dir ./data \
    --cache-dir ./cache \
    --out-dir ./results

# 2. Run CPU non-PLM baselines
python src/baselines/local_baselines.py \
    --data-dir ./data \
    --pred-dir ./results \
    --out-dir ./outputs

# 3. Run OOD error attribution and label-free linear-neural disagreement analysis
python src/analysis/ood_analysis.py \
    --data-dir ./data \
    --pred-dir ./results \
    --out-dir ./outputs
```

## Paper-to-Code Identifier Mapping

| Paper Model Name | Code Identifier | Description |
|---|---|---|
| `BandedRidge (GDPa1-only / +Shehata)` | `D0_BandedRidge`, `D310_BandedRidge`, `M5_A` | Dual banded ridge (49-pt CV) on AbLang-2 + dual-view 3D + linear metadata |
| `DualView-Net (GDPa1-only / +Shehata)` | `D0_DualViewNet`, `D310_DualViewNet`, `B2` | Masked Conv1d + 3D View MLP + gated dual-view neural network (20 seeds) |
| `Hybrid-Blend (GDPa1-only / +Shehata)` | `D0_HybridBlend`, `D310_HybridBlend`, `M5_B` | 50/50 average of `BandedRidge` and `DualView-Net` |
| `Hybrid-Local` | `D0_HybridLocal`, `D310_HybridLocal`, `M5_C` | `BandedRidge` + cross-fitted local CDR/FR residual head |
| `Hybrid-Calib` | `D310_HybridCalib`, `M6` | `BandedRidge` + source-calibrated single-task HIC network |
| `Hybrid-ResidAux` | `D310_HybridResidAux`, `M7` | Nested-CV category-debiased residual-auxiliary multi-task network |
| `Struct-Only` | `M3` | Gated 3D-only structural neural model |
| `Abl-Solo / Reweight / CatProxy / Permute` | `E1`, `E2`, `E3`, `E4` | Dual-task mechanistic ablation controls (50 within-class permutations) |
| `Thermal-Cat / Resid / 3D / Shared` | `T1`, `T3`, `T2`, `shared_tm` | Endpoint-specific vs. shared $T_{m2}$ models |

## Repository Structure (Core Code & Paper PDF Only)

```text
.
├── paper/
│   └── main.pdf        # Full English paper (15 pages, incl. Appendix B)
└── src/
    ├── benchmark/      # Platform-agnostic unified benchmark CLI (run_unified_benchmark.py)
    ├── modeling/       # DualView-Net (fit.py, network.py), BandedRidge & ablations (models3.py, m7.py), bootstrap
    ├── baselines/      # CPU non-PLM baseline runner (local_baselines.py)
    └── analysis/       # OOD mechanism attribution & label-free disagreement detector (ood_analysis.py)
```

## Upstream Data Access

No datasets or result tables are distributed in this repository. Please obtain the raw datasets directly under their respective licenses:
- **GDPa1 & GDPa3**: Ginkgo Datapoints Antibody Developability Competition (`ginkgobioworks/abdev-benchmark`)
- **Shehata**: Shehata et al., *Cell Reports* 2019 (DOI: `10.1016/j.celrep.2019.08.056`)
- **AIntibody**: Erasmus et al., *Nature Biotechnology* 2026, Dataset 3 (DOI: `10.1038/s41587-026-03238-6`)
