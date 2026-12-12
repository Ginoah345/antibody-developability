# Structure and sequence in antibody ranking

[Read the paper (PDF)](paper/antibody-ranking.pdf) · [Run the CPU example](example.py) · [Explore the estimators](gdpa/)

This repository accompanies *The Incremental Value of Sequence Embeddings for Structure-Based Antibody Ranking*. It contains the core model and evaluation code, an example with random inputs and numerical tests.

The study measures how much a paired antibody language model adds to nine descriptors of a predicted variable fragment. It compares structure alone with two ways of fitting the same structural and sequence features. Shared ridge uses one penalty. Banded ridge chooses the relative penalty for the 960-dimensional sequence block inside each training split.

## Main findings

| Assay and panel | Eligible antibodies | Structure only | Shared ridge | Banded ridge | Banded minus structure |
|---|---:|---:|---:|---:|---:|
| HIC · GDPa1 | 239 | 0.544 | 0.551 | 0.588 | +0.044 |
| HIC · GDPa3 | 74 | 0.453 | 0.253 | 0.371 | −0.081 |
| Tm2 · GDPa1 | 190 | 0.165 | 0.128 | 0.133 | −0.032 |
| Tm2 · GDPa3 | 69 | −0.103 | −0.177 | −0.142 | −0.039 |

HIC is hydrophobic interaction chromatography retention time. Tm2 is the second reported thermal transition. GDPa1 scores average five within-fold Spearman correlations. GDPa3 scores use the entire eligible panel. Differences are calculated before rounding.

For HIC, four GDPa1 folds favored banded ridge. The GDPa3 point estimate favored structure alone. The paired 95% bootstrap interval for the difference was [−0.253, 0.074]. GDPa3 had been examined previously, so these comparisons are exploratory. The paper also reports a nested LoRA search, three-seed ensembles, feature ablations and a comparison of two structure predictors.

## Cross-version results

The revised paper restores four GDPa3 controls from the original analysis. The HIC point estimates were highest for structure only (0.453), followed by aligned one-hot (0.379), banded ridge (0.371) and PCA64 plus structure (0.366). Banded minus one-hot was −0.008 with a paired 95% interval of [−0.235, 0.209]. None of the evaluated methods beat the structural HIC point estimate on GDPa3. The intervals do not establish a unique winner. All eight Tm2 estimates were negative with intervals spanning zero.

| Aggregate file | Contents |
|---|---|
| [Assay scores](paper/assay_scores.csv) | 97 combinations of endpoint, model and seed setting. GDPa1 mean Spearman and MAE, plus GDPa3 scores and pointwise intervals when available |
| [Fold scores](paper/fold_scores.csv) | All 485 outer-fold results, including negative differences visible by matching on fold |
| [Paired differences](paper/paired_differences.csv) | 20 contrasts. Differences are first minus second, computed from unrounded correlations on shared rows |
| [Coverage](paper/coverage.csv) | All available predictions versus the common complete cases for each of the six original baselines |

### Reading the tables

- `n` in the assay file counts eligible development records. `test_n` counts shared GDPa3 records. `test_source` identifies the original run (V1), follow-up (V2), matching runs (V1+V2) or an unscored combination. Missing scores are blank. The two versions share the same evaluation panel.
- `three_d`, `banded`, `equal_exact` and `frozen_3d` denote structure only, separate penalties, shared penalty with a dual solve and shared penalty with an iterative solver. `onehot`, `frozen` and `frozen_seq` use aligned indicators, frozen embeddings and embeddings plus eight chain statistics. `late` combines predictions. PCA names give the retained dimension and the optional structural block.
- In the score files, seed −1 is a single pipeline and −2 averages predictions across three seeds before ranking. Positive seeds identify individual fits. `v1_lora` is the original single fit. `head` and `lora` are the matched head and fixed adapter. `nested` is tuned LoRA, named `tuned_ensemble` in contrasts for the three-seed average. `expanded` is the wider seed-11 search. The original and tuned fits differ in both training and aggregation.
- The `igg1_` controls evaluate a smaller IgG1 subset. Compare them within that subset. Feature dropouts, permutations, seed fits and the widened search are diagnostics. They do not provide independent validation.
- The intervals use 10,000 paired row resamples per endpoint, conditional on fitted models. No multiplicity adjustment was applied. Contrast origins describe when each comparison was introduced. V1 roles refer to the original study. All GDPa3 findings in the follow-up are exploratory, including the post hoc one-hot comparisons.

## Quick start

Use Python 3.13 in a fresh environment. Run from the directory containing this README.

```bash
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

The example uses synthetic arrays, five outer folds and inner validation for penalty selection. It runs on CPU without downloading data or weights. Its output illustrates the API and will differ from the study results. The small adapter test skips when PyTorch is unavailable.

## Model code

| File | Purpose |
|---|---|
| [gdpa/ridge.py](gdpa/ridge.py) | Fold-specific standardization, separate penalties, shared penalty control, PCA and linear baselines |
| [gdpa/sequence.py](gdpa/sequence.py) | Aligned one-hot features, chain statistics and paired AbLang-2 mean pooling |
| [gdpa/adaptation.py](gdpa/adaptation.py) | Head-only and LoRA fits, fixed validation partition and configuration selection |
| [gdpa/descriptors.py](gdpa/descriptors.py) | Static surface and interface descriptors for existing IMGT-numbered H/L coordinates, rigid alignment and RMSD |
| [gdpa/metrics.py](gdpa/metrics.py) | Midrank Spearman correlations and paired bootstrap intervals |

For your own development data, call `example.compare(z, s, y, folds)`. Supply two finite matrices in the same row order, a one-dimensional target and nonnegative integer fold assignments. Use one endpoint at a time. Exclude held-out rows and use the same complete cases across models. The result contains one row per outer fold and three columns in the order structure, shared, banded.

The optional encoder environment is specified in [requirements-encoder.txt](requirements-encoder.txt). The original neural fits used a Colab L4, PyTorch 2.14.1 with CUDA 13.0 and the pinned [AbLang-2 revision](https://github.com/oxpig/AbLang2/tree/586af3083c32b5fb2f0a1c855f2ad4f1cad15ec3). Its loader retrieves weights separately. Encoder inputs use paired `vh` and `vl` columns. The adapter test uses a tiny synthetic encoder.

## Data and scope

- [Ginkgo benchmark at the study revision](https://github.com/ginkgobioworks/abdev-benchmark/tree/cc6d3b69afc92695445695345399d9c91b0d14a4) provides the GDPa1 development table and predefined folds.
- [GDPa3 release](https://huggingface.co/datasets/ginkgo-datapoints/GDPa3/blob/2e873f825fd9b589227136f52c54ede6643c082c/GDPa3_20260209.csv) is subject to the provider's access terms.

This is a model-focused release. Recreating the study also requires the source panels, the original inclusion masks, structure predictions and experiment orchestration. Raw dataset files, individual predictions, weights, cloud launchers and private archives are excluded.
