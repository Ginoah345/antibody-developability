# When Do Structural Descriptors Help Rank Antibodies?

[Read the paper (PDF)](manuscript/main.pdf) · [Results](#results) · [Model code](#model-code) · [Try the statistics](#try-the-statistics)

Can nine features of a predicted antibody structure improve ranking when only a few hundred measurements are available? This retrospective study compares six models on two assays using the Ginkgo antibody developability benchmark.

- **HIC** measures hydrophobic interaction chromatography retention time.
- **Tm2** is the second reported thermal transition in a nanoDSF assay.

Predictions and measurements are ranked in ascending order. Higher Spearman correlation indicates better agreement for either assay.

![External Spearman correlations with 95% bootstrap intervals for six models on HIC and Tm2. Structural descriptors alone have the highest HIC point estimate. All Tm2 intervals cross zero.](assets/performance.png)

## Model code

| Module | Where to start |
|---|---|
| [models.py](models.py) | `PairedAbLang`, `ridge_predict` and `lora_predict` implement paired-chain pooling, nested ridge selection and low-rank adaptation. |
| [structure.py](structure.py) | `describe_fv` computes nine surface, charge and heavy–light interface features from predicted Fv structures. |
| [evaluate_holdout.py](evaluate_holdout.py) | `score_endpoint` aligns predictions on a common sample. `paired_bootstrap` reranks all models on shared resamples. |
| [analyze_identity.py](analyze_identity.py) | `nearest_training` and `summarize_bins` relate rank error to sequence identity. |
| [boltz_review.py](boltz_review.py) | `compare_case` compares matched ABodyBuilder2 and Boltz-2 coordinates and structural features. |

This repository contains the model and analysis code accompanying the paper. The original data preparation, Colab orchestration, figure generation and export utilities are outside this release. The full study requires prepared inputs and run manifests. The example below runs independently.

## Results

On 74 paired HIC records, combining frozen AbLang-2 embeddings with structural descriptors improved Spearman correlation by **0.127** over low-rank adaptation (LoRA). The paired 95% bootstrap interval was **[0.006, 0.255]**. On 69 Tm2 records, the difference was **0.023** with an interval of **[−0.107, 0.154]**.

| Representation | HIC · CV | HIC · external | Tm2 · CV | Tm2 · external |
|---|---:|---:|---:|---:|
| One-hot, AHo alignment | 0.215 | 0.379 | 0.007 | −0.018 |
| Frozen AbLang-2 | 0.456 | 0.198 | 0.122 | −0.177 |
| AbLang-2 with LoRA | 0.336 | 0.129 | 0.021 | −0.200 |
| Frozen + 3D (Fusion) | 0.552 | 0.256 | 0.128 | −0.177 |
| 3D only | 0.544 | 0.453 | 0.165 | −0.103 |
| Frozen + sequence summaries | 0.467 | 0.198 | 0.120 | −0.159 |

CV is the unweighted mean of five within-fold correlations on GDPa1. External scores are correlations on the original GDPa3 panel. Each column uses the same records across models. The paper reports uncertainty, error analysis and the distinction between planned and post hoc comparisons.

**What the comparison establishes.** The nine descriptors helped the frozen model on HIC. Using the descriptors alone gave the highest external HIC estimate. Its post hoc advantage over Fusion was 0.197, with an interval spanning zero [−0.043, 0.445]. The data leave the incremental value of embeddings unresolved. All six external Tm2 intervals included zero.

## Study design

1. Use the supplied sequence-clustered, isotype-stratified five-fold split of GDPa1. The 246 records represent 245 distinct heavy–light variable-domain pairs. No exact pair appears in both panels.
2. Predict paired Fv structures with ABodyBuilder2 and compute nine surface, charge and interface descriptors. The reported run obtained usable structures for 243 of 246 development records and 75 of 80 external records.
3. Fit on the same labeled, structure-complete training rows per assay. This gives 239 HIC records and 190 Tm2 records. Tune ridge penalties and choose LoRA stopping epochs within the development data.
4. Record the protocol, fit on GDPa1 and seal predictions before loading GDPa3 labels. Match the released labels by paired VH/VL sequence. Require a valid label and all six predictions for the paired analysis.
5. Resample entire antibody rows 10,000 times per endpoint. Recompute ranks for each draw. Report pointwise percentile intervals conditional on the fitted models.
6. Examine errors by sequence identity and compare ABodyBuilder2 with Boltz-2 on 12 cases chosen after scoring. Their geometries illustrate disagreements between predictors. No experimental structure serves as ground truth.

**Limits.** The study uses one optimization seed. The intervals omit training variability and are unadjusted across endpoints. GDPa3 labels were already available when the retrospective study was conducted. The prediction seal records the order of operations in this workflow. The same panel cannot provide a fresh blind test of changes motivated by these results.

## Try the statistics

The following CPU example exercises the same fold-aware ridge and paired bootstrap functions used in the paper. It uses synthetic data to check the implementation. The resulting values have no biological interpretation.

Install the [base dependencies](requirements/requirements.txt) in a Python 3.13 environment and run the example from the repository root.

```bash
python -m pip install -r requirements/requirements.txt
```

```python
import numpy as np
from models import ridge_predict
from evaluate_holdout import paired_bootstrap, interval

rng = np.random.default_rng(11)
x = rng.normal(size=(100, 9))
y = 0.6 * x[:, 0] - x[:, 5] + rng.normal(size=100)
folds = np.arange(len(y)) % 5
train = np.flatnonzero(folds != 0)
test = np.flatnonzero(folds == 0)

full, _ = ridge_predict(x, y, folds, train, test)
small, _ = ridge_predict(x[:, :3], y, folds, train, test)
values = np.column_stack([y[test], full, small])
rho, draws = paired_bootstrap(values, np.random.default_rng(811))
print("Spearman correlations", rho)
print("Paired difference", rho[0] - rho[1])
print("Bootstrap interval", interval(draws[:, 0] - draws[:, 1]))
```

## Input contracts

- `models.py` reads `train.csv` and `holdout_sequences.csv` with `sample_id`, `vh`, `vl`, `vh_aligned` and `vl_aligned`. Training rows also need the original `fold`, `hic` and `tm2` columns. The aligned chains use AHo numbering with gap characters.
- The study fits all six models on the same rows using `--common-structure-training`. Supply the nine columns named in `models.STRUCTURE_FIELDS` keyed by `sample_id`. See [the pinned benchmark](https://github.com/ginkgobioworks/abdev-benchmark/tree/cc6d3b69afc92695445695345399d9c91b0d14a4/data) for the source tables.
- For direct evaluation, `score_endpoint` expects external predictions in long format with `sample_id`, `model`, `endpoint` and `prediction`, plus a separate label table keyed by `sample_id`. The complete lock and seal CLI also expects the original data manifest and fold summaries.
- The [dependency files](requirements/) cover separate stages. The language model uses PyTorch from the GPU runtime. Boltz-2 uses its own environment. The identity and structural analyses consume outputs from the study workflow.

## Data and attribution

The study uses the [Ginkgo Antibody Developability Competition](https://github.com/ginkgobioworks/abdev-benchmark) and the [GDPa3 dataset](https://huggingface.co/datasets/ginkgo-datapoints/GDPa3). See the [competition report](https://doi.org/10.1080/19420862.2026.2634216) and the [paper's bibliography](manuscript/main.pdf) for methodological references.

The input data, per-antibody predictions, structures and model weights are excluded. Access the source datasets and model assets under the providers' terms.