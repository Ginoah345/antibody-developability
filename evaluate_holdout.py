"""Freeze blind GDPa3 predictions, then score the publisher's original assay file."""

import argparse
from datetime import datetime, timezone
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ENDPOINTS = ("hic", "tm2")
MODELS = ("onehot", "frozen", "lora", "frozen_3d", "three_d", "frozen_seq")
CONTRASTS = (("frozen_3d", "lora"), ("frozen_3d", "frozen"), ("frozen_3d", "frozen_seq"))
LABEL_REVISION = "2e873f825fd9b589227136f52c54ede6643c082c"
LABEL_GIT_BLOB = "1ae97bec616e49d21711608e2b88954ff3fc03c5"
LABEL_NAME = "GDPa3_20260209.csv"
LABEL_URL = f"https://huggingface.co/datasets/ginkgo-datapoints/GDPa3/blob/{LABEL_REVISION}/{LABEL_NAME}"
LABEL_PATH = f"data/{LABEL_NAME}"
PRED_PATH = "results/predictions_holdout.csv"
LOCK_PATH = "results/holdout/protocol_lock.json"
SEAL_PATH = "results/holdout/prediction_seal.json"
STRUCTURE_PATH = "results/structure_features.csv"
OOF_PATH = "results/predictions_oof.csv"
OOF_SUMMARY_PATH = "results/predictions_oof_summary.csv"
SEQUENCE_INPUTS = ("train.csv", "holdout_sequences.csv", "sequences.csv")
LOCKED_FILES = (
    *SEQUENCE_INPUTS, "data_manifest.json", STRUCTURE_PATH, OOF_PATH, OOF_SUMMARY_PATH,
    "models.py", "requirements.txt", "requirements-ablang2.txt", "evaluate_holdout.py",
)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 811
SCHEMA_VERSION = 1


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return sha256(path.read_bytes()).hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        candidate = Path(temporary.name)
    try:
        writer(candidate)
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_write(path, lambda candidate: candidate.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    ))


def write_table(path, frame):
    atomic_write(path, lambda candidate: frame.to_csv(candidate, index=False))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def need_columns(table, columns, description):
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{description} 缺少列 {sorted(missing)}")


def sample_panels(project):
    train = pd.read_csv(project / "data/train.csv", dtype={"sample_id": str})
    holdout = pd.read_csv(project / "data/holdout_sequences.csv", dtype=str)
    need_columns(train, ("sample_id", "fold"), "GDPa1")
    need_columns(holdout, ("sample_id", "source_id", "vh", "vl"), "GDPa3 序列表")
    if any(len(panel) != expected or panel.sample_id.isna().any() or not panel.sample_id.is_unique
           for panel, expected in [(train, 246), (holdout, 80)]):
        raise ValueError("GDPa1/GDPa3 的样本数或 sample_id 与原始分组不符")
    if (set(train.sample_id) & set(holdout.sample_id)
            or set(train["fold"]) != set(range(5))
            or not holdout.source_id.is_unique or holdout.source_id.isna().any()
            or holdout.duplicated(["vh", "vl"]).any()):
        raise ValueError("GDPa1/GDPa3 有重复标识、重复留出 Fv 或不合法的分折")
    if {"hic", "tm2"} & {column.casefold() for column in holdout.columns}:
        raise ValueError("留出序列表必须只含序列输入")
    return train, holdout


def prediction_table(path, panels, include_holdout):
    columns = ("sample_id", "split", "fold", "endpoint", "model", "prediction")
    frame = pd.read_csv(path, dtype={"sample_id": str})
    need_columns(frame, columns, path.name)
    frame = frame[list(columns)].copy()
    train, holdout = panels
    expected = {(str(row.sample_id), "oof", int(row.fold)) for row in train.itertuples()}
    if include_holdout:
        expected.update((str(sample_id), "holdout", -1) for sample_id in holdout.sample_id)
    pairs = set((str(s), str(k), int(f)) for s, k, f in frame[["sample_id", "split", "fold"]].itertuples(
        index=False, name=None
    ))
    keys = ["sample_id", "split", "endpoint", "model"]
    if (pairs != expected or not pd.api.types.is_integer_dtype(frame["fold"])
            or set(frame.endpoint) != set(ENDPOINTS) or set(frame.model) != set(MODELS)
            or len(frame) != len(expected) * len(ENDPOINTS) * len(MODELS)
            or frame.duplicated(keys).any()):
        raise ValueError(f"{path.name} 的分折、模型或样本矩阵不完整，请从当前项目版本生成")
    frame["prediction"] = pd.to_numeric(frame.prediction, errors="raise")
    if np.isinf(frame.prediction).any():
        raise ValueError(f"{path.name} 包含无穷预测值")
    return frame


def protocol(project):
    manifest = read_json(project / "data/data_manifest.json")
    if manifest.get("holdout_labels_loaded") is not False:
        raise ValueError("训练输入清单未声明 GDPa3 标签被隔离")
    source_hashes = manifest.get("outputs_sha256", {})
    records = dict.fromkeys(LOCKED_FILES)
    for filename in records:
        # Keep the logical input names stable in sealed v1 protocols.
        if filename in (*SEQUENCE_INPUTS, "data_manifest.json"):
            path = project / "data" / filename
        elif filename.startswith("requirements"):
            path = project / "requirements" / filename
        else:
            path = project / filename
        if not path.is_file():
            raise FileNotFoundError(f"锁定所需文件缺失 {filename}")
        records[filename] = sha256_file(path)
    for filename in SEQUENCE_INPUTS:
        if records[filename] != source_hashes.get(filename):
            raise ValueError(f"{filename} 与数据清单记录的 SHA-256 不符")
    return {
        "schema_version": SCHEMA_VERSION,
        "locked_input_sha256": records,
        "cohort": "GDPa1 official clustered OOF and original GDPa3 80 IgGs",
        "endpoints": list(ENDPOINTS),
        "models": list(MODELS),
        "structure_columns": "models.py STRUCTURE_FIELDS (locked script SHA)",
        "prediction_policy": {
            "common_structure_training": True, "seed": 11, "batch_size": 8,
            "lora_epochs": 16, "lora_patience": 4, "lora_rank": 4,
            "lora_layers": 2, "lora_lr": 0.001, "train_isotype": None,
            "holdout_refit": "train on GDPa1 only, select hyperparameters inside GDPa1",
        },
        "primary_contrast": list(CONTRASTS[0]),
        "exploratory_contrasts": [list(contrast) for contrast in CONTRASTS[1:]],
        "bootstrap": {
            "n": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "confidence": 0.95,
            "method": "percentile, paired sample-row resampling with average ranks recomputed",
        },
        "label_file": {"path": LABEL_PATH, "revision": LABEL_REVISION, "git_blob": LABEL_GIT_BLOB},
        "selection": "fixed before scoring; no model selection using GDPa3 labels",
    }


def validate_lock(project):
    path = project / LOCK_PATH
    if not path.is_file():
        raise FileNotFoundError("请先完成 holdout 的 lock 阶段")
    original = read_json(path)["protocol"]
    current = protocol(project)
    script = "evaluate_holdout.py"
    locked_digest = original["locked_input_sha256"][script]
    current_digest = current["locked_input_sha256"][script]
    if locked_digest != current_digest:
        # Only the explicitly registered pre-migration evaluators may use the old layout.
        compatibility = project / "evaluate_holdout_compat.json"
        if not compatibility.is_file():
            raise FileNotFoundError("评分脚本与锁定版不同，请将配套的 evaluate_holdout_compat.json 上传到项目根目录。")
        allowed = read_json(compatibility)
        if (locked_digest not in allowed["original_sha256"] + allowed["corrected_sha256"]
                or current_digest not in allowed["data_layout_sha256"]
                or original["label_file"]["path"] != f"inputs/{LABEL_NAME}"):
            raise ValueError("评分脚本或标签路径与登记的迁移版本不匹配。")
        current["locked_input_sha256"][script] = locked_digest
        current["label_file"]["path"] = original["label_file"]["path"]
        print("已核对旧版评分器和路径映射，沿用原方案锁和预测封存。")
    if original != current:
        raise ValueError("锁定后代码、数据或 OOF 发生了变化，不能继续评分")
    return path


def lock(project):
    path = project / LOCK_PATH
    if path.exists():
        validate_lock(project)
        print(f"已核对原锁定记录 {path}")
        return
    config = protocol(project)
    prediction_table(project / OOF_PATH, sample_panels(project), include_holdout=False)
    write_json(path, {"locked_at_utc": now(), "protocol": config})
    print(f"已锁定训练配置与 OOF {path}")


def seal(project):
    lock_file = validate_lock(project)
    predictions = project / PRED_PATH
    seal_file = project / SEAL_PATH
    if seal_file.exists():
        validate_seal(project)
        print(f"已核对原预测封存 {seal_file}")
        return
    panels = sample_panels(project)
    combined = prediction_table(predictions, panels, include_holdout=True)
    expected_oof = prediction_table(project / OOF_PATH, panels, include_holdout=False)
    index = ["sample_id", "endpoint", "model"]
    actual = combined[combined.split.eq("oof")].set_index(index).sort_index()
    expected = expected_oof.set_index(index).sort_index()
    if not actual.index.equals(expected.index) or not np.allclose(
        actual.prediction, expected.prediction, rtol=1e-8, atol=1e-8, equal_nan=True
    ):
        raise ValueError("预测文件附带的 OOF 与锁定版本不一致，需核对前半程缓存和模型参数")
    blind = combined[combined.split.eq("holdout")]
    write_json(seal_file, {
        "sealed_at_utc": now(), "protocol_lock_sha256": sha256_file(lock_file),
        "prediction_sha256": sha256_file(predictions), "holdout_rows": len(blind),
        "holdout_sample_count": int(blind.sample_id.nunique()),
    })
    print(f"已封存盲预测 {seal_file}")


def validate_seal(project):
    lock_file = validate_lock(project)
    path = project / SEAL_PATH
    if not path.is_file():
        raise FileNotFoundError("请先完成 holdout 的 seal 阶段，封存预测文件后再读取标签")
    record = read_json(path)
    if (record.get("protocol_lock_sha256") != sha256_file(lock_file)
            or record.get("prediction_sha256") != sha256_file(project / PRED_PATH)):
        raise ValueError("封存后预测或锁定记录发生了变化，不能继续评分")
    return record


def normalized_column(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def label_column(frame, options, label, required=True):
    normalized = {normalized_column(column): column for column in frame.columns}
    if len(normalized) != len(frame.columns):
        raise ValueError("官方 CSV 包含规范化后重名的列")
    for option in options:
        key = normalized_column(option)
        if key in normalized:
            return normalized[key]
    if required:
        raise ValueError(f"发布文件缺少可识别的 {label} 列。实际表头 {list(frame.columns)}")
    return None


def numeric_assay(series):
    missing = series.astype("string").str.strip().str.casefold().isin(
        ("", "na", "n/a", "nan", "none", "null", "nd", "n.d.", "not detected", "no transition")
    )
    values = pd.to_numeric(series.mask(missing), errors="raise").astype(float)
    if np.isinf(values).any():
        raise ValueError(f"{series.name} 出现无穷值")
    return values


def read_labels(project, holdout):
    path = project / LABEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"请向 Drive 项目上传发布者原始 CSV {LABEL_PATH}。{LABEL_URL}")
    raw = path.read_bytes()
    header = f"blob {len(raw)}\0".encode("ascii")
    if sha1(header + raw).hexdigest() != LABEL_GIT_BLOB:
        raise ValueError(f"{LABEL_PATH} 字节与绑定版本不符，请重新下载原始 CSV。{LABEL_URL}")
    release = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    return join_labels(release, holdout), sha256(raw).hexdigest()


def join_labels(release, holdout):
    hic = label_column(release, (
        "hic_rt_avg", "hic", "hicrt", "hicrtmin", "hicretentiontime", "hicretentiontimemin",
        "hicretentiontimeminutes", "hicrtmean", "hicretentiontimemean",
    ), "HIC retention time")
    tm2 = label_column(release, (
        "tm2_nanodsf_avg", "tm2", "tm2c", "nanodsftm2", "nanodsftm2c", "tm2mean", "nanodsftm2mean",
    ), "nanoDSF Tm2")
    name = label_column(release, (
        "antibodyname", "antibodyid", "sampleid", "sourceid", "name", "id",
    ), "抗体名称", required=False)
    heavy = label_column(release, (
        "vhproteinsequence", "vhsequence", "heavychainsequence", "heavysequence", "vh",
    ), "VH", required=False)
    light = label_column(release, (
        "vlproteinsequence", "vlsequence", "lightchainsequence", "lightsequence", "vl",
    ), "VL", required=False)
    observed = pd.DataFrame({
        "hic": numeric_assay(release[hic]), "tm2": numeric_assay(release[tm2]),
    })
    private_ids = holdout[["sample_id", "source_id", "vh", "vl"]]
    if len(release) != len(holdout):
        raise ValueError("标签表和比赛留出序列表的行数不一致")
    if name is not None:
        observed["release_name"] = release[name].str.strip()
    if heavy is not None and light is not None:
        observed["vh"] = release[heavy].str.strip().str.upper()
        observed["vl"] = release[light].str.strip().str.upper()
        labels = private_ids.merge(observed, on=["vh", "vl"], how="outer", validate="one_to_one", indicator=True)
        method = "exact_paired_sequence"
        if name is not None:
            conflict = labels.release_name.isin(private_ids.source_id) & labels.release_name.ne(labels.source_id)
            if conflict.any():
                raise ValueError("标签发布表中的同名抗体与留出 VH/VL 不一致")
    elif name is not None and heavy is None and light is None:
        labels = private_ids.merge(observed, left_on="source_id", right_on="release_name",
                                   how="outer", validate="one_to_one", indicator=True)
        method = "exact_antibody_name"
    else:
        raise ValueError("标签发布表需能用完整 VH/VL 配对或官方抗体名唯一连接")
    if not labels["_merge"].eq("both").all():
        raise ValueError("GDPa3 标签无法和原始留出集逐个精确匹配")
    return labels[["sample_id", "hic", "tm2"]], {"join": method, "hic": hic, "tm2": tm2}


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


def score_endpoint(holdout, labels, endpoint, rng):
    measurements = labels.set_index("sample_id")[endpoint].rename("label")
    forecasts = holdout.loc[holdout.endpoint.eq(endpoint)].pivot(
        index="sample_id", columns="model", values="prediction"
    )
    available = measurements.to_frame().join(forecasts[list(MODELS)], how="left")
    common = available.dropna().sort_index()
    point, replicates = paired_bootstrap(common.to_numpy(), rng)
    metrics = []
    for offset, model in enumerate(MODELS):
        model_pairs = available[["label", model]].dropna()
        model_rho = estimate_spearman(model_pairs.to_numpy()[None, :, :])[0, 0] if len(model_pairs) >= 3 else np.nan
        metrics.append({
            "endpoint": endpoint, "model": model, "n_holdout": len(available),
            "n_label": int(available.label.notna().sum()), "n_prediction": int(available[model].notna().sum()),
            "n_available_pair": len(model_pairs), "rho_available": model_rho,
            "n_paired": len(common), "rho": point[offset], **interval(replicates[:, offset]),
        })
    contrasts = []
    for model_a, model_b in CONTRASTS:
        a, b = MODELS.index(model_a), MODELS.index(model_b)
        contrasts.append({
            "endpoint": endpoint, "model_a": model_a, "model_b": model_b,
            "role": "primary" if (model_a, model_b) == CONTRASTS[0] else "exploratory",
            "n_paired": len(common), "delta_rho": point[a] - point[b],
            **interval(replicates[:, a] - replicates[:, b]),
        })
    tidy = common.reset_index().melt(id_vars=["sample_id", "label"], var_name="model",
                                    value_name="prediction").assign(endpoint=endpoint)
    tidy["label_rank"] = tidy.groupby("model").label.rank(method="average", pct=True)
    tidy["prediction_rank"] = tidy.groupby("model").prediction.rank(method="average", pct=True)
    tidy["signed_rank_error"] = tidy.prediction_rank - tidy.label_rank
    tidy["absolute_rank_error"] = tidy.signed_rank_error.abs()
    return metrics, contrasts, tidy


def write_cases(output, tidy, structure):
    """Choose two descriptive error cases plus comparison cases after scoring."""
    need_columns(structure, ("sample_id", "structure_status"), STRUCTURE_PATH)
    if not structure.sample_id.is_unique:
        raise ValueError("结构特征表的 sample_id 重复")
    structures_ok = structure.loc[structure.structure_status.eq("ok"), "sample_id"]
    matched = tidy.loc[tidy.sample_id.isin(structures_ok) & tidy.model.isin(CONTRASTS[0])]
    errors = matched.pivot(index=["sample_id", "endpoint"], columns="model", values="absolute_rank_error")
    errors = errors.reindex(columns=list(CONTRASTS[0])).dropna().reset_index()
    errors["difference"] = (errors.frozen_3d - errors.lora).abs()
    errors["average"] = (errors.frozen_3d + errors.lora) / 2
    chosen = {}
    rules = [
        ("deep_error", "frozen_3d", False, 1),
        ("disagreement", "difference", False, 3),
        ("low_error_control", "average", True, 2),
    ]
    for role, criterion, ascending, n in rules:
        for endpoint in ENDPOINTS:
            candidates = errors.loc[errors.endpoint.eq(endpoint) & ~errors.sample_id.isin(chosen)]
            ranked = candidates.sort_values([criterion, "sample_id"], ascending=[ascending, True])
            for sample_id in ranked.sample_id.head(n):
                chosen[sample_id] = (endpoint, role, f"{endpoint}:{role}")
    cases = pd.DataFrame(
        [(sample_id, *fields) for sample_id, fields in chosen.items()],
        columns=["sample_id", "selection_endpoint", "case_role", "reason"],
    )
    write_table(output / "boltz_cases.csv", cases)
    details = cases.merge(tidy, on="sample_id", how="inner", validate="one_to_many").merge(
        structure, on="sample_id", how="left", validate="many_to_one"
    )
    write_table(output / "case_details.csv", details)
    return cases


def validation_gap(project, external_metrics):
    oof = pd.read_csv(project / OOF_SUMMARY_PATH)
    fields = ["endpoint", "model", "matched_n", "folds_with_rho", "mean_fold_rho"]
    need_columns(oof, fields, OOF_SUMMARY_PATH)
    oof = oof[fields].rename(columns={"matched_n": "n_oof_common", "mean_fold_rho": "oof_mean_fold_rho"})
    holdout = external_metrics[["endpoint", "model", "n_paired", "rho"]].rename(
        columns={"n_paired": "n_holdout_common", "rho": "holdout_rho"},
    )
    result = holdout.merge(oof, on=["endpoint", "model"], how="left", validate="one_to_one")
    result["holdout_minus_oof_rho"] = result.holdout_rho - result.oof_mean_fold_rho
    return result


def score(project):
    seal_record = validate_seal(project)
    panels = sample_panels(project)
    predictions = prediction_table(project / PRED_PATH, panels, include_holdout=True)
    predictions = predictions.loc[predictions.split.eq("holdout")]
    (labels, label_mapping), label_sha = read_labels(project, panels[1])
    print(f"已匹配 {len(labels)} 条 GDPa3 记录，标签列 {label_mapping['hic']} 和 {label_mapping['tm2']}。")
    output = project / "results/holdout"
    metrics, contrasts, tables = [], [], []
    for index, endpoint in enumerate(ENDPOINTS):
        model_rows, contrast_rows, tidy = score_endpoint(
            predictions, labels, endpoint, np.random.default_rng(BOOTSTRAP_SEED + index)
        )
        metrics.extend(model_rows)
        contrasts.extend(contrast_rows)
        tables.append(tidy)
    common = pd.concat(tables, ignore_index=True)
    metrics = pd.DataFrame(metrics)
    write_table(output / "metrics.csv", metrics)
    write_table(output / "validation_gap.csv", validation_gap(project, metrics))
    write_table(output / "paired_deltas.csv", pd.DataFrame(contrasts))
    write_table(output / "paired_predictions.csv", common)
    cases = write_cases(output, common, pd.read_csv(project / STRUCTURE_PATH, dtype={"sample_id": str}))
    protocol_files = ("metrics.csv", "validation_gap.csv", "paired_deltas.csv", "paired_predictions.csv",
                      "boltz_cases.csv", "case_details.csv")
    write_json(output / "score_manifest.json", {
        "scored_at_utc": now(), "prediction_sha256": seal_record["prediction_sha256"],
        "protocol_lock_sha256": seal_record["protocol_lock_sha256"],
        "locked_evaluator_sha256": read_json(project / LOCK_PATH)["protocol"]["locked_input_sha256"]["evaluate_holdout.py"],
        "scoring_evaluator_sha256": sha256_file(project / "evaluate_holdout.py"),
        "label_url": LABEL_URL, "label_sha256": label_sha, "label_git_blob": LABEL_GIT_BLOB,
        "label_mapping": label_mapping,
        "missing_policy": "available numeric values; no imputation; common six-model per endpoint for primary results",
        "ci_scope": "fixed-panel prediction pairs; conditional on trained models; two endpoints not adjusted",
        "validation_gap_scope": "descriptive difference between two panels and aggregation schemes",
        "case_selection": "descriptive; 2 high residuals, up to 6 discordant and 4 low residual controls",
        "n_cases": len(cases),
        "files_sha256": {name: sha256_file(output / name) for name in protocol_files},
    })
    print(metrics[["endpoint", "model", "n_label", "n_paired", "rho"]].to_string(index=False))
    print(pd.DataFrame(contrasts).to_string(index=False))
    print(f"GDPa3 score outputs {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("lock", "seal", "score"))
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()
    {"lock": lock, "seal": seal, "score": score}[args.step](args.project_dir.resolve())


if __name__ == "__main__":
    main()
