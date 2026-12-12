"""Train GDPa1 baselines and predict GDPa3 sequences in Google Colab."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ABLANG_REVISION = "586af3083c32b5fb2f0a1c855f2ad4f1cad15ec3"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
ALIGNMENT_ALPHABET = AMINO_ACIDS + "-"
INPUT_FIELDS = ["sample_id", "vh", "vl", "vh_aligned", "vl_aligned"]
PREDICTION_FIELDS = ["sample_id", "split", "fold", "endpoint", "model", "prediction"]
ENDPOINTS = ["hic", "tm2"]
MODELS = ["onehot", "frozen", "lora", "frozen_3d", "three_d", "frozen_seq"]
STRUCTURE_FIELDS = [
    "structure_hydrophobic_sasa_fraction",
    "structure_cdr_hydrophobic_sasa_fraction",
    "structure_largest_hydrophobic_patch_a2",
    "structure_sap_like_max",
    "structure_vh_exposed_charge",
    "structure_vl_exposed_charge",
    "structure_exposed_charge_asymmetry",
    "structure_interface_contacts",
    "structure_buried_sasa_a2",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--structure", type=Path)
    parser.add_argument("--structure-columns", nargs="+", default=STRUCTURE_FIELDS)
    parser.add_argument("--common-structure-training", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--endpoints", nargs="+", choices=ENDPOINTS, default=ENDPOINTS)
    parser.add_argument("--train-isotype", help="Restrict training to this IgG subtype.")
    parser.add_argument("--folds", nargs="+", type=int)
    inference = parser.add_mutually_exclusive_group()
    inference.add_argument("--predict-holdout", action="store_true")
    inference.add_argument("--skip-holdout", action="store_false", dest="predict_holdout")
    parser.set_defaults(predict_holdout=False)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lora-epochs", type=int, default=16)
    parser.add_argument("--lora-patience", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-layers", type=int, choices=[1, 2], default=2)
    parser.add_argument("--lora-lr", type=float, default=0.001)
    args = parser.parse_args()
    for name in ("batch_size", "lora_epochs", "lora_patience", "lora_rank", "lora_lr"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.structure is None and (
        args.common_structure_training or {"frozen_3d", "three_d"}.intersection(args.models)
    ):
        parser.error("--structure is required for models using structural features")
    return args


def read_panels(data_dir):
    train = pd.read_csv(data_dir / "train.csv", dtype={"sample_id": "string"})
    holdout = pd.read_csv(
        data_dir / "holdout_sequences.csv", usecols=INPUT_FIELDS, dtype={"sample_id": "string"}
    )
    missing = set(INPUT_FIELDS + ["fold"] + ENDPOINTS) - set(train.columns)
    if missing:
        raise ValueError(f"Missing training columns: {sorted(missing)}")
    fold_values = pd.to_numeric(train["fold"], errors="raise")
    if not (np.isfinite(fold_values) & fold_values.ge(0) & fold_values.mod(1).eq(0)).all():
        raise ValueError("The official folds must be nonnegative integers")
    train["fold"] = fold_values.astype(int)
    for endpoint in ENDPOINTS:
        train[endpoint] = pd.to_numeric(train[endpoint], errors="coerce")
    frame = pd.concat([train, holdout], ignore_index=True)
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError("sample_id must be present and unique across both panels")
    if train.empty or holdout.empty:
        raise ValueError("The training and holdout sequence CSVs must both contain rows")
    for column in INPUT_FIELDS[1:]:
        frame[column] = frame[column].astype("string").str.strip().str.upper()
        alphabet = ALIGNMENT_ALPHABET if column.endswith("_aligned") else AMINO_ACIDS
        if not frame[column].str.fullmatch(f"[{alphabet}]+").fillna(False).all():
            raise ValueError(f"Unexpected or missing sequence characters in {column}")
        if column.endswith("_aligned"):
            if frame[column].str.len().nunique() != 1:
                raise ValueError(f"Expected fixed-width aligned sequences in {column}")
            if not frame[column].str.replace("-", "", regex=False).eq(frame[column[:2]]).all():
                raise ValueError(f"Ungapped {column} differs from the raw paired chain")
    duplicate_folds = (
        frame.iloc[:len(train)].groupby(["vh", "vl"], sort=False)["fold"].nunique()
    )
    if duplicate_folds.gt(1).any():
        raise ValueError("An identical training VH/VL pair occurs in multiple folds")
    if set(zip(frame.iloc[:len(train)].vh, frame.iloc[:len(train)].vl)).intersection(
        zip(frame.iloc[len(train):].vh, frame.iloc[len(train):].vl)
    ):
        raise ValueError("An identical paired Fv occurs in training and in the holdout")
    return frame, len(train)


def load_structure(path, columns, sample_ids):
    descriptors = pd.read_csv(path, dtype={"sample_id": "string"})
    descriptors = descriptors.set_index("sample_id", verify_integrity=True)
    missing = set(columns) - set(descriptors.columns)
    if missing:
        raise ValueError(f"Missing structure descriptor columns: {sorted(missing)}")
    return descriptors.reindex(sample_ids)[columns].apply(pd.to_numeric, errors="coerce").to_numpy()


def onehot_features(frame):
    sequences = (frame["vh_aligned"] + frame["vl_aligned"]).tolist()
    length = len(sequences[0])
    indices = {letter: index for index, letter in enumerate(ALIGNMENT_ALPHABET)}
    offsets = np.arange(length) * len(indices)
    feature_columns = np.asarray([[indices[aa] for aa in seq] for seq in sequences]) + offsets
    feature_rows = np.repeat(np.arange(len(frame)), length)
    return sparse.csr_matrix(
        (np.ones(feature_rows.shape), (feature_rows, feature_columns.ravel())),
        shape=(len(frame), length * len(indices)),
    )


def sequence_features(frame):
    hydropathy = dict(zip(AMINO_ACIDS, [
        1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
        1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
    ]))
    def summarize(chain):
        length = len(chain)
        return [
            length,
            sum(hydropathy[aa] for aa in chain) / length,
            sum(aa in "AVILMFWY" for aa in chain) / length,
            (sum(aa in "KR" for aa in chain) - sum(aa in "DE" for aa in chain)) / length,
        ]
    return np.asarray([summarize(vh) + summarize(vl) for vh, vl in zip(frame.vh, frame.vl)])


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


class PairedAbLang:
    def __init__(self, frame, device, batch_size):
        import torch
        from ablang2.load_model import load_model

        self.torch = torch
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested. Connect Colab to a GPU and retry.")
        self.batch_size = batch_size
        model, tokenizer, hparams = load_model("ablang2-paired")
        self.encoder = model.AbRep.to(self.device).requires_grad_(False).eval()
        self.hidden_size = hparams.hidden_embed_size
        self.tokenizer = tokenizer
        sequences = list(zip(frame.vh, frame.vl))
        self.tokens = tokenizer(sequences, pad=True, w_extra_tkns=True, device=self.device)
        before_separator = self.tokens.eq(tokenizer.sep_token).cumsum(dim=1).eq(0)
        residues = ~torch.isin(
            self.tokens, torch.tensor(tokenizer.all_special_tokens, device=self.device)
        )
        self.heavy_mask = residues & before_separator
        self.light_mask = residues & ~before_separator
        expected = [(len(vh), len(vl)) for vh, vl in sequences]
        mask_sizes = torch.stack([self.heavy_mask.sum(1), self.light_mask.sum(1)], dim=1)
        if mask_sizes.cpu().tolist() != [list(pair) for pair in expected]:
            raise RuntimeError("AbLang2 token and chain pooling masks disagree with input sequences")

    def autocast(self):
        if self.device.type == "cuda" and self.torch.cuda.is_bf16_supported():
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def encode(self, indices):
        tokens = self.tokens[indices]
        heavy = self.heavy_mask[indices].unsqueeze(-1)
        light = self.light_mask[indices].unsqueeze(-1)
        with self.autocast():
            hidden = self.encoder(tokens).last_hidden_states.float()
        heavy_mean = (hidden * heavy).sum(1) / heavy.sum(1)
        light_mean = (hidden * light).sum(1) / light.sum(1)
        return self.torch.cat([heavy_mean, light_mean], dim=1)

    def frozen_embeddings(self):
        with self.torch.no_grad():
            rows = np.arange(len(self.tokens))
            return np.concatenate([
                self.encode(rows[start:start + self.batch_size]).cpu().numpy()
                for start in range(0, len(rows), self.batch_size)
            ])

    def add_lora(self, rank, layer_count):
        torch = self.torch

        class LoRALinear(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.adapter_in = torch.nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
                self.adapter_out = torch.nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
                torch.nn.init.zeros_(self.adapter_out.weight)

            def forward(self, inputs):
                return self.base(inputs) + self.adapter_out(self.adapter_in(inputs))

        replaced = []
        for block in self.encoder.encoder_blocks[-layer_count:]:
            attention = block.multihead_attention
            for name in ("q_proj", "v_proj"):
                original = getattr(attention, name)
                if not isinstance(original, torch.nn.Linear):
                    raise RuntimeError(f"Expected an unwrapped AbLang2 Linear at {name}")
                setattr(attention, name, LoRALinear(original))
                replaced.append((attention, name, original))
        return replaced


def lora_fit(encoder, embeddings, target, train_rows, validation_rows, epochs, args,
             seed, prediction_rows=None, checkpoint=None):
    torch = encoder.torch
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    feature_mean = embeddings[train_rows].mean(axis=0)
    feature_scale = embeddings[train_rows].std(axis=0).clip(min=1e-5)
    mean = torch.as_tensor(feature_mean, device=encoder.device)
    scale = torch.as_tensor(feature_scale, device=encoder.device)
    label_mean = float(target[train_rows].mean())
    label_scale = float(target[train_rows].std()) or 1.0
    labels = torch.as_tensor((target - label_mean) / label_scale,
                             dtype=torch.float32, device=encoder.device)
    replacements = encoder.add_lora(args.lora_rank, args.lora_layers)
    try:
        adapter = {name: parameter for name, parameter in encoder.encoder.named_parameters()
                   if parameter.requires_grad}
        head = torch.nn.Linear(2 * encoder.hidden_size, 1, device=encoder.device)
        optimizer = torch.optim.AdamW([*adapter.values(), *head.parameters()], lr=args.lora_lr)
        best_loss, best_epoch = np.inf, 0
        first_step = True

        def forward(rows):
            return head((encoder.encode(rows) - mean) / scale).squeeze(1)

        def batches(rows):
            for start in range(0, len(rows), encoder.batch_size):
                yield rows[start:start + encoder.batch_size]

        for epoch in range(1, epochs + 1):
            for rows in batches(random.permutation(train_rows)):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(forward(rows), labels[rows])
                if not torch.isfinite(loss):
                    raise RuntimeError("LoRA produced a non-finite loss")
                loss.backward()
                if first_step and not all(
                    parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                    for parameter in adapter.values()
                ):
                    raise RuntimeError("A LoRA adapter did not get a finite gradient")
                torch.nn.utils.clip_grad_norm_([*adapter.values(), *head.parameters()], 1.0)
                optimizer.step()
                if first_step:
                    if not any(parameter.detach().abs().max().item() > 0 for name, parameter
                               in adapter.items() if name.endswith("adapter_out.weight")):
                        raise RuntimeError("No zero-initialized LoRA output weights updated")
                    first_step = False
            if validation_rows is not None:
                with torch.inference_mode():
                    prediction = torch.cat([forward(rows) for rows in batches(validation_rows)])
                    val_loss = torch.nn.functional.l1_loss(prediction, labels[validation_rows]).item()
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch
                if epoch - best_epoch >= args.lora_patience:
                    break

        if validation_rows is not None:
            if best_epoch < 1:
                raise RuntimeError("LoRA early stopping did not find any finite validation scores")
            return best_epoch

        with torch.inference_mode():
            prediction = torch.cat([forward(rows) for rows in batches(prediction_rows)]).cpu().numpy()
        trainable_count = sum(parameter.numel() for parameter in adapter.values())
        if checkpoint is not None:
            torch.save({
                "ablang_revision": ABLANG_REVISION,
                "rank": args.lora_rank, "layers": args.lora_layers, "epochs": epochs,
                "seed": seed, "learning_rate": args.lora_lr, "adapter_parameters": trainable_count,
                "adapter": {name: parameter.detach().cpu() for name, parameter in adapter.items()},
                "head": {name: parameter.detach().cpu() for name, parameter in head.state_dict().items()},
                "feature_mean": mean.cpu(), "feature_scale": scale.cpu(),
                "label_mean": label_mean, "label_scale": label_scale,
            }, checkpoint)
        return prediction * label_scale + label_mean, {
            "epochs": epochs, "adapter_parameters": trainable_count,
        }
    finally:
        for attention, name, original in replacements:
            setattr(attention, name, original)


def lora_predict(encoder, embeddings, target, folds, training_rows, prediction_rows, args, checkpoint):
    groups, counts = np.unique(folds[training_rows], return_counts=True)
    eligible = groups[counts >= 2]
    if len(eligible) < 2:
        raise ValueError("LoRA early stopping requires two labeled training-side folds")
    validation_fold = eligible[args.seed % len(eligible)]
    use_for_validation = folds[training_rows] == validation_fold
    best_epoch = lora_fit(
        encoder, embeddings, target, training_rows[~use_for_validation],
        training_rows[use_for_validation], args.lora_epochs, args, args.seed,
    )
    return lora_fit(
        encoder, embeddings, target, training_rows, None, best_epoch, args,
        args.seed, prediction_rows, checkpoint,
    )


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def run_fingerprint(args):
    effective_options = [
        "structure_columns", "common_structure_training", "train_isotype", "device", "seed",
        "batch_size", "lora_epochs", "lora_patience", "lora_rank", "lora_layers", "lora_lr",
    ]
    return hash_json({
        "options": {name: getattr(args, name) for name in effective_options},
        "script": file_hash(__file__), "ablang_revision": ABLANG_REVISION,
        "data": [file_hash(args.data_dir / filename)
                 for filename in ("train.csv", "holdout_sequences.csv")],
        "structure": file_hash(args.structure) if args.structure is not None else None,
    })


def fit_all(args):
    frame, train_count = read_panels(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir or (args.output.parent / "model_cache")
    run_cache = cache / run_fingerprint(args)
    run_cache.mkdir(parents=True, exist_ok=True)

    models = list(dict.fromkeys(args.models))
    structure = (load_structure(args.structure, args.structure_columns, frame.sample_id)
                 if args.structure else None)
    structure_ok = np.isfinite(structure).all(1) if structure is not None else None
    features = {}
    encoder = None

    if set(models) - {"onehot", "three_d"}:
        import importlib.metadata
        import torch

        effective_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        feature_key = hash_json({
            "sequences": list(zip(frame.vh, frame.vl)), "ablang_revision": ABLANG_REVISION,
            "torch": torch.__version__, "ablang_package": importlib.metadata.version("ablang2"),
            "device": effective_device, "batch_size": args.batch_size,
        })
        embedding_file = cache / f"ablang2_{feature_key}.npy"
        if not embedding_file.exists() or "lora" in models:
            encoder = PairedAbLang(frame, args.device, args.batch_size)
        if embedding_file.exists():
            frozen = np.load(embedding_file, allow_pickle=False)
        else:
            frozen = encoder.frozen_embeddings()
            temporary = embedding_file.with_suffix(".tmp.npy")
            np.save(temporary, frozen, allow_pickle=False)
            temporary.replace(embedding_file)
        if not np.isfinite(frozen).all():
            raise RuntimeError("AbLang2 embeddings must be finite")
        features["frozen"] = frozen
        if "frozen_3d" in models:
            features["frozen_3d"] = np.column_stack([frozen, structure])
        if "frozen_seq" in models:
            features["frozen_seq"] = np.column_stack([frozen, sequence_features(frame)])
    if "onehot" in models:
        features["onehot"] = onehot_features(frame)
    if "three_d" in models:
        features["three_d"] = structure

    panel_is_training = np.arange(len(frame)) < train_count
    folds = frame["fold"].fillna(-1).to_numpy(dtype=int)
    official_folds = sorted(set(folds[panel_is_training]))
    requested_folds = sorted(set(args.folds)) if args.folds is not None else official_folds
    if set(requested_folds) - set(official_folds):
        raise ValueError(f"Valid official training folds are {official_folds}")

    isotype_ok = np.ones(len(frame), dtype=bool)
    if args.train_isotype:
        if "isotype" not in frame:
            raise ValueError("--train-isotype requires an isotype column in train.csv")
        isotype_ok = frame["isotype"].astype("string").str.casefold().eq(
            args.train_isotype.casefold()
        ).fillna(False).to_numpy(dtype=bool)

    chunks = []
    evaluation_folds = [("oof", fold) for fold in requested_folds]
    if args.predict_holdout:
        evaluation_folds.append(("holdout", -1))

    for endpoint in dict.fromkeys(args.endpoints):
        target = frame[endpoint].to_numpy(dtype=float)
        original_training = panel_is_training & isotype_ok & np.isfinite(target)
        for model in models:
            uses_structure = model in {"frozen_3d", "three_d"}
            training_ok = original_training.copy()
            if uses_structure or args.common_structure_training:
                training_ok &= structure_ok
            for role, fold in evaluation_folds:
                split_tag = f"fold_{fold}" if role == "oof" else "holdout"
                stem = run_cache / f"{endpoint}_{model}_{split_tag}"
                cache_file = stem.with_suffix(".csv")
                if cache_file.exists():
                    chunks.append(pd.read_csv(cache_file, dtype={"sample_id": "string"}))
                    print(f"{endpoint} {model} {split_tag} resumed", flush=True)
                    continue

                train_rows = np.flatnonzero(training_ok & (folds != fold))
                selected = (folds == fold) if role == "oof" else ~panel_is_training
                output_rows = np.flatnonzero(selected)
                prediction_ok = structure_ok[output_rows] if uses_structure else np.ones(len(output_rows), dtype=bool)
                prediction_rows = output_rows[prediction_ok]
                predictions = np.full(len(output_rows), np.nan)
                metadata = {"training_n": int(len(train_rows)), "prediction_n": int(len(prediction_rows))}
                print(f"{endpoint} {model} {split_tag} train={len(train_rows)} predict={len(prediction_rows)}",
                      flush=True)
                if len(prediction_rows):
                    if len(train_rows) < 2:
                        raise ValueError(f"Too few usable training labels for {endpoint} {model} {split_tag}")
                    if model == "lora":
                        checkpoint = stem.with_suffix(".pt")
                        estimates, fit_details = lora_predict(
                            encoder, features["frozen"], target, folds, train_rows, prediction_rows,
                            args, checkpoint,
                        )
                    else:
                        estimates, fit_details = ridge_predict(
                            features[model], target, folds, train_rows, prediction_rows,
                        )
                    if not np.isfinite(estimates).all():
                        raise RuntimeError(f"Non-finite estimates for {endpoint} {model} {split_tag}")
                    predictions[prediction_ok] = estimates
                    metadata.update(fit_details)
                chunk = pd.DataFrame({
                    "sample_id": frame.sample_id.iloc[output_rows].tolist(), "split": role,
                    "fold": fold, "endpoint": endpoint, "model": model, "prediction": predictions,
                }, columns=PREDICTION_FIELDS)
                stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                temp_csv = stem.with_suffix(".tmp.csv")
                chunk.to_csv(temp_csv, index=False)
                temp_csv.replace(cache_file)
                chunks.append(chunk)

    output_temp = args.output.with_suffix(args.output.suffix + ".tmp")
    pd.concat(chunks, ignore_index=True).to_csv(output_temp, index=False)
    output_temp.replace(args.output)
    print(f"Predictions saved to {args.output}. Fit records and checkpoints: {run_cache}")


if __name__ == "__main__":
    fit_all(parse_args())
