"""Describe rank errors by similarity to the GDPa1 Fv and packaged V-gene references."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd


SEQUENCE_COLUMNS = ("sample_id", "vh", "vl", "vh_aligned", "vl_aligned")
ENDPOINTS = ("hic", "tm2")
PRIMARY_MODELS = ("frozen_3d", "lora")
BIN_EDGES = (0.0, 0.70, 0.80, 0.90, 0.95, 1.0)
BIN_LABELS = ("<70%", "70–<80%", "80–<90%", "90–<95%", "95–100%")
AXES = {
    "nearest_gdpa1": ("nearest_gdpa1_pair_identity", "Nearest GDPa1 Fv (AHo)"),
    "paired_v_germline": ("paired_v_germline_identity", "ANARCI V references (paired mean)"),
}
REFERENCE_RELEASE = "https://pypi.org/project/ANARCI/2026.2.13.2/"
REFERENCE_CODE = "https://github.com/jnooree/ANARCI/tree/edcc29a08c40ac5acd49ce09f60a5ebfb7ccdd0c"
SMALL_BIN_N = 5


def read_panel(path):
    frame = pd.read_csv(path, usecols=SEQUENCE_COLUMNS, dtype=str, keep_default_na=False)
    if frame.empty or frame.sample_id.eq("").any() or frame.sample_id.duplicated().any():
        raise ValueError(f"Expected distinct nonempty sample IDs in {path}")
    for chain in ("vh", "vl"):
        aligned = frame[f"{chain}_aligned"]
        if not frame[chain].str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+").all():
            raise ValueError(f"Invalid residues in {path} ({chain})")
        if aligned.str.len().nunique() != 1 or not aligned.str.replace("-", "", regex=False).eq(frame[chain]).all():
            raise ValueError(f"Invalid AHo alignment in {path} ({chain})")
    return frame.sort_values("sample_id", kind="stable").reset_index(drop=True)


def nearest_training(train, holdout):
    if set(train.sample_id).intersection(holdout.sample_id):
        raise ValueError("GDPa1 and GDPa3 sample IDs must be disjoint")
    for chain in ("vh_aligned", "vl_aligned"):
        if len(train[chain].iat[0]) != len(holdout[chain].iat[0]):
            raise ValueError(f"GDPa1 and GDPa3 have different widths for {chain}")
    split = len(train.vh_aligned.iat[0])
    reference = np.asarray([list(pair) for pair in train.vh_aligned + train.vl_aligned])
    training_residue = reference != "-"
    rows = []
    for row in holdout.itertuples(index=False):
        query = np.asarray(list(row.vh_aligned + row.vl_aligned))
        comparable = training_residue | (query != "-")
        matches = comparable & (reference == query)
        identities = matches.sum(axis=1) / comparable.sum(axis=1)
        best = int(np.argmax(identities))  # Input is sorted by sample ID, fixing tie order.
        matches, comparable = matches[best], comparable[best]
        rows.append({
            "sample_id": row.sample_id,
            "nearest_gdpa1_sample_id": train.sample_id.iat[best],
            "nearest_gdpa1_pair_identity": float(identities[best]),
            "nearest_gdpa1_vh_identity": matches[:split].sum() / comparable[:split].sum(),
            "nearest_gdpa1_vl_identity": matches[split:].sum() / comparable[split:].sum(),
            "nearest_gdpa1_tie_count": int(np.count_nonzero(identities == identities[best])),
        })
    return pd.DataFrame(rows)


def interpret_v_reference(details, expected):
    """Take one ANARCI domain of the expected chain; preserve ambiguous calls."""
    call = {
        "chain_type": None, "hmm_species": None, "v_species": None,
        "v_gene": None, "v_identity": None, "v_status": "no_numbered_domain",
    }
    if not details:
        return call
    if len(details) != 1:
        return {**call, "v_status": "multiple_numbered_domains"}
    hit = details[0]
    call.update(chain_type=hit.get("chain_type"), hmm_species=hit.get("species"))
    if call["chain_type"] not in expected:
        return {**call, "v_status": "wrong_chain_type"}
    gene, identity = (hit.get("germlines") or {}).get("v_gene", (None, None))
    if not gene or len(gene) != 2 or not all(gene) or identity is None or not 0 <= identity <= 1:
        return {**call, "v_status": "no_v_reference"}
    return {**call, "v_species": gene[0], "v_gene": gene[1], "v_identity": float(identity), "v_status": "ok"}


def pair_v_references(holdout, heavy_details, light_details):
    rows = []
    for sample_id, heavy, light in zip(holdout.sample_id, heavy_details, light_details, strict=True):
        vh = interpret_v_reference(heavy, {"H"})
        vl = interpret_v_reference(light, {"K", "L"})
        status = "unassigned"
        identity = None
        if vh["v_status"] == "ok" and vl["v_status"] == "ok":
            if vh["v_species"] == vl["v_species"]:
                status = "ok"
                identity = (vh["v_identity"] + vl["v_identity"]) / 2
            else:
                status = "mixed_reference_species"
        rows.append({
            "sample_id": sample_id,
            **{f"vh_{name}": value for name, value in vh.items()},
            **{f"vl_{name}": value for name, value in vl.items()},
            "paired_v_germline_identity": identity,
            "paired_v_germline_status": status,
        })
    return pd.DataFrame(rows)


def run_germline_assignment(holdout):
    from anarci import run_anarci

    hmmscan = shutil.which("hmmscan")
    if not hmmscan:
        raise FileNotFoundError("Install the Colab hmmer system package for the identity stage")
    banner = subprocess.run([hmmscan, "-h"], check=True, capture_output=True, text=True).stdout
    # Chain-specific names keep queries unambiguous when both chains share a sample ID.
    heavy = list(zip(holdout.sample_id + "_VH", holdout.vh, strict=True))
    light = list(zip(holdout.sample_id + "_VL", holdout.vl, strict=True))
    # ANARCI appends "hmmscan" to hmmerpath when it launches the executable.
    _, _, details, _ = run_anarci(
        heavy + light, scheme="imgt", assign_germline=True, allow={"H", "K", "L"},
        hmmerpath=str(Path(hmmscan).parent), ncpu=1,
    )
    calls = pair_v_references(holdout, details[:len(heavy)], details[len(heavy):])
    reference_file = files("anarci").joinpath("germlines.py")
    source = {
        "anarci_release": REFERENCE_RELEASE,
        "anarci_source": REFERENCE_CODE,
        "anarci_version": version("anarci"),
        "biopython_version": version("biopython"),
        "hmmer_version": next((line.lstrip("# ") for line in banner.splitlines() if line.startswith("# HMMER")), None),
        "reference_package_file": "anarci/germlines.py",
        "reference_sha256": sha256(reference_file.read_bytes()).hexdigest(),
    }
    return calls, source


def load_rank_errors(path, identities):
    errors = pd.read_csv(path, dtype={"sample_id": str})
    keys = ["sample_id", "endpoint", "model"]
    required = {*keys, "label", "prediction", "absolute_rank_error"}
    if missing := required.difference(errors.columns):
        raise ValueError(f"{path} is missing fields: {sorted(missing)}")
    if errors.empty or errors[keys].isna().any().any() or errors.duplicated(keys).any():
        raise ValueError("Expected distinct (sample_id, endpoint, model) rank-error rows")
    if not errors.endpoint.isin(ENDPOINTS).all() or not errors.sample_id.isin(identities.sample_id).all():
        raise ValueError("Rank errors should be GDPa3 HIC or Tm2 rows only")
    for field in ("label", "prediction", "absolute_rank_error"):
        errors[field] = pd.to_numeric(errors[field], errors="raise")
        if not np.isfinite(errors[field]).all():
            raise ValueError(f"Nonfinite {field} in the paired evaluation")
    if not errors.absolute_rank_error.between(0, 1).all():
        raise ValueError("Expected absolute rank errors on the [0, 1] scale")
    for endpoint, group in errors.groupby("endpoint", sort=False):
        sets = group.groupby("model").sample_id.agg(frozenset)
        if not set(PRIMARY_MODELS).issubset(sets.index) or sets.nunique() != 1:
            raise ValueError(f"{endpoint} models must share the same paired evaluation population")
        if group.groupby("sample_id").label.nunique().ne(1).any():
            raise ValueError(f"{endpoint} label varies by model")
    merged = errors.merge(identities, on="sample_id", validate="many_to_one")
    for axis, (column, _) in AXES.items():
        # Left-closed labels, except that an exact match of 1 is included in the final bin.
        edges = (*BIN_EDGES[:-1], np.nextafter(1.0, np.inf))
        identity = pd.to_numeric(merged[column], errors="raise")
        merged[f"{axis}_bin"] = pd.cut(identity, edges, labels=BIN_LABELS, right=False)
    return merged


def summarize_bins(errors):
    summaries, contrasts = [], []
    primary = errors.pivot(
        index=["endpoint", "sample_id"], columns="model", values="absolute_rank_error",
    )
    model_a, model_b = PRIMARY_MODELS
    difference = (primary[model_a] - primary[model_b]).rename("paired_difference").reset_index()
    for axis in AXES:
        bin_column = f"{axis}_bin"
        bins = errors[["endpoint", "sample_id", bin_column]].drop_duplicates()
        bounds = list(zip(BIN_EDGES[:-1], BIN_EDGES[1:], BIN_LABELS, strict=True))
        groups = errors.groupby(["endpoint", "model"], sort=True)
        paired_groups = difference.merge(bins, validate="one_to_one").groupby("endpoint", sort=True)
        for (endpoint, model), group in groups:
            for left, right, label in bounds:
                values = group.loc[group[bin_column].eq(label), "absolute_rank_error"]
                summaries.append({
                    "endpoint": endpoint, "model": model, "axis": axis, "bin": label,
                    "bin_min_fraction": left, "bin_max_fraction": right,
                    "n": len(values), "small_n": len(values) < SMALL_BIN_N,
                    "mean_absolute_rank_error": values.mean(),
                    "median_absolute_rank_error": values.median(),
                })
        for endpoint, group in paired_groups:
            for _, _, label in bounds:
                values = group.loc[group[bin_column].eq(label), "paired_difference"]
                contrasts.append({
                    "endpoint": endpoint, "model_a": model_a, "model_b": model_b,
                    "axis": axis, "bin": label, "n": len(values), "small_n": len(values) < SMALL_BIN_N,
                    "mean_paired_difference": values.mean(),
                })
    return pd.DataFrame(summaries), pd.DataFrame(contrasts)


def plot_errors(summary, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"frozen_3d": ("#005E83", "o", "Frozen + 3D"), "lora": ("#AE4600", "s", "LoRA")}
    figure, panels = plt.subplots(2, 2, figsize=(11.2, 6.6), sharey=True, layout="constrained")
    for row_index, endpoint in enumerate(ENDPOINTS):
        for column_index, (axis, (_, title)) in enumerate(AXES.items()):
            plot = panels[row_index, column_index]
            data = summary.loc[(summary.endpoint == endpoint) & (summary.axis == axis)]
            for model, (color, marker, label) in styles.items():
                points = data.loc[data.model.eq(model)].set_index("bin").reindex(BIN_LABELS)
                value = points.mean_absolute_rank_error.to_numpy() * 100
                count = points.n.fillna(0).to_numpy(dtype=int)
                position = np.arange(len(BIN_LABELS))
                plot.plot(position, value, color=color, linewidth=1.6, label=label)
                for supported, face in ((count >= SMALL_BIN_N, color), (count < SMALL_BIN_N, "white")):
                    plot.scatter(position[supported], value[supported], marker=marker, s=36,
                                 edgecolor=color, facecolor=face, zorder=3)
            plot.set_xticks(range(len(BIN_LABELS)), [f"{label}\nn={n}" for label, n in zip(BIN_LABELS, count, strict=True)])
            plot.set_title(f"{endpoint.upper() if endpoint == 'hic' else 'Tm2'} · {title}", loc="left", fontsize=11)
            plot.grid(axis="y", color="#dbe3eb", linewidth=0.6)
            plot.spines[["top", "right"]].set_visible(False)
            if column_index == 0:
                plot.set_ylabel("Mean absolute rank error (pp)")
    panels[0, 0].set_ylim(bottom=0)
    panels[0, 0].legend(loc="upper left", frameon=False)
    figure.suptitle("GDPa3 holdout rank error by sequence identity\nOpen markers: fewer than 5 paired samples", fontsize=14)
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def run(project):
    train_path = project / "data/train.csv"
    holdout_path = project / "data/holdout_sequences.csv"
    predictions_path = project / "results" / "holdout" / "paired_predictions.csv"
    destination = predictions_path.parent / "identity"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Run the GDPa3 evaluation first to create {predictions_path}")
    score_manifest = json.loads((predictions_path.parent / "score_manifest.json").read_text(encoding="utf-8"))
    if sha256(predictions_path.read_bytes()).hexdigest() != score_manifest["files_sha256"][predictions_path.name]:
        raise ValueError("Paired predictions do not match the GDPa3 scoring manifest")
    train, holdout = read_panel(train_path), read_panel(holdout_path)
    nearest = nearest_training(train, holdout)
    germline, source = run_germline_assignment(holdout)
    identities = nearest.merge(germline, on="sample_id", validate="one_to_one")
    errors = load_rank_errors(predictions_path, identities)
    bins, contrasts = summarize_bins(errors)
    destination.mkdir(parents=True, exist_ok=True)
    identities.to_csv(destination / "sequence_identity.csv", index=False)
    errors.to_csv(destination / "rank_errors.csv", index=False)
    bins.to_csv(destination / "identity_bins.csv", index=False)
    contrasts.to_csv(destination / "identity_contrast.csv", index=False)
    plot_errors(bins, destination / "identity_error_curves.png")
    manifest = {
        **source,
        "matplotlib_version": version("matplotlib"),
        "input_sha256": {
            str(path.relative_to(project)): sha256(path.read_bytes()).hexdigest()
            for path in (train_path, holdout_path, predictions_path)
        },
        "files_sha256": {name: sha256((destination / name).read_bytes()).hexdigest() for name in (
            "sequence_identity.csv", "rank_errors.csv", "identity_bins.csv", "identity_contrast.csv",
            "identity_error_curves.png",
        )},
        "n_gdpa1": len(train),
        "n_gdpa3": len(holdout),
        "n_ranked_by_endpoint": errors.groupby("endpoint").sample_id.nunique().to_dict(),
        "paired_v_germline_status_counts": identities.paired_v_germline_status.value_counts().to_dict(),
        "paired_v_germline_status_counts_by_endpoint": {
            endpoint: group.drop_duplicates("sample_id").paired_v_germline_status.value_counts().to_dict()
            for endpoint, group in errors.groupby("endpoint")
        },
        "bin_edges": BIN_EDGES,
        "small_bin_n": SMALL_BIN_N,
        "nearest_gdpa1": "Pool VH and VL AHo matches over columns with at least one residue; ties use smallest sample_id.",
        "paired_v_germline": "ANARCI IMGT V-gene matches; arithmetic mean of the two chain identities only when both best V references have the same species.",
        "rank_error": "Evaluated model ranks in the same paired endpoint population. Figure uses percentage-point units; CSVs use fractions.",
        "scope": "Descriptive proxies for sequence familiarity. Individual membership in the AbLang-2 OAS pretraining set is not inferred.",
    }
    (destination / "identity_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Identity tables and error curves: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    run(parser.parse_args().project_dir.resolve())


if __name__ == "__main__":
    main()
