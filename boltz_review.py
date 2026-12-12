"""Compare selected GDPa3 Fv structures from Boltz-2 and ABodyBuilder2."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

from structure import (
    BACKBONE, CHAIN_IDS, FEATURE_COLUMNS, MAX_ASA, atomic_file, chain_sequence,
    describe_fv, get_contacts, is_cdr, load_cached, load_manifest, read_fv, write_csv,
)


RUNTIME = Path("/content/antibody_developability_boltz2")
BOLTZ_PYTHON = (3, 12, 13)
UV_VERSION = "0.13.14"
MODEL_REVISION = "6fdef46d763fee7fbb83ca5501ccceff43b85607"
ASSET_URL = f"https://huggingface.co/boltz-community/boltz-2/resolve/{MODEL_REVISION}"
CHECKPOINT = "boltz2_conf.ckpt"
WEIGHT_SHA256 = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"
CONFIDENCE_FIELDS = ("confidence_score", "ptm", "iptm", "complex_plddt")
MODEL_OPTIONS = {
    "model": "boltz2", "accelerator": "gpu", "devices": 1, "seed": 11,
    "recycling_steps": 3, "sampling_steps": 200, "diffusion_samples": 1,
    "max_parallel_samples": 1, "num_workers": 0, "output_format": "mmcif",
    "preprocessing-threads": 1,
}
GEOMETRY_FIELDS = (
    "vh_ca_n", "vl_ca_n", "vh_raw_coverage", "vl_raw_coverage", "fv_ca_rmsd_a",
    "vh_ca_rmsd_a", "vl_ca_rmsd_a", "vl_rmsd_after_vh_fit_a", "cdrh3_ca_n",
    "cdrh3_rmsd_after_vh_framework_fit_a", "interface_contact_intersection",
    "interface_contact_union", "interface_contact_jaccard", "abody_mean_ensemble_error_a",
)


@dataclass(frozen=True)
class Case:
    sample_id: str
    reason: str
    key: str
    vh: str
    vl: str
    abody_path: Path
    abody_error: float

    @property
    def job(self):
        return f"fv_{self.key[:24]}"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def save_json(path, value):
    with atomic_file(path) as candidate:
        candidate.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )


def load_cases(project):
    # Limit this audit to the frozen GDPa3 holdout sequences.
    sequences = {sample: (vh, vl, key) for sample, vh, vl, key in
                 load_manifest(project / "data/holdout_sequences.csv")}
    cache = project / "results/abody_cache"
    selection = project / "results/holdout/boltz_cases.csv"
    cases = []
    used_keys = set()
    with selection.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"sample_id", "reason"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{selection} must provide sample_id and reason")
        for row in rows:
            sample_id = row["sample_id"].strip()
            if sample_id not in sequences:
                raise ValueError(f"{sample_id!r} is outside the frozen GDPa3 panel")
            vh, vl, key = sequences[sample_id]
            if key in used_keys:
                raise ValueError(f"Selected paired Fv is duplicated at {sample_id}")
            used_keys.add(key)
            record = load_cached(cache, key)
            if record is None or record["structure_status"] != "ok":
                raise ValueError(f"{sample_id} has no accepted ABodyBuilder2 reference PDB")
            abody_error = float(record["structure_mean_ensemble_error_a"])
            if not math.isfinite(abody_error):
                raise ValueError(f"{sample_id} has non-finite ABodyBuilder2 summary")
            cases.append(Case(sample_id, row["reason"], key, vh, vl,
                              cache / record["pdb_file"], abody_error))
    if not 1 <= len(cases) <= 12:
        raise ValueError("Expected 1–12 distinct Fv selected by the holdout evaluation")
    return cases, selection


def yaml_input(case):
    lines = ["version: 1", "sequences:"]
    for chain, sequence in zip(CHAIN_IDS, (case.vh, case.vl)):
        lines.extend(("  - protein:", f"      id: {chain}", f"      sequence: {sequence}",
                      "      msa: empty"))
    return "\n".join(lines) + "\n"


def inference_config(project):
    return {
        "boltz_version": "2.2.1", "checkpoint_revision": MODEL_REVISION,
        "python_version": ".".join(map(str, BOLTZ_PYTHON)),
        "checkpoint_sha256": WEIGHT_SHA256, "requirements_sha256": sha256(project / "requirements/requirements-boltz.txt"),
        "msa": "single_sequence_no_remote_msa", "templates": False, "affinity": False,
        "no_kernels": True, "one_process_and_seed_per_target": True, "model_options": MODEL_OPTIONS,
    }


def install_environment(env, requirements):
    # Colab can provide working pip without the ensurepip module used by venv.
    bootstrap = RUNTIME / f"uv-{UV_VERSION}"
    uv = bootstrap / "bin/uv"
    if not uv.is_file():
        print(f"Bootstrapping uv=={UV_VERSION} in {bootstrap}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(bootstrap),
                        "--disable-pip-version-check", "--no-deps", "--only-binary=:all:",
                        "--upgrade", f"uv=={UV_VERSION}"], check=True)
    pinned_python = ".".join(map(str, BOLTZ_PYTHON))
    environment = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(RUNTIME / "python")}
    command = [str(uv), "--no-config"]
    subprocess.run([*command, "venv", "--managed-python", "--python", pinned_python,
                    "--allow-existing", str(env)], env=environment, check=True)
    python = str(env / "bin/python")
    subprocess.run([*command, "pip", "install", "--python", python, "--no-cache",
                    "-r", str(requirements)], env=environment, check=True)
    subprocess.run([*command, "pip", "check", "--python", python], env=environment, check=True)


def executable(project, install_deps):
    if not Path("/content").is_dir():
        raise RuntimeError("Run Boltz-2 from a Colab GPU runtime")
    requirements = project / "requirements/requirements-boltz.txt"
    env = RUNTIME / f"venv-py{'.'.join(map(str, BOLTZ_PYTHON))}-{sha256(requirements)[:12]}"
    python = env / "bin/python"
    marker = env / "uv-check.json"
    if not marker.is_file():
        if not install_deps:
            raise RuntimeError("Boltz-2 has not been installed on this VM. Pass --install-deps")
        print(f"Installing isolated Boltz-2 environment in {env}", flush=True)
        install_environment(env, requirements)
    status_script = (
        "import json, sys, torch; from importlib import metadata; "
        "print(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, "
        "'boltz': metadata.version('boltz'), 'cuda': torch.version.cuda, "
        "'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None, "
        "'bf16': torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8}))"
    )
    versions = json.loads(subprocess.check_output([str(python), "-c", status_script], text=True))
    if not versions["bf16"]:
        raise RuntimeError("Boltz-2 uses BF16. Select an L4 or another BF16-capable CUDA GPU")
    if versions["boltz"] != "2.2.1":
        raise RuntimeError("Installed Boltz does not match the 2.2.1 lock")
    if versions["python"] != ".".join(map(str, BOLTZ_PYTHON)):
        raise RuntimeError("Installed Python does not match the Boltz-2 runtime lock")
    boltz = env / "bin/boltz"
    if not marker.is_file():
        subprocess.run([str(boltz), "predict", "--help"], stdout=subprocess.DEVNULL, check=True)
        save_json(marker, {"requirements_sha256": sha256(requirements), "uv": UV_VERSION})
        print(f"Boltz-2 environment ready: {versions}", flush=True)
    return boltz, versions


def verified_checkpoint(cache):
    target = cache / CHECKPOINT
    if target.is_file() and sha256(target) == WEIGHT_SHA256:
        return target
    urls = [f"{ASSET_URL}/{CHECKPOINT}", f"https://model-gateway.boltz.bio/{CHECKPOINT}"]
    for url in urls:
        try:
            print(f"Downloading verified structure checkpoint from {url}", flush=True)
            with atomic_file(target) as working:
                with urlopen(url, timeout=90) as source, working.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                if sha256(working) != WEIGHT_SHA256:
                    raise ValueError("Boltz-2 structure checkpoint SHA-256 mismatch")
            return target
        except (URLError, TimeoutError, ValueError) as error:
            print(f"Checkpoint source failed verification: {error}", flush=True)
    raise RuntimeError("Unable to download the verified structure checkpoint from upstream")


def read_confidence(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    confidence = {field: float(data[field]) for field in CONFIDENCE_FIELDS}
    if any(not math.isfinite(number) for number in confidence.values()):
        raise ValueError("Non-finite Boltz confidence summary")
    return confidence


def artifacts(output, case):
    case_dir = output / "predictions" / case.job
    return {"yaml": case_dir / "input.yaml", "mmcif": case_dir / "model.cif",
            "confidence": case_dir / "confidence.json", "receipt": case_dir / "receipt.json"}


def matching_receipt(paths, case, config):
    try:
        receipt = json.loads(paths["receipt"].read_text(encoding="utf-8"))
        if receipt["fv_sha256"] != case.key or receipt["config_sha256"] != json_hash(config):
            return None
        if receipt["files"] != {name: sha256(path) for name, path in paths.items() if name != "receipt"}:
            return None
        return receipt
    except (OSError, ValueError, KeyError, TypeError):
        return None


def predict_case(case, output, boltz, cache, checkpoint, config, environment):
    paths = artifacts(output, case)
    print(f"{case.sample_id} Boltz starting", flush=True)
    with TemporaryDirectory(dir=RUNTIME, prefix="prediction-") as work_dir:
        work = Path(work_dir)
        target = work / f"{case.job}.yaml"
        target.write_text(yaml_input(case), encoding="utf-8")
        command = [str(boltz), "predict", str(target), "--cache", str(cache), "--checkpoint",
                   str(checkpoint), "--out_dir", str(work), "--no_kernels"]
        for option, value in MODEL_OPTIONS.items():
            command.extend((f"--{option}", str(value)))
        subprocess.run(command, check=True)
        result = work / f"boltz_results_{case.job}" / "predictions" / case.job
        sources = {
            "yaml": target, "mmcif": result / f"{case.job}_model_0.cif",
            "confidence": result / f"confidence_{case.job}_model_0.json",
        }
        read_confidence(sources["confidence"])
        with sources["mmcif"].open(encoding="utf-8") as stream:
            if not stream.readline().startswith("data_"):
                raise ValueError(f"Invalid Boltz mmCIF header for {case.sample_id}")
        for name, source in sources.items():
            with atomic_file(paths[name]) as candidate:
                shutil.copyfile(source, candidate)
        save_json(paths["receipt"], {
            "fv_sha256": case.key, "config_sha256": json_hash(config), "environment": environment,
            "files": {name: sha256(paths[name]) for name in sources},
        })
    print(f"{case.sample_id} Boltz saved", flush=True)


def predict(project, cases, selection, output, install_deps):
    config = inference_config(project)
    requested = [(case, artifacts(output, case)) for case in cases]
    pending = [case for case, paths in requested if not matching_receipt(paths, case, config)]
    failures = {}
    if pending:
        boltz, environment = executable(project, install_deps)
        cache = RUNTIME / "assets"
        checkpoint = verified_checkpoint(cache)
        for case in pending:
            try:
                predict_case(case, output, boltz, cache, checkpoint, config, environment)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                failures[case.sample_id] = f"{type(error).__name__}: {error}"
                print(f"{case.sample_id} Boltz error: {error}", file=sys.stderr, flush=True)
                # A failed CLI invocation can indicate a shared environment error.
                if isinstance(error, subprocess.CalledProcessError):
                    break
    records = []
    for case, paths in requested:
        receipt = matching_receipt(paths, case, config)
        records.append({
            "sample_id": case.sample_id, "reason": case.reason, "job": case.job,
            "fv_sha256": case.key, "status": "ok" if receipt else "missing_or_invalid",
            "error": failures.get(case.sample_id),
            "receipt_sha256": sha256(paths["receipt"]) if receipt else None,
            "abody_reference_sha256": sha256(case.abody_path),
        })
    save_json(output / "boltz_run_manifest.json", {
        "selection_sha256": sha256(selection),
        "holdout_sequence_file_sha256": sha256(project / "data/holdout_sequences.csv"),
        "inference": config, "cases": records,
    })
    complete = sum(row["status"] == "ok" for row in records)
    print(f"Complete Boltz outputs: {complete}/{len(cases)} in {output}", flush=True)
    return 0 if complete == len(cases) else 1


def matching_models(case, mmcif):
    from Bio.PDB import MMCIFParser
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.SeqUtils import seq1

    reference = read_fv(case.abody_path)
    raw = MMCIFParser(QUIET=True, auth_chains=False, auth_residues=False).get_structure(case.job, mmcif)[0]
    chains = {chain.id: (chain_sequence(chain), chain) for chain in raw}
    if len(chains) != 2:
        raise ValueError("Boltz structure does not have exactly two protein chains")
    comparison = Model(0)
    used = set()
    for chain_id, sequence in zip(CHAIN_IDS, (case.vh, case.vl)):
        matches = [(key, chain) for key, (seq, chain) in chains.items() if seq == sequence and key not in used]
        if len(matches) > 1:
            matches = [(key, chain) for key, chain in matches if key == chain_id]
        if len(matches) != 1:
            raise ValueError(f"Cannot unambiguously match Boltz chain {chain_id} to its full input")
        key, chain = matches[0]
        used.add(key)
        trimmed = chain_sequence(reference[chain_id])
        offset = sequence.find(trimmed)
        if offset < 0 or sequence.find(trimmed, offset + 1) >= 0:
            raise ValueError(f"ABodyBuilder2 chain {chain_id} does not map uniquely to its full input")
        match = Chain(chain_id)
        moving_residues = list(chain)[offset:offset + len(trimmed)]
        for fixed, moving in zip(reference[chain_id], moving_residues, strict=True):
            if seq1(fixed.resname) != seq1(moving.resname) or seq1(moving.resname) not in MAX_ASA:
                raise ValueError(f"Residue identity changed in chain {chain_id}")
            moving = moving.copy()
            moving.id = fixed.id
            for atom in list(moving):
                if atom.element.upper() in {"H", "D"}:
                    moving.detach_child(atom.id)
            if not (BACKBONE - {"OXT"}).issubset(atom.name for atom in moving):
                raise ValueError(f"Missing backbone atom in Boltz chain {chain_id}, {fixed.id}")
            match.add(moving)
        comparison.add(match)
    return reference, comparison


def rmsd(reference, aligned):
    import numpy as np

    return float(np.sqrt(np.mean(np.sum((reference - aligned) ** 2, axis=1))))


def superposition(reference, moving):
    import numpy as np

    if len(reference) < 3 or not np.isfinite(reference).all() or not np.isfinite(moving).all():
        raise ValueError("A Cα fit requires at least three finite matched positions")
    ref_center = reference.mean(axis=0)
    mov_center = moving.mean(axis=0)
    left, _, right = np.linalg.svd((moving - mov_center).T @ (reference - ref_center))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rotation = left @ right
    return rotation, ref_center - mov_center @ rotation


def compare_case(case, paths):
    import numpy as np

    reference, moving = matching_models(case, paths["mmcif"])
    confidence = read_confidence(paths["confidence"])
    fixed = {chain: np.array([res["CA"].coord for res in reference[chain]], dtype=float) for chain in CHAIN_IDS}
    movable = {chain: np.array([res["CA"].coord for res in moving[chain]], dtype=float) for chain in CHAIN_IDS}
    all_fixed = np.concatenate([fixed[chain] for chain in CHAIN_IDS])
    all_moving = np.concatenate([movable[chain] for chain in CHAIN_IDS])
    rotation, shift = superposition(all_fixed, all_moving)
    h_rotation, h_shift = superposition(fixed["H"], movable["H"])
    l_rotation, l_shift = superposition(fixed["L"], movable["L"])
    framework = np.array([not is_cdr(res.id[1]) for res in reference["H"]], dtype=bool)
    cdrh3 = np.array([105 <= res.id[1] <= 117 for res in reference["H"]], dtype=bool)
    fw_rotation, fw_shift = superposition(fixed["H"][framework], movable["H"][framework])
    fixed_contacts, moving_contacts = get_contacts(reference), get_contacts(moving)
    intersection = len(fixed_contacts & moving_contacts)
    union = len(fixed_contacts | moving_contacts)
    result = {
        "vh_ca_n": len(fixed["H"]), "vl_ca_n": len(fixed["L"]),
        "vh_raw_coverage": len(fixed["H"]) / len(case.vh), "vl_raw_coverage": len(fixed["L"]) / len(case.vl),
        "fv_ca_rmsd_a": rmsd(all_fixed, all_moving @ rotation + shift),
        "vh_ca_rmsd_a": rmsd(fixed["H"], movable["H"] @ h_rotation + h_shift),
        "vl_ca_rmsd_a": rmsd(fixed["L"], movable["L"] @ l_rotation + l_shift),
        "vl_rmsd_after_vh_fit_a": rmsd(fixed["L"], movable["L"] @ h_rotation + h_shift),
        "cdrh3_ca_n": int(cdrh3.sum()),
        "cdrh3_rmsd_after_vh_framework_fit_a": (
            rmsd(fixed["H"][cdrh3], movable["H"][cdrh3] @ fw_rotation + fw_shift) if cdrh3.any() else None
        ),
        "interface_contact_intersection": intersection, "interface_contact_union": union,
        "interface_contact_jaccard": intersection / union if union else None,
        "abody_mean_ensemble_error_a": case.abody_error,
        **{f"boltz_{field}": value for field, value in confidence.items()},
    }
    abody_features, boltz_features = describe_fv(reference), describe_fv(moving)
    for field in FEATURE_COLUMNS:
        name = field.removeprefix("structure_")
        abody_value, boltz_value = abody_features[field], boltz_features[field]
        if not math.isfinite(abody_value) or not math.isfinite(boltz_value):
            raise ValueError(f"Non-finite matched-region descriptor: {name}")
        result.update({f"abody_{name}": abody_value, f"boltz_{name}": boltz_value,
                       f"delta_boltz_minus_abody_{name}": boltz_value - abody_value})
    return result


def compare(project, cases, selection, output):
    config = inference_config(project)
    rows = []
    receipts = {}
    references = {}
    for case in cases:
        paths = artifacts(output, case)
        row = {"sample_id": case.sample_id, "reason": case.reason, "job": case.job}
        references[case.sample_id] = sha256(case.abody_path)
        if not matching_receipt(paths, case, config):
            row.update(status="missing_or_invalid_prediction", error="No complete matching Boltz receipt")
        else:
            receipts[case.sample_id] = sha256(paths["receipt"])
            try:
                row.update(compare_case(case, paths), status="ok")
            except (OSError, ValueError, KeyError) as error:
                row.update(status="comparison_error", error=f"{type(error).__name__}: {error}")
        rows.append(row)
    feature_fields = [f"{prefix}_{field.removeprefix('structure_')}"
                      for field in FEATURE_COLUMNS for prefix in ("abody", "boltz", "delta_boltz_minus_abody")]
    columns = ["sample_id", "reason", "job", "status", "error", *GEOMETRY_FIELDS,
               *(f"boltz_{field}" for field in CONFIDENCE_FIELDS), *feature_fields]
    table = output / "boltz_comparison.csv"
    write_csv(table, columns, rows)
    complete = sum(row["status"] == "ok" for row in rows)
    save_json(output / "boltz_comparison_manifest.json", {
        "selection_sha256": sha256(selection), "input_receipts_sha256": receipts,
        "abody_references_sha256": references, "comparison_table_sha256": sha256(table),
        "n_case_requested": len(rows), "n_case_compared": complete,
        "coordinate_match": "exact_raw_sequence_chains_shared_contiguous_IMGT_region",
        "interpretation": "selection-dependent agreement between computational structure predictions",
    })
    print(f"Compared {complete}/{len(rows)} cases in {table}", flush=True)
    return 0 if complete == len(rows) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "compare"))
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--install-deps", action="store_true", help="Install the isolated Boltz environment")
    args = parser.parse_args()
    if args.action == "compare" and args.install_deps:
        parser.error("--install-deps is for predict. Colab's stage runner installs comparison dependencies")
    project = args.project_dir.resolve()
    cases, selection = load_cases(project)
    output = project / "results/holdout/boltz"
    if args.action == "predict":
        return predict(project, cases, selection, output, args.install_deps)
    return compare(project, cases, selection, output)


if __name__ == "__main__":
    raise SystemExit(main())
