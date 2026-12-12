"""Run Colab Fv prediction and interpretable surface and interface descriptors.

ABodyBuilder2 predicts IMGT-numbered Fv models (Abanades et al. 2023,
doi:10.1038/s42003-023-04927-7). Tien et al. 2013 residue maximum ASA
values (doi:10.1371/journal.pone.0080635) normalize static solvent exposure.
The static SAP-like score summarizes exposed hydrophobic side chains on a
single predicted model. SASA is calculated on heavy atoms with a 1.4 Å
probe and 100 points per atom. Surface charge uses a simple pH 7.4 model.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
from contextlib import contextmanager, redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile


CACHE_FORMAT = 1
CHAIN_IDS = ("H", "L")
HYDROPHOBIC = set("AVILMFWY")
MAX_ASA = dict(zip(
    "ARNDCQEGHILKMFPSTWYV",
    [129, 274, 195, 193, 167, 225, 223, 104, 224, 197, 201, 236, 224, 240,
     159, 155, 172, 285, 263, 174],
))
BACKBONE = {"N", "CA", "C", "O", "OXT"}
RESIDUE_CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 1 / (1 + 10**1.4)}
FEATURE_COLUMNS = (
    "structure_hydrophobic_sasa_fraction",
    "structure_cdr_hydrophobic_sasa_fraction",
    "structure_largest_hydrophobic_patch_a2",
    "structure_sap_like_max",
    "structure_vh_exposed_charge",
    "structure_vl_exposed_charge",
    "structure_exposed_charge_asymmetry",
    "structure_interface_contacts",
    "structure_buried_sasa_a2",
)
OUTPUT_COLUMNS = (
    "sample_id", "structure_key", "structure_status", "structure_error",
    "pdb_file", "structure_mean_ensemble_error_a", *FEATURE_COLUMNS,
)


def fv_key(vh, vl):
    return hashlib.sha256(f"{vh}|{vl}".encode("ascii")).hexdigest()


def load_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"sample_id", "vh", "vl"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Input is missing columns: {', '.join(sorted(missing))}")
        samples = []
        ids = set()
        for row in reader:
            sample_id = (row.get("sample_id") or "").strip()
            vh = (row.get("vh") or "").strip().upper()
            vl = (row.get("vl") or "").strip().upper()
            if not sample_id or sample_id in ids:
                raise ValueError(f"Missing or duplicate sample_id on line {reader.line_num}")
            if not vh or not vl or (set(vh + vl) - MAX_ASA.keys()):
                raise ValueError(f"Non-canonical or empty VH/VL sequence for {sample_id}")
            key = fv_key(vh, vl)
            provided_key = (row.get("fv_sha256") or "").strip()
            if provided_key and provided_key != key:
                raise ValueError(f"FV hash differs from the manifest for {sample_id}")
            samples.append((sample_id, vh, vl, key))
            ids.add(sample_id)
    if not samples:
        raise ValueError("The input manifest is empty")
    return samples


@contextmanager
def atomic_file(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=".working_", suffix=destination.suffix, delete=False
    ) as handle:
        candidate = Path(handle.name)
    try:
        yield candidate
        candidate.replace(destination)
    finally:
        candidate.unlink(missing_ok=True)


def write_csv(destination, columns, rows):
    with atomic_file(destination) as candidate:
        with candidate.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def load_cached(cache, key):
    path = cache / f"{key}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("cache_format") != CACHE_FORMAT or data.get("structure_key") != key:
        raise ValueError(f"Unexpected structure cache format in {path}")
    if data.get("structure_status") == "ok" and not (cache / data["pdb_file"]).is_file():
        return None
    return data


def write_cache(cache, key, result):
    record = {"cache_format": CACHE_FORMAT, "structure_key": key, **result}
    with atomic_file(cache / f"{key}.json") as candidate:
        candidate.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    return record


def read_fv(path):
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1

    parser = MMCIFParser(QUIET=True) if path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    model = parser.get_structure(path.stem, path)[0]
    if set(chain.id for chain in model) != set(CHAIN_IDS):
        raise ValueError("Expected exactly the H and L chains")
    for chain in model:
        for residue in list(chain):
            if residue.id[0] != " " or seq1(residue.resname) not in MAX_ASA:
                raise ValueError(f"Unexpected residue {residue.resname} in chain {chain.id}")
            for atom in list(residue):
                if atom.element.upper() in {"H", "D"}:
                    residue.detach_child(atom.id)
            if not BACKBONE.difference({"OXT"}).issubset(atom.name for atom in residue):
                raise ValueError(f"A backbone atom is missing in chain {chain.id}, position {residue.id}")
        if len(chain) < 80:
            raise ValueError(f"Variable region {chain.id} is too short")
    return model


def chain_sequence(chain):
    from Bio.SeqUtils import seq1

    return "".join(seq1(residue.resname) for residue in chain)


def is_cdr(position):
    return 27 <= position <= 38 or 56 <= position <= 65 or 105 <= position <= 117


def get_contacts(model):
    from scipy.spatial import cKDTree

    heavy_atoms = [(index, atom.coord) for index, residue in enumerate(model["H"]) for atom in residue]
    light_atoms = [(index, atom.coord) for index, residue in enumerate(model["L"]) for atom in residue]
    heavy_tree = cKDTree([coord for _, coord in heavy_atoms])
    light_tree = cKDTree([coord for _, coord in light_atoms])
    return {
        (heavy_atoms[heavy_index][0], light_atoms[light_index][0])
        for heavy_index, neighbors in enumerate(heavy_tree.query_ball_tree(light_tree, r=4.5))
        for light_index in neighbors
    }


def largest_patch(areas, neighbor_lists, hydrophobic_indices):
    unvisited = set(hydrophobic_indices)
    largest = 0.0
    while unvisited:
        to_visit = [unvisited.pop()]
        area = 0.0
        while to_visit:
            center = to_visit.pop()
            area += areas[center]
            new_neighbors = unvisited.intersection(neighbor_lists[center])
            unvisited.difference_update(new_neighbors)
            to_visit.extend(sorted(new_neighbors))
        largest = max(largest, area)
    return largest


def describe_fv(model):
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.SeqUtils import seq1
    from scipy.spatial import cKDTree

    sasa_engine = ShrakeRupley(probe_radius=1.4, n_points=100)
    sasa_engine.compute(model, level="R")
    residues = [(chain_id, residue) for chain_id in CHAIN_IDS for residue in model[chain_id]]
    codes = [seq1(residue.resname) for _, residue in residues]
    areas = [float(residue.sasa) for _, residue in residues]
    side_chain_sasa = [
        sum(atom.sasa for atom in residue if atom.name not in BACKBONE)
        for _, residue in residues
    ]
    exposed_side_chains = [min(1.0, area / MAX_ASA[code]) for area, code in zip(side_chain_sasa, codes)]
    is_hydrophobic = [code in HYDROPHOBIC for code in codes]
    cdr_mask = [is_cdr(residue.id[1]) for _, residue in residues]
    full_area = sum(areas)
    cdr_area = sum(area for area, in_cdr in zip(areas, cdr_mask) if in_cdr)
    if full_area <= 0 or cdr_area <= 0:
        raise ValueError("Fv or CDR has zero accessible surface area")

    # Using Cβ where available keeps the neighborhood definition consistent
    # across side-chain conformations. Glycine uses Cα.
    centers = [residue["CB" if "CB" in residue else "CA"].coord for _, residue in residues]
    neighbor_lists = cKDTree(centers).query_ball_point(centers, r=8.0)
    hydrophobic_indices = [
        index for index, code in enumerate(codes)
        if is_hydrophobic[index] and exposed_side_chains[index] >= 0.15
    ]
    patch_sasa = largest_patch(side_chain_sasa, neighbor_lists, hydrophobic_indices)
    sap_like = max(
        sum(exposed_side_chains[index] for index in neighbors if is_hydrophobic[index])
        for neighbors in neighbor_lists
    )
    exposed_charge = {
        chain_id: sum(
            RESIDUE_CHARGE.get(code, 0) * exposure
            for (residue_chain, _), code, exposure in zip(residues, codes, exposed_side_chains)
            if residue_chain == chain_id
        )
        for chain_id in CHAIN_IDS
    }
    isolated_area = 0.0
    for chain in model:
        sasa_engine.compute(chain, level="C")
        isolated_area += float(chain.sasa)
    return {
        "structure_hydrophobic_sasa_fraction": sum(
            area for area, hydrophobic in zip(areas, is_hydrophobic) if hydrophobic
        ) / full_area,
        "structure_cdr_hydrophobic_sasa_fraction": sum(
            area for area, hydrophobic, in_cdr in zip(areas, is_hydrophobic, cdr_mask)
            if hydrophobic and in_cdr
        ) / cdr_area,
        "structure_largest_hydrophobic_patch_a2": patch_sasa,
        "structure_sap_like_max": sap_like,
        "structure_vh_exposed_charge": exposed_charge["H"],
        "structure_vl_exposed_charge": exposed_charge["L"],
        "structure_exposed_charge_asymmetry": abs(exposed_charge["H"] - exposed_charge["L"]),
        "structure_interface_contacts": len(get_contacts(model)),
        "structure_buried_sasa_a2": max(0.0, isolated_area - full_area),
    }


def predict_structure(predictor, vh, vl, destination, threads):
    started = time.monotonic()
    prediction = predictor.predict({"H": vh, "L": vl})
    with atomic_file(destination) as candidate:
        # ImmuneBuilder writes a PDB even when refinement fails and reports
        # failure on stdout. Keep those cases out of the primary feature table.
        refine_log = io.StringIO()
        with redirect_stdout(refine_log):
            prediction.save(str(candidate), n_threads=threads)
        if "FAILED TO REFINE" in refine_log.getvalue():
            raise ValueError("ABodyBuilder2 refinement did not pass its geometry checks")
        model = read_fv(candidate)
        if chain_sequence(model["H"]) not in vh or chain_sequence(model["L"]) not in vl:
            raise ValueError("PDB chain sequence mismatch after IMGT trimming")
        descriptors = describe_fv(model)
        if not all(math.isfinite(value) for value in descriptors.values()):
            raise ValueError("Non-finite structure descriptor")
        mean_error = float(prediction.error_estimates.mean(0).sqrt().mean().item())
    return {
        "structure_status": "ok",
        "pdb_file": destination.name,
        "structure_mean_ensemble_error_a": mean_error,
        "runtime_seconds": round(time.monotonic() - started, 2),
        **descriptors,
    }


def abody(args):
    from Bio.PDB import PDBParser  # Fail early on missing global dependencies.
    from ImmuneBuilder import ABodyBuilder2
    from scipy.spatial import cKDTree

    samples = load_manifest(args.input)
    package_version = version("ImmuneBuilder")
    # One cache record for each distinct input Fv, reusable across batches.
    results = {}
    predictor = None
    attempted = 0
    for sample_id, vh, vl, key in samples:
        if key in results:
            continue
        cached = load_cached(args.cache, key)
        compatible = cached is not None and cached.get("immune_builder_version") == package_version
        if compatible and (cached["structure_status"] == "ok" or not args.retry_failures):
            results[key] = cached
            continue
        if args.limit is not None and attempted >= args.limit:
            results[key] = {"structure_key": key, "structure_status": "pending"}
            continue
        if predictor is None:
            weights_dir = args.input.parent / "weights/abodybuilder2"
            weights_dir.mkdir(parents=True, exist_ok=True)
            predictor = ABodyBuilder2(numbering_scheme="imgt", weights_dir=str(weights_dir))
        attempted += 1
        try:
            result = predict_structure(predictor, vh, vl, args.cache / f"{key}.pdb", args.threads)
        except Exception as error:
            message = str(error).split("\n", 1)[0][:240]
            result = {"structure_status": "error", "structure_error": f"{type(error).__name__}: {message}"}
        results[key] = write_cache(args.cache, key, {"immune_builder_version": package_version, **result})
        print(f"{sample_id} {result['structure_status']} {result.get('runtime_seconds', '')}", flush=True)

    write_csv(args.features, OUTPUT_COLUMNS, (
        {"sample_id": sample_id, **results[key]} for sample_id, _, _, key in samples
    ))
    counts = {status: sum(row["structure_status"] == status for row in results.values())
              for status in ("ok", "error", "pending")}
    print(json.dumps({"unique_fv": len(results), "attempted_this_run": attempted, **counts}))
    if not counts["ok"] and (attempted or not counts["pending"]):
        print(f"No Fv predicted successfully. See {args.features} for the errors.", file=sys.stderr)
        return 1
    return 0


def boltz_inputs(args):
    sample_ids = args.ids.read_text(encoding="utf-8-sig").splitlines()
    chosen = list(dict.fromkeys(value.strip() for value in sample_ids if value.strip()))
    if not chosen:
        raise ValueError("Select at least one sample_id for the Boltz pilot")
    manifest = {sample_id: key for sample_id, _, _, key in load_manifest(args.input)}
    prepared = []
    for sample_id in chosen:
        if sample_id not in manifest:
            raise ValueError(f"Unknown Boltz sample_id {sample_id}")
        key = manifest[sample_id]
        record = load_cached(args.cache, key)
        if not record or record["structure_status"] != "ok":
            raise ValueError(f"A successful ABodyBuilder2 model is needed for {sample_id}")
        model = read_fv(args.cache / record["pdb_file"])
        # Use the exact residues retained by ABodyBuilder2's IMGT numbering.
        sections = ["version: 1", "sequences:"]
        for chain_id in CHAIN_IDS:
            sections.extend((
                "  - protein:", f"      id: {chain_id}",
                f"      sequence: {chain_sequence(model[chain_id])}",
            ))
            if args.msa == "single":
                sections.append("      msa: empty")
        job_id = f"fv_{hashlib.sha256(sample_id.encode('utf-8')).hexdigest()[:16]}"
        prepared.append((sample_id, job_id, key, "\n".join(sections) + "\n"))
    for _, job_id, _, content in prepared:
        with atomic_file(args.output_dir / f"{job_id}.yaml") as candidate:
            candidate.write_text(content, encoding="utf-8")
    write_csv(args.jobs, ("sample_id", "job_id", "structure_key", "msa"), (
        {"sample_id": sample_id, "job_id": job_id, "structure_key": key, "msa": args.msa}
        for sample_id, job_id, key, _ in prepared
    ))
    print(f"Prepared {len(prepared)} Boltz input files in {args.output_dir}")
    return 0


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("abody", help="Predict Fv models and extract static descriptors")
    command.add_argument("--input", type=Path, required=True, help="CSV with sample_id, vh, vl")
    command.add_argument("--cache", type=Path, required=True, help="Persistent structure and descriptor cache")
    command.add_argument("--features", type=Path, required=True, help="Output sample-level feature CSV")
    command.add_argument("--limit", type=int, help="Maximum number of newly attempted unique Fv models")
    command.add_argument("--threads", type=int, default=-1, help="Positive values use CPU refinement threads")
    command.add_argument("--retry-failures", action="store_true", help="Try previously failed samples again")
    command.set_defaults(handler=abody)
    command = commands.add_parser("boltz-inputs", help="Prepare matched dual-chain Fv YAML inputs for Boltz-2")
    command.add_argument("--input", type=Path, required=True, help="Same sample manifest as abody")
    command.add_argument("--ids", type=Path, required=True, help="Text file with one selected sample_id per line")
    command.add_argument("--cache", type=Path, required=True, help="Existing successful abody cache")
    command.add_argument("--output-dir", type=Path, required=True, help="Directory for the Boltz YAML files")
    command.add_argument("--jobs", type=Path, required=True, help="CSV mapping sample IDs to Boltz job IDs")
    command.add_argument("--msa", choices=("server", "single"), default="server")
    command.set_defaults(handler=boltz_inputs)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "abody":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.threads != -1 and args.threads < 1:
            parser.error("--threads must be -1 or positive")
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
