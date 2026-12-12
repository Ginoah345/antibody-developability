"""Static Fv descriptors for IMGT-numbered H and L chains.

Exposure normalization follows Tien et al. (doi:10.1371/journal.pone.0080635).
Input coordinates must already be available. The local score is a static proxy.
"""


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
