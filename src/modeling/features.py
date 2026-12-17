"""Per-Fv resumable caches. No assay values enter this module."""
from collections import Counter
from pathlib import Path
import time

import numpy as np
import boltz_review as br
import structure as st
from run_stage import ASSETS, OUT, ROOT, check, deadline, digest, dump, read, original

CACHE = OUT / "cache"
BOLTZ = OUT / "boltz_11"
ESM = "facebook/esm2_t6_8M_UR50D"
REV = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"


def esm(frame):
    import torch
    from transformers import AutoModel, AutoTokenizer
    target = CACHE / "esm.npz"
    keys = frame.fv_sha256.tolist()
    if committed(target, [REV, keys]):
        return
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(ESM, revision=REV)
    model = AutoModel.from_pretrained(ESM, revision=REV, use_safetensors=True, add_pooling_layer=False).eval()
    vectors = []
    with torch.inference_mode():
        for row in frame.itertuples():
            deadline()
            pair = []
            for chain in (row.vh, row.vl):
                inputs = tokenizer(chain, return_tensors="pt")
                check(inputs.input_ids.shape[1] == len(chain) + 2, "ESM token count")
                pair.append(model(**inputs).last_hidden_state.mean(1)[0].numpy())
            vectors.append(np.concatenate(pair))
    save(target, [REV, keys], x=np.stack(vectors))


def path(kind, key):
    return CACHE / kind / (key + ".npz")


def committed(file, inputs):
    meta = file.with_suffix(".json")
    if not meta.exists() or not file.exists():
        return False
    receipt = read(meta)
    check(receipt["sha256"] == digest(file) and receipt["inputs"] == inputs, f"Invalid cache {file}")
    return True


def save(file, inputs, **arrays):
    check(all(np.isfinite(x).all() for x in arrays.values()), file)
    with st.atomic_file(file) as tmp:
        np.savez_compressed(tmp, **arrays)
    dump(file.with_suffix(".json"), {"inputs": inputs, "sha256": digest(file)})


def references(df, src, install, log):
    predictor = None
    for row in df.itertuples():
        deadline()
        key = row.fv_sha256
        target = CACHE / "refs" / (key + ".pdb")
        missing = target.with_suffix(".missing.json")
        if missing.exists():
            check(read(missing)["key"] == key, key)
            continue
        if committed(target, key):
            continue
        raw = ASSETS / "views" / (key + ".pdb")
        if not raw.exists():
            raw = ASSETS / "fixed" / (row.sample_id + ".pdb")
        if not raw.exists():
            base = src / "results/abody_cache"
            item = st.load_cached(base, key)
            if item and item["structure_status"] == "ok" and item.get("immune_builder_version") == "1.2":
                raw = base / item["pdb_file"]
                check(raw.resolve().is_relative_to(base.resolve()), key)
        if not raw.exists():
            if predictor is None:
                check(not log.offline, "Offline test requires existing coordinates")
                if install:
                    original.install(ROOT, "structure", log)
                from ImmuneBuilder import ABodyBuilder2
                weights = Path("/content/v3_abody_weights")
                weights.mkdir(exist_ok=True)
                predictor = ABodyBuilder2(numbering_scheme="imgt", weights_dir=str(weights))
            try:
                st.predict_structure(predictor, row.vh, row.vl, target, 2)
            except ValueError as exc:
                # The numbering reference is required for comparing views. Never
                # silently continue through software, filesystem or GPU failures.
                dump(missing, {"key": key, "reason": str(exc)})
                print("No valid numbering reference", row.sample_id, exc, flush=True)
                continue
            raw = target
        model = st.read_fv(raw)
        for cid, seq in zip(st.CHAIN_IDS, (row.vh, row.vl)):
            check(seq.count(st.chain_sequence(model[cid])) == 1, row.sample_id)
        if raw != target:
            with st.atomic_file(target) as tmp:
                tmp.write_bytes(raw.read_bytes())
        dump(target.with_suffix(".json"), {"inputs": key, "sha256": digest(target), "origin": str(raw)})
        print("reference", row.sample_id, raw.name, flush=True)


def region(position):
    for group, (lo, hi) in enumerate(((27, 38), (56, 65), (105, 117))):
        if lo <= position <= hi:
            return group
    return 3


def descriptors(model, row):
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.SeqUtils import seq1
    whole = st.describe_fv(model)
    sasa = ShrakeRupley(probe_radius=1.4, n_points=100)
    sasa.compute(model, level="R")
    contacts = st.get_contacts(model)
    x, groups, indices = [], [], []
    for c, (cid, seq) in enumerate(zip(st.CHAIN_IDS, (row.vh, row.vl))):
        chain = model[cid]
        start = seq.index(st.chain_sequence(chain)) + (len(row.vh) if c else 0)
        joint = [r.sasa for r in chain]
        sasa.compute(chain, level="R")
        counts = Counter(pair[c] for pair in contacts)
        for i, res in enumerate(chain):
            aa = seq1(res.resname)
            rel = min(1., joint[i] / st.MAX_ASA[aa])
            x.append([rel, rel * (aa in st.HYDROPHOBIC), rel * st.RESIDUE_CHARGE.get(aa, 0.),
                      counts[i], max(0., res.sasa - joint[i])])
            groups.append(4 * c + region(res.id[1]))
            indices.append(start + i)
    check(set(groups) == set(range(8)), "Missing IMGT region")
    return np.asarray(x, np.float32), np.array([whole[k] for k in st.FEATURE_COLUMNS], np.float32), \
        np.asarray(groups), np.asarray(indices)


def paired(case, cif, row):
    ref, alt = br.matching_models(case, cif)
    a, ga, group, idx = descriptors(ref, row)
    b, gb, g2, i2 = descriptors(alt, row)
    check(np.array_equal(group, g2) and np.array_equal(idx, i2), case.sample_id)
    return dict(residue=np.stack([a, b]), global9=np.stack([ga, gb]), group=group, indices=idx)


def views(df, install):
    env = None
    config = br.inference_config(ROOT)
    for row in df.itertuples():
        deadline()
        key = row.fv_sha256
        ref = CACHE / "refs" / (key + ".pdb")
        missing = ref.with_suffix(".missing.json")
        if missing.exists():
            check(read(missing)["key"] == key, key)
            file = path("views", key)
            if not committed(file, [key, "sequence_only"]):
                save(file, [key, "sequence_only"], available=np.array([False, False]),
                     residue=np.zeros((2, 8, 5), np.float32), global9=np.zeros((2, 9), np.float32),
                     group=np.arange(8), indices=np.arange(8))
            continue
        check(committed(ref, key), "Run refs first")
        case = br.Case(row.sample_id, "development", key, row.vh, row.vl, ref, 0.)
        cif = ASSETS / "views" / (key + ".cif")
        archived = cif.exists()
        t0 = time.monotonic()
        if not archived:
            paths = br.artifacts(BOLTZ, case)
            if not br.matching_receipt(paths, case, config):
                if env is None:
                    binary, env = br.executable(ROOT, install)
                    cache = br.RUNTIME / "assets"
                    checkpoint = br.verified_checkpoint(cache)
                deadline()
                br.predict_case(case, BOLTZ, binary, cache, checkpoint, config, env)
                check(br.matching_receipt(paths, case, config), key)
            cif = paths["mmcif"]
        inputs = [key, digest(ref), digest(cif), br.json_hash(config)]
        file = path("views", key)
        if not committed(file, inputs):
            try:
                fields = paired(case, cif, row)
                fields["available"] = np.array([True, True])
            except ValueError as exc:
                if archived:
                    raise
                single, glob, groups, idx = descriptors(st.read_fv(ref), row)
                fields = dict(available=np.array([True, False]), residue=np.stack([single, single]),
                              global9=np.stack([glob, glob]), group=groups, indices=idx)
                dump(file.with_suffix(".fallback.json"), {"key": key, "reason": str(exc)})
            save(file, inputs, **fields)
            print("views", row.sample_id, "V2" if archived else "V3", round(time.monotonic()-t0, 2), flush=True)


def embeddings(df):
    import torch
    from models import PairedAbLang, ABLANG_REVISION
    todo = [i for i, key in df.fv_sha256.items() if not committed(path("seq", key), [key, ABLANG_REVISION])]
    if not todo:
        return
    frame = df.loc[todo].reset_index(drop=True)
    model = PairedAbLang(frame, "cuda", 8)
    for start in range(0, len(frame), 8):
        deadline()
        batch = slice(start, start + 8)
        with torch.inference_mode(), model.autocast():
            hidden = model.encoder(model.tokens[batch]).last_hidden_states.float()
            for j, row in enumerate(frame.iloc[batch].itertuples()):
                k = row.fv_sha256
                i = start + j
                reps = torch.cat([hidden[j][mask[i]] for mask in (model.heavy_mask, model.light_mask)])
                check(reps.shape == (len(row.vh) + len(row.vl), model.hidden_size), k)
                save(path("seq", k), [k, ABLANG_REVISION], tokens=reps.cpu().numpy())
        print(f"AbLang-2 {min(start+8,len(frame))}/{len(frame)}", flush=True)


def prepare(stage, frame, src, install, log):
    df = frame.drop_duplicates("fv_sha256")
    if stage.endswith("_refs"):
        references(df, src, install, log)
    elif stage.endswith("_views"):
        views(df, install)
    else:
        embeddings(df)
    dump(OUT / (stage + ".json"), {"unique_fv": len(df), "rows": len(frame)})


def load(frame):
    """Check digests even when the feature stages were run on a previous VM."""
    from models import ABLANG_REVISION
    seq, local, global9, residues, groups, regions, support = [], [], [], [], [], [], []
    for row in frame.itertuples():
        k = row.fv_sha256
        file = path("seq", k)
        check(committed(file, [k, ABLANG_REVISION]), "Missing embedding " + k)
        with np.load(file, allow_pickle=False) as data:
            tokens = data["tokens"]
        h = len(row.vh)
        check(len(tokens) == h + len(row.vl), k)
        seq.append(np.stack((tokens[:h].mean(0), tokens[h:].mean(0))))
        file = path("views", k)
        manifest = read(file.with_suffix(".json"))
        check(manifest["inputs"][0] == k and committed(file, manifest["inputs"]), "Missing views " + k)
        with np.load(file, allow_pickle=False) as data:
            group = data["group"]
            support.append(data["available"])
            aligned = tokens[data["indices"]]
            regions.append(np.stack([aligned[group == g].mean(0) for g in range(8)]))
            x = data["residue"]
            groups.append(group)
            residues.append(x)
            global9.append(data["global9"])
            local.append(np.stack([x[:, group == g].mean(1) for g in range(8)], axis=1))
    return np.stack(seq), np.stack(local), np.stack(global9), residues, groups, np.stack(regions), np.stack(support)
