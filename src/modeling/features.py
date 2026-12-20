"""Readers for the archived, per-Fv feature cache. No folding runtime required."""
import hashlib
import json
from pathlib import Path
import numpy as np

CACHE = Path("cache")
ABLANG_REVISION = "586af3083c32b5fb2f0a1c855f2ad4f1cad15ec3"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def path(kind, key):
    return CACHE / kind / (key + ".npz")


def committed(file, inputs):
    meta = file.with_suffix(".json")
    if not meta.exists() or not file.exists():
        return False
    receipt = read(meta)
    check(receipt["sha256"] == digest(file) and receipt["inputs"] == inputs, f"Invalid cache {file}")
    return True


def load(frame):
    """Check digests even when the feature stages were run on a previous VM."""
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
