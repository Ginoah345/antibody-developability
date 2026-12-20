import numpy as np

KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
WW = {
    "W": 1.85, "F": 1.13, "Y": 0.94, "L": 0.56, "I": 0.31, "C": 0.24, "M": 0.23,
    "V": -0.07, "P": -0.45, "T": -0.14, "S": -0.13, "A": -0.17, "G": -0.01,
    "N": -0.42, "Q": -0.58, "H": -0.96, "K": -0.99, "R": -0.81, "D": -1.23, "E": -2.02,
}


def biophys_vector(vh: str, vl: str) -> np.ndarray:
    vh, vl = str(vh).strip().upper(), str(vl).strip().upper()
    fv = vh + vl
    feats = []
    for s in (vh, vl, fv):
        L = max(len(s), 1)
        gravy = sum(KD.get(c, 0.0) for c in s) / L
        ww = sum(WW.get(c, 0.0) for c in s) / L
        arom = sum(c in "FWY" for c in s) / L
        hyd = sum(c in "AVILMFWY" for c in s) / L
        pos = sum(c in "KR" for c in s)
        neg = sum(c in "DE" for c in s)
        his = sum(c == "H" for c in s)
        net_q = pos + 0.1 * his - neg
        feats.extend([L, gravy, ww, arom, hyd, pos / L, neg / L, net_q, net_q / L])
    q_vh = sum(c in "KR" for c in vh) + 0.1 * sum(c == "H" for c in vh) - sum(c in "DE" for c in vh)
    q_vl = sum(c in "KR" for c in vl) + 0.1 * sum(c == "H" for c in vl) - sum(c in "DE" for c in vl)
    feats.extend([abs(q_vh - q_vl), q_vh * q_vl, len(vh) / max(len(vl), 1)])
    return np.asarray(feats, dtype=np.float32)
