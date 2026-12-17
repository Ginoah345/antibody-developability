"""Fixed-data route A. Every fit gets explicit, disjoint train and prediction indices."""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import features
from run_stage import OUT, ENDPOINTS, check, deadline, dump, read, digest

CORE = ("B2", "M0_A", "M0_B", "M1", "M2", "M3")
CONTROLS = ("seq", "constant", "shuffle", "M1_penalty", "no_rank", "no_meta", "within_iso", "single")
WIDTHS = (8, 16)
SEEDS = (11, 29, 47, 71, 97)
EPOCHS = 36
GATED = {"M2", "M3", "constant", "shuffle", "no_rank", "no_meta", "within_iso", "single"}


def metadata(frame):
    return np.stack([frame.isotype == s for s in ("IgG1", "IgG2", "IgG4")] +
                    [frame.light_isotype == s for s in ("Kappa", "Lambda")], axis=1).astype(np.float32)


def arrays(frame, loaded):
    seq, local, global9, residues, groups, regions, support = loaded
    # Pad each chain separately so convolution never crosses VH/VL or the batch boundary.
    length = max(max(np.bincount(g // 4)) for g in groups)
    padded = np.zeros((len(seq), 2, 2, length, 5), np.float32)
    mask = np.zeros((len(seq), 1, 2, length, 1), bool)
    for i, (x, g) in enumerate(zip(residues, groups)):
        for c in (0, 1):
            part = x[:, g // 4 == c]
            padded[i, :, c, :part.shape[1]] = part
            mask[i, :, c, :part.shape[1]] = True
    return dict(seq=np.concatenate([seq, regions], axis=1), local=local, glob=global9,
                res=padded, mask=mask, support=support, meta=metadata(frame),
                y=frame[list(ENDPOINTS)].to_numpy(dtype=np.float32))


def standard(x, tr, axis=0):
    train = x[tr]
    mu = train.mean(axis, keepdims=True)
    sd = train.std(axis, keepdims=True)
    return np.clip((x - mu) / np.maximum(sd, 1e-5), -8, 8)


def split(data, tr, te, name, task):
    check(not np.intersect1d(tr, te).size, "train/test overlap")
    paired = tr[data["support"][tr].all(1)]
    check(len(paired) >= 2, "Too few complete structures in training")
    z = {"seq": standard(data["seq"], tr, (0, 1)), "local": standard(data["local"], paired, (0, 1)),
         "glob": standard(data["glob"], paired, (0, 1)), "meta": data["meta"].copy(),
         "support": data["support"]}
    if name == "B2":
        mask = data["mask"]
        r = data["res"]
        vals = r[paired][np.broadcast_to(mask[paired], r[paired].shape[:-1] + (1,))[..., 0]]
        z.update(mask=mask, res=np.where(mask, np.clip((r - vals.mean(0)) /
                 np.maximum(vals.std(0), 1e-5), -8, 8), 0.))
    if name == "no_meta":
        z["meta"].fill(0)
    ys = data["y"][tr].copy()
    mu, sd = np.nanmean(ys, 0), np.maximum(np.nanstd(ys, 0), 1e-5)
    if task is not None:
        ys[:, 1-task] = np.nan
    def subset(ix):
        return {k: torch.as_tensor(v[ix]) for k, v in z.items()}
    return subset(tr), subset(te), torch.as_tensor((ys - mu) / sd), mu, sd


class Predictor(nn.Module):
    def __init__(self, name, dim, w):
        super().__init__()
        self.name = name
        self.project = nn.Sequential(nn.Linear(dim, w), nn.GELU())
        self.base = nn.Linear(w * 2 + 5, 2)
        if name == "seq":
            return
        if name == "B2":
            self.conv = nn.Sequential(nn.Conv1d(5, w, 3, padding=1), nn.GELU())
            self.struct = nn.Sequential(nn.Linear(w * 2 + 9, w), nn.GELU(), nn.Linear(w, 2))
            self.mix = nn.Parameter(torch.zeros(2))
        else:
            self.fuse = nn.Sequential(nn.Linear(w + 5, w), nn.GELU(), nn.Linear(w, 2))
            self.whole = nn.Sequential(nn.Linear(9, w), nn.GELU(), nn.Linear(w, 2))
            if name in GATED:
                self.intercept = nn.Parameter(torch.zeros(9, 2))
                self.slope = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        s = self.project(x["seq"])
        b = self.base(torch.cat([s[:, :2].flatten(1), x["meta"]], 1))
        def route(main, a, c, weights=None):
            valid = x["support"]
            a = torch.where(valid[:, :1], a, b)
            c = torch.where(valid[:, 1:], c, b)
            single = torch.where(valid[:, :1], a, c)
            full = valid.all(1, keepdim=True)
            return torch.where(full, main, single), a, c, b, weights
        if self.name == "seq":
            return b, b, b, b, None
        g = x["glob"]
        if self.name == "B2":
            r = x["res"]
            h = self.conv(r.flatten(0, 2).transpose(1, 2)).transpose(1, 2)
            h = h.reshape(*r.shape[:-1], -1)
            h = (h * x["mask"]).sum(3) / x["mask"].sum(3)
            branches = self.struct(torch.cat([h.flatten(2), g], 2))
            mix = self.mix.sigmoid()
            both = b[:, None] + mix * (branches - b[:, None])
            return route(both.mean(1), both[:, 0], both[:, 1])
        m = x["local"]
        def increments(local, whole):
            local = self.fuse(torch.cat([s[:, 2:], local], -1))
            return torch.cat((local, self.whole(whole)[:, None]), 1) / 3.
        a = b + increments(m[:, 0], g[:, 0]).sum(1)
        c = b + increments(m[:, 1], g[:, 1]).sum(1)
        if self.name in ("M0_A", "M0_B"):
            pred = torch.where(x["support"][:, :1], a, b) if self.name == "M0_A" else torch.where(
                x["support"][:, 1:], c, b)
            return pred, pred, pred, b, None
        delta = increments(m.mean(1), g.mean(1))
        weight = None
        if self.name in GATED:
            diff = torch.cat([(m[:, 0] - m[:, 1]).abs().mean(-1),
                              (g[:, 0] - g[:, 1]).abs().mean(-1, keepdim=True)], 1)
            if self.name == "constant":
                diff = torch.zeros_like(diff)
            if self.name == "shuffle" and self.training:
                diff = torch.stack([col[torch.randperm(len(col))] for col in diff.T], 1)
            weight = torch.sigmoid(self.intercept - F.softplus(self.slope) * diff[..., None])
            delta = delta * weight
        return route(b + delta.sum(1), a, c, weight)


def pairs(y, meta, within, support):
    output = []
    for t in range(2):
        valid = torch.isfinite(y[:, t])
        if not valid.any():
            continue
        i, j = torch.triu_indices(len(y), len(y), 1)
        keep = valid[i] & valid[j] & (y[i, t] != y[j, t])
        if within:
            keep &= (meta[i, :3] == meta[j, :3]).all(1)
        i, j = i[keep], j[keep]
        complete = support[i].all(1) & support[j].all(1)
        output.append((t, valid, i, j, (y[i, t]-y[j, t]).sign(), complete))
    check(output, "no training labels")
    return output


def objective(outputs, y, compare, name):
    pred, a, c, base, _ = outputs
    # Explicit branch supervision is the expectation of sampling a missing view.
    both = name not in ("seq", "M0_A", "M0_B")
    branches = torch.stack([pred, a, c, base] if both else [pred, base])
    weights = y.new_tensor([.7, .1, .1, .1] if both else [.9, .1])
    terms = []
    for t, valid, i, j, direction, complete in compare:
        v = branches[:, :, t]
        truth = y[valid, t].expand(len(v), -1)
        loss = (weights * F.huber_loss(v[:, valid], truth, reduction="none").mean(1)).sum()
        if i.numel():
            gap = v[:, i] - v[:, j]
            if name != "no_rank":
                loss = loss + .25 * (weights * F.softplus(-gap * direction).mean(1)).sum()
            if name in ("M3", "M1_penalty", "no_rank", "no_meta", "within_iso", "shuffle", "single", "constant") and complete.any():
                loss = loss + .1 * F.relu(-gap[1, complete] * gap[2, complete]).mean()
        terms.append(loss)
    return torch.stack(terms).mean()


def train_once(data, tr, te, name, width, seed, epochs, task=None):
    torch.manual_seed(seed)
    tr_x, te_x, y, mu, sd = split(data, tr, te, name, task)
    model = Predictor(name, tr_x["seq"].shape[-1], width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    compare = pairs(y, tr_x["meta"], name == "within_iso", tr_x["support"])
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(tr_x), y, compare, name)
        check(torch.isfinite(loss), "Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        pred, a, b, base, weights = model(te_x)
        out = np.stack([p.numpy() * sd + mu for p in (pred, a, b, base)], 1)
    check(np.isfinite(out).all(), name)
    return out, dict(parameters=sum(p.numel() for p in model.parameters()), loss=float(loss.detach()),
                     weights=None if weights is None else weights.numpy().tolist())


def score(y, pred):
    from scipy.stats import spearmanr
    ok = np.isfinite(y)
    if ok.sum() < 2 or not np.ptp(pred[ok]) or not np.ptp(y[ok]):
        return -1.   # selection only, undefined scores are flagged separately in evaluation
    return float(spearmanr(y[ok], pred[ok]).statistic)


def tune(data, fold, f, name, reference, task=None):
    grid = []
    for w in WIDTHS:
        scores = []
        for inner in range(5):
            if f == inner:
                continue
            deadline()
            tr = np.flatnonzero((fold != f) & (fold != inner))
            va = np.flatnonzero(fold == inner)
            pred, _ = train_once(data, tr, va, name, w, 11, EPOCHS, task)
            scores.append([score(data["y"][va, t], pred[:, 0, t]) for t in range(2)])
        grid.append(dict(width=w, rho=np.mean(scores, axis=0).tolist(), folds=scores))
    # Define B2 first by HIC, using smaller width for differences below .01.
    eligible = [p for p in grid if reference is None or task is not None or p["rho"][1] >= reference - .03]
    candidates = eligible or grid
    target = task or 0
    best = max(x["rho"][target] for x in candidates)
    choice = min((x for x in candidates if best - x["rho"][target] < .01), key=lambda x: x["width"])
    return dict(choice=choice, grid=grid, tm2_guard_failed=not eligible)


def fit_fold(data, fold, f, name, directory, pilot):
    target = directory / f"{name}_{f}.json"
    tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    if target.exists():
        check(read(target)["test"] == te.tolist(), "Fold receipt mismatch")
        return
    before = time.monotonic()
    ref = None
    if not pilot and name != "B2":
        ref = read(OUT / "train" / f"B2_{f}.json")["tuning"][0]["choice"]["rho"][1]
    tasks = (0, 1) if name == "single" else (None,)
    tuning = [dict(choice=dict(width=8)) if pilot else tune(data, fold, f, name, ref, task) for task in tasks]
    seeds = (11,) if pilot else SEEDS if name in ("B2", "M1", "M3") else SEEDS[:3]
    outputs = []
    for seed in seeds:
        result = np.empty((len(te), 4, 2))
        details = []
        for task, spec in zip(tasks, tuning):
            deadline()
            pred, info = train_once(data, tr, te, name, spec["choice"]["width"], seed,
                                    5 if pilot else EPOCHS, task)
            if task is None:
                result[:] = pred
            else:
                result[:, :, task] = pred[:, :, task]
            details.append(info)
        outputs.append(dict(seed=seed, scores=result.tolist(), info=details))
    dump(target, dict(name=name, fold=f, test=te.tolist(), tuning=tuning, predictions=outputs,
                      seconds=time.monotonic() - before))
    print(name, "fold", f, "seeds", len(outputs), "seconds", round(time.monotonic()-before, 1), flush=True)


def run(stage, frame):
    import evaluate
    torch.set_num_threads(2)
    pilot = stage == "v3_pilot"
    if pilot:
        frame = frame[frame.pilot].reset_index(drop=True)
    folder = OUT / stage.removeprefix("v3_")
    df = frame.reset_index(drop=True)
    loaded = features.load(df)
    if stage == "v3_baselines":
        evaluate.baselines(df, loaded[0].reshape(len(df), -1))
        return
    if stage == "v3_train":
        check((OUT / "baselines/oof.csv").exists(), "Complete v3_baselines first")
    if stage == "v3_controls":
        check((OUT / "train/pass.json").exists(), "Complete v3_train first")
    data = arrays(df, loaded)
    check(data["support"].all(1).mean() >= .90, "Fewer than 90% usable pairs. Check structural failures.")
    df["views"] = data["support"].sum(1)
    methods = CONTROLS if stage == "v3_controls" else CORE
    file = folder / "features.json"
    import hashlib
    signature = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items()}
    if file.exists():
        check(read(file) == signature, "Features changed, cannot resume")
    if stage == "v3_controls":
        check(read(OUT / "train/features.json") == signature, "Controls require same inputs")
    dump(file, signature)
    for name in methods:
        for f in range(5):
            deadline()
            fit_fold(data, df.fold.to_numpy(), f, name, folder, pilot)
    oof = evaluate.flatten(df, folder, methods)
    check(len(oof) == len(df) * len(methods) and np.isfinite(oof[list(ENDPOINTS)].to_numpy()).all(), "Incomplete OOF")
    dump(folder / "pass.json", dict(methods=list(methods), n=len(df), pilot=pilot, oof_sha256=digest(folder/"oof.csv")))
