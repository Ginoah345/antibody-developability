"""Matched head-only and low-rank fits. The caller supplies split indices."""
import math
import time
import numpy as np


SEEDS = (11, 29, 47)


TRIALS = ((4, 0.001), (4, 0.0003), (2, 0.0003))


def early_split(tr, fold, split_seed=11):
    eligible = np.unique(fold[tr])
    k = eligible[split_seed % len(eligible)]
    return tr[fold[tr] != k], tr[fold[tr] == k]


def fit(encoder, z, y, tr, test, rank, lr, seed, epochs=None):
    """With epochs=None use only validation MAE. Otherwise predict once after refit."""
    torch = encoder.torch
    device = encoder.device
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    mean = tensor(z[tr].mean(0))
    scale = tensor(z[tr].std(0).clip(min=1e-5))
    mu = float(y[tr].mean())
    sigma = float(y[tr].std())
    if not sigma > 0:
        raise ValueError("Degenerate training target")
    labels = tensor((y - mu) / sigma)
    replaced = encoder.add_lora(rank, 2) if rank else []
    try:
        adapters = [p for p in encoder.encoder.parameters() if p.requires_grad]
        if bool(rank) != bool(adapters):
            raise RuntimeError("Unexpected trainable encoder parameters")
        # Match head initialization across the adapter and head-only arms.
        torch.manual_seed(seed)
        head = torch.nn.Linear(z.shape[1], 1, device=device)
        pars = [*adapters, *head.parameters()]
        opt = torch.optim.AdamW(pars, lr=lr)

        def forward(ix):
            h = encoder.encode(ix) if rank else tensor(z[ix])
            return head((h - mean) / scale).flatten()

        def batches(ix):
            for a in range(0, len(ix), 8):
                yield ix[a : a + 8]

        def infer():
            with torch.inference_mode():
                p = torch.cat([forward(ix) for ix in batches(test)])
                if not torch.isfinite(p).all():
                    raise ValueError("Nonfinite evaluation")
                return p

        best, chosen, log = np.inf, 0, []
        for epoch in range(1, (epochs or 16) + 1):
            start = time.perf_counter()
            loss_sum = 0.0
            norms = []
            for ix in batches(rng.permutation(tr)):
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(forward(ix), labels[ix])
                loss.backward()
                if epoch == 1 and not norms and any(p.grad is None for p in pars):
                    raise RuntimeError("Disconnected adapter or head")
                norm = torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True)
                opt.step()
                if (
                    epoch == 1
                    and not norms
                    and rank
                    and not any(
                        p.detach().abs().max().item() > 0
                        for name, p in encoder.encoder.named_parameters()
                        if name.endswith("adapter_out.weight")
                    )
                ):
                    raise RuntimeError("Adapter did not update")
                loss_sum += len(ix) * loss.item()
                norms.append(norm.item())
            val = None
            if epochs is None:
                val = (infer() - labels[test]).abs().mean().item() * sigma
                if val < best:
                    best, chosen = val, epoch
            log.append(
                dict(
                    epoch=epoch,
                    train_standardized_mse=loss_sum / len(tr),
                    validation_mae=val,
                    mean_preclip_norm=float(np.mean(norms)),
                    seconds=time.perf_counter() - start,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else 0,
                )
            )
            if epochs is None and epoch - chosen >= 4:
                break
        return dict(
            log=log,
            epochs=epochs or chosen,
            mae=best if epochs is None else None,
            prediction=None if epochs is None else (infer() * sigma + mu).cpu().tolist(),
        )
    finally:
        for attn, name, old in replaced:
            setattr(attn, name, old)


def choose(candidates):
    winner = min(candidates, key=lambda q: (np.mean([r["mae"] for r in candidates[q]]), q[0], q[1]))
    return winner, math.ceil(np.median([r["epochs"] for r in candidates[winner]]))
