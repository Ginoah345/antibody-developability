"""Aligned sequence controls and the optional paired AbLang-2 encoder."""
from contextlib import nullcontext
import numpy as np
from scipy import sparse


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


ALIGNMENT_ALPHABET = AMINO_ACIDS + "-"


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
