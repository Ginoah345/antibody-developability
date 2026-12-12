"""Optional deterministic smoke test with a tiny synthetic encoder."""
import unittest

import numpy as np

from gdpa import sequence as models, adaptation as training


class AdapterTests(unittest.TestCase):
    def test_torch_fresh_fit(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch optional")
        torch.manual_seed(3)

        class Tiny(models.PairedAbLang):
            def __init__(self):
                self.torch = torch
                self.device = torch.device("cpu")
                self.encoder = torch.nn.Module()
                self.encoder.encoder_blocks = torch.nn.ModuleList()
                for _ in range(2):
                    b = torch.nn.Module()
                    b.multihead_attention = torch.nn.Module()
                    for name in ["q_proj", "v_proj"]:
                        setattr(b.multihead_attention, name, torch.nn.Linear(6, 6))
                    self.encoder.encoder_blocks.append(b)
                self.encoder.requires_grad_(False).eval()
                self.x = torch.randn(24, 6)

            def encode(self, ix):
                x = self.x[ix]
                for b in self.encoder.encoder_blocks:
                    a = b.multihead_attention
                    x = a.q_proj(x) + a.v_proj(x)
                return x

        enc = Tiny()
        z = enc.encode(np.arange(24)).numpy()
        y = z[:, 0]
        t, v = np.arange(16), np.arange(16, 24)
        for r in [4, 0]:
            a = training.fit(enc, z, y, t, v, r, 0.001, 11)
            predictions = [
                training.fit(enc, z, y, t, v, r, 0.001, 11, a["epochs"])["prediction"] for _ in range(2)
            ]
            np.testing.assert_allclose(*predictions)
            self.assertFalse(any(p.requires_grad for p in enc.encoder.parameters()))
