"""Unit tests per CausalLSTRHead (LSTR-lite OAD) e compute_oad_mil_loss."""

from __future__ import annotations

import unittest

import torch

from src.oad_head import CausalLSTRHead, compute_oad_mil_loss


class TestOADHead(unittest.TestCase):
    def test_zero_init_matches_e19_exact(self) -> None:
        torch.manual_seed(0)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0)
        head.eval()
        fa = torch.randn(2, 6, 16)
        fb = torch.randn(2, 6, 12)
        za = torch.randn(2, 6)
        zb = torch.randn(2, 6)
        with torch.inference_mode():
            probs = torch.sigmoid(head(fa, fb, za, zb))
            expected = 0.5 * torch.sigmoid(za) + 0.5 * torch.sigmoid(zb)
        self.assertTrue(torch.allclose(probs, expected, atol=1e-5))

    def test_strict_causality(self) -> None:
        torch.manual_seed(1)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0)
        # Attiva i pesi residui cosi' la causalita' viene testata davvero
        with torch.no_grad():
            head.res_mlp[-1].weight.normal_(0.0, 0.2)
            head.res_mlp[-1].bias.fill_(0.05)
        head.eval()

        fa1 = torch.randn(2, 7, 16)
        fb1 = torch.randn(2, 7, 12)
        za1 = torch.randn(2, 7)
        zb1 = torch.randn(2, 7)

        fa2, fb2, za2, zb2 = fa1.clone(), fb1.clone(), za1.clone(), zb1.clone()
        fa2[:, 3:] += torch.randn_like(fa2[:, 3:]) * 5.0
        fb2[:, 3:] += torch.randn_like(fb2[:, 3:]) * 5.0
        za2[:, 3:] += 4.0
        zb2[:, 3:] -= 4.0

        with torch.inference_mode():
            y1 = head(fa1, fb1, za1, zb1)
            y2 = head(fa2, fb2, za2, zb2)
        self.assertTrue(torch.allclose(y1[:, :3], y2[:, :3], atol=1e-5))
        self.assertFalse(torch.allclose(y1[:, 3:], y2[:, 3:], atol=1e-3))

    def test_streaming_step_matches_forward(self) -> None:
        torch.manual_seed(2)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.0)
        with torch.no_grad():
            head.res_mlp[-1].weight.normal_(0.0, 0.25)
            head.res_mlp[-1].bias.fill_(-0.1)
        head.eval()

        fa = torch.randn(2, 6, 16)
        fb = torch.randn(2, 6, 12)
        za = torch.randn(2, 6)
        zb = torch.randn(2, 6)

        with torch.inference_mode():
            seq_out = head(fa, fb, za, zb)
            state = head.init_state()
            step_outs = []
            for t in range(6):
                yt, state = head.step(fa[:, t], fb[:, t], za[:, t], zb[:, t], state)
                step_outs.append(yt)
            stacked = torch.stack(step_outs, dim=1)
        self.assertTrue(torch.allclose(seq_out, stacked, atol=1e-5))

    def test_mil_ranking_loss_gradients(self) -> None:
        torch.manual_seed(3)
        head = CausalLSTRHead(dim_a=16, dim_b=12, d_model=16, n_heads=2, short_window=3, dropout=0.2)
        head.train()
        seqs = [
            (torch.randn(1, 6, 16), torch.randn(1, 6, 12), torch.randn(1, 6), torch.randn(1, 6)),
            (torch.randn(1, 2, 16), torch.randn(1, 2, 12), torch.randn(1, 2), torch.randn(1, 2)),
            (torch.randn(1, 5, 16), torch.randn(1, 5, 12), torch.randn(1, 5), torch.randn(1, 5)),
            (torch.randn(1, 4, 16), torch.randn(1, 4, 12), torch.randn(1, 4), torch.randn(1, 4)),
        ]
        metas = [
            {"t_starts": [0.0, 3.2, 6.4, 9.6, 12.8, 16.0], "t_ends": [3.2, 6.4, 9.6, 12.8, 16.0, 19.2], "is_pos": True, "onset": 13.0},
            {"t_starts": [0.0, 3.2], "t_ends": [3.2, 6.4], "is_pos": True, "onset": 2.0},
            {"t_starts": [0.0, 3.2, 6.4, 9.6, 12.8], "t_ends": [3.2, 6.4, 9.6, 12.8, 16.0], "is_pos": False, "onset": -1.0},
            {"t_starts": [0.0, 3.2, 6.4, 9.6], "t_ends": [3.2, 6.4, 9.6, 12.8], "is_pos": False, "onset": -1.0},
        ]
        logits = [head(fa, fb, za, zb).squeeze(0) for fa, fb, za, zb in seqs]
        loss = compute_oad_mil_loss(logits, metas)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(head.res_mlp[-1].weight.grad)
        self.assertTrue(torch.isfinite(head.res_mlp[-1].weight.grad).all())
        self.assertGreater(float(head.res_mlp[-1].weight.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
