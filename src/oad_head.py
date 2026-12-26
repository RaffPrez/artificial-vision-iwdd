"""Testa causale Online Action Detection (LSTR-lite) + Video-Level MIL/Hard-Peak Ranking Loss.

Combina feature e logit di due backbone complementari (es. V-JEPA 2 1024-d + VideoMAE-v4 768-d)
con:
  - memoria a lungo termine (cross-attention causale su tutta la storia t=0..T),
  - memoria a breve termine (Conv1d depthwise causale sugli ultimi W chunk),
  - variazione semantica rispetto alla scena iniziale (delta_0 = h_t - h_0, zero dipendenza da timestamp),
  - residuo zero-inizializzato limitato da tanh intorno al logit esatto di E19 (50/50).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prob_to_logit_tensor(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pc = p.clamp(eps, 1.0 - eps)
    return torch.log(pc / (1.0 - pc))


class CausalLSTRHead(nn.Module):
    """Testa OAD causale LSTR-lite con residuo zero-init sulla coppia E19."""

    def __init__(
        self,
        dim_a: int = 1024,
        dim_b: int = 768,
        d_model: int = 48,
        n_heads: int = 2,
        short_window: int = 3,
        dropout: float = 0.4,
        max_delta: float = 2.0,
    ) -> None:
        super().__init__()
        self.dim_a = int(dim_a)
        self.dim_b = int(dim_b)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.short_window = max(1, int(short_window))
        self.dropout_p = float(dropout)
        self.max_delta = float(max_delta)

        self.proj_a = nn.Sequential(
            nn.Linear(self.dim_a, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.proj_b = nn.Sequential(
            nn.Linear(self.dim_b, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.fuse_norm = nn.LayerNorm(self.d_model)

        self.long_attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.n_heads,
            dropout=self.dropout_p,
            batch_first=True,
        )
        self.long_norm = nn.LayerNorm(self.d_model)
        self.long_drop = nn.Dropout(self.dropout_p)

        self.short_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.short_window,
            groups=self.d_model,
        )
        self.short_norm = nn.LayerNorm(self.d_model)
        self.short_act = nn.GELU()

        self.res_mlp = nn.Sequential(
            nn.Linear(4 * self.d_model + 3, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.d_model, 1),
        )
        # Zero-init sull'ultimo layer: all'inizio coincide esattamente con E19 (50/50)
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

    def _compute_base_logit(self, logit_a: torch.Tensor, logit_b: torch.Tensor) -> torch.Tensor:
        p_base = 0.5 * torch.sigmoid(logit_a) + 0.5 * torch.sigmoid(logit_b)
        return _prob_to_logit_tensor(p_base)

    def forward(
        self,
        feat_a: torch.Tensor,
        feat_b: torch.Tensor,
        logit_a: torch.Tensor,
        logit_b: torch.Tensor,
    ) -> torch.Tensor:
        """Forward causale sulla sequenza ``(B, T, D)`` -> logits ``(B, T)``."""
        bsz, seq_len, _ = feat_a.shape
        za = logit_a.reshape(bsz, seq_len)
        zb = logit_b.reshape(bsz, seq_len)

        h = self.fuse_norm(self.proj_a(feat_a) + self.proj_b(feat_b))

        attn_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=h.device),
            diagonal=1,
        )
        attn_out, _ = self.long_attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        c_long = self.long_norm(h + self.long_drop(attn_out))

        h_pad = F.pad(h.transpose(1, 2), (self.short_window - 1, 0))
        c_short = self.short_act(self.short_norm(self.short_conv(h_pad).transpose(1, 2)))

        delta_0 = h - h[:, :1, :]
        z_base = self._compute_base_logit(za, zb)
        inp = torch.cat(
            [h, c_long, c_short, delta_0, za.unsqueeze(-1), zb.unsqueeze(-1), (za - zb).unsqueeze(-1)],
            dim=-1,
        )
        delta_z = self.max_delta * torch.tanh(self.res_mlp(inp).squeeze(-1))
        return z_base + delta_z

    def init_state(self) -> dict[str, Any]:
        """Stato iniziale vuoto per inferenza streaming chunk-by-chunk."""
        return {"h_hist": []}

    def step(
        self,
        feat_a_t: torch.Tensor,
        feat_b_t: torch.Tensor,
        logit_a_t: torch.Tensor,
        logit_b_t: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Esegue un singolo passo causale streaming equivalente a ``forward(...)[:, -1]``."""
        fa = feat_a_t.unsqueeze(1) if feat_a_t.ndim == 2 else feat_a_t
        fb = feat_b_t.unsqueeze(1) if feat_b_t.ndim == 2 else feat_b_t
        bsz = fa.shape[0]
        za = logit_a_t.reshape(bsz, 1)
        zb = logit_b_t.reshape(bsz, 1)

        h_t = self.fuse_norm(self.proj_a(fa) + self.proj_b(fb))  # (B, 1, d_model)
        prev_hist: list[torch.Tensor] = list(state["h_hist"]) if state is not None else []
        h_hist = prev_hist + [h_t]
        h_all = torch.cat(h_hist, dim=1)  # (B, t+1, d_model)

        attn_out, _ = self.long_attn(h_t, h_all, h_all, need_weights=False)
        c_long_t = self.long_norm(h_t + self.long_drop(attn_out))

        win = h_all[:, -self.short_window :, :]
        pad_left = max(0, self.short_window - win.shape[1])
        win_pad = F.pad(win.transpose(1, 2), (pad_left, 0))
        c_short_t = self.short_act(self.short_norm(self.short_conv(win_pad).transpose(1, 2)))

        delta_0_t = h_t - h_hist[0]
        z_base_t = self._compute_base_logit(za, zb)
        inp_t = torch.cat(
            [
                h_t,
                c_long_t,
                c_short_t,
                delta_0_t,
                za.unsqueeze(-1),
                zb.unsqueeze(-1),
                (za - zb).unsqueeze(-1),
            ],
            dim=-1,
        )
        delta_z_t = self.max_delta * torch.tanh(self.res_mlp(inp_t).squeeze(-1))
        out_t = (z_base_t + delta_z_t).squeeze(1)
        return out_t, {"h_hist": h_hist}


def compute_oad_mil_loss(
    seq_logits: Sequence[torch.Tensor],
    seq_meta: Sequence[dict[str, Any]],
    w_bce: float = 1.0,
    w_fa: float = 0.5,
    w_early: float = 0.5,
    w_pos_top1: float = 0.5,
    w_rank: float = 0.3,
    rank_margin: float = 1.0,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    """Loss combinata OAD + Video-Level MIL/Hard-Peak Ranking (allinea training a eval.py)."""
    if not seq_logits:
        raise ValueError("seq_logits non puo' essere vuoto.")

    device = seq_logits[0].device
    smooth_0 = float(label_smoothing)
    smooth_1 = 1.0 - float(label_smoothing)

    chunk_losses: list[torch.Tensor] = []
    fa_losses: list[torch.Tensor] = []
    early_losses: list[torch.Tensor] = []
    top1_losses: list[torch.Tensor] = []

    pos_peaks: list[torch.Tensor] = []
    neg_peaks: list[torch.Tensor] = []

    for z_seq, meta in zip(seq_logits, seq_meta):
        z = z_seq.reshape(-1)
        t_starts = [float(x) for x in meta["t_starts"]]
        t_ends = [float(x) for x in meta["t_ends"]]
        is_pos = bool(meta["is_pos"])
        g = float(meta["onset"]) if is_pos else -1.0
        n = min(len(z), len(t_starts), len(t_ends))
        if n == 0:
            continue
        z = z[:n]

        if not is_pos:
            targets = torch.full((n,), smooth_0, device=device, dtype=z.dtype)
            chunk_losses.append(F.binary_cross_entropy_with_logits(z, targets))
            neg_max = z.max()
            neg_peaks.append(neg_max)
            fa_losses.append(
                F.binary_cross_entropy_with_logits(
                    neg_max, torch.tensor(smooth_0, device=device, dtype=z.dtype)
                )
            )
            continue

        # Video positivo: mask puliti per chunk-level BCE
        pos_idx: list[int] = []
        neg_idx: list[int] = []
        pre_idx: list[int] = []
        valid_idx: list[int] = []
        for i in range(n):
            t0, t1 = t_starts[i], t_ends[i]
            if max(t0, g - 0.6) < min(t1, g + 3.6):
                pos_idx.append(i)
            elif t1 <= g - 0.5:
                neg_idx.append(i)

            if t1 <= g - 5.0:
                pre_idx.append(i)
            if (g - 5.0) <= math.floor(t1) <= (g + 10.0):
                valid_idx.append(i)

        if pos_idx:
            zp = z[pos_idx]
            tp = torch.full_like(zp, smooth_1)
            chunk_losses.append(F.binary_cross_entropy_with_logits(zp, tp))
        if neg_idx:
            zn = z[neg_idx]
            tn = torch.full_like(zn, smooth_0)
            chunk_losses.append(F.binary_cross_entropy_with_logits(zn, tn))

        if pre_idx:
            pre_max = z[pre_idx].max()
            neg_peaks.append(pre_max)
            early_losses.append(
                F.binary_cross_entropy_with_logits(
                    pre_max, torch.tensor(smooth_0, device=device, dtype=z.dtype)
                )
            )

        if valid_idx:
            p_max = z[valid_idx].max()
        else:
            best_i = min(range(n), key=lambda idx: abs(t_ends[idx] - g))
            p_max = z[best_i]
        pos_peaks.append(p_max)
        top1_losses.append(
            F.binary_cross_entropy_with_logits(
                p_max, torch.tensor(smooth_1, device=device, dtype=z.dtype)
            )
        )

    total = torch.zeros((), device=device, dtype=seq_logits[0].dtype)
    if chunk_losses and float(w_bce) > 0.0:
        total = total + float(w_bce) * torch.stack(chunk_losses).mean()
    if fa_losses and float(w_fa) > 0.0:
        total = total + float(w_fa) * torch.stack(fa_losses).mean()
    if early_losses and float(w_early) > 0.0:
        total = total + float(w_early) * torch.stack(early_losses).mean()
    if top1_losses and float(w_pos_top1) > 0.0:
        total = total + float(w_pos_top1) * torch.stack(top1_losses).mean()
    if pos_peaks and neg_peaks and float(w_rank) > 0.0:
        pp = torch.stack(pos_peaks).unsqueeze(1)  # (P, 1)
        npk = torch.stack(neg_peaks).unsqueeze(0)  # (1, N)
        rank_loss = F.softplus(float(rank_margin) - (pp - npk)).mean()
        total = total + float(w_rank) * rank_loss
    return total


def save_oad_checkpoint(
    path: str | Path,
    model: CausalLSTRHead,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Salva in modo atomico un checkpoint offline standalone di ``CausalLSTRHead``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "CausalLSTRHead",
        "model_kwargs": {
            "dim_a": model.dim_a,
            "dim_b": model.dim_b,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "short_window": model.short_window,
            "dropout": model.dropout_p,
            "max_delta": model.max_delta,
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": dict(meta or {}),
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


def load_oad_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[CausalLSTRHead, dict[str, Any]]:
    """Carica offline un checkpoint ``CausalLSTRHead`` in FP32 eval mode."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint OAD non trovato: {p}")
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    head = CausalLSTRHead(**ckpt["model_kwargs"])
    head.load_state_dict(ckpt["state_dict"], strict=True)
    head.to(device=device, dtype=torch.float32)
    head.eval()
    return head, dict(ckpt.get("meta", {}))
