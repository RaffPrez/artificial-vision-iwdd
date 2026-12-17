"""Testa temporale causale leggera (GRU + delta causale rispetto ai chunk precedenti).

Progettata per rispondere a "what was there before?" su video streaming, eliminando
falsi allarmi su sfondi statici e anticipi su furgoni/persone ferme da tempo, mantenendo
un unico modello autonomo caricabile offline da test.py.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.model import extract_features_and_logit


class CausalTemporalHead(nn.Module):
    """GRU causale a 1 layer con differenza causale dalle feature e logit precedenti."""

    def __init__(
        self,
        feat_dim: int,
        proj_dim: int = 48,
        hidden_dim: int = 48,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)

        self.proj = nn.Linear(self.feat_dim, self.proj_dim)
        self.norm = nn.LayerNorm(self.proj_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout_p)

        # Input: [u_t (P), du_t (P), z_t (1), dz_t (1), z_prev_max_t (1)]
        self.gru = nn.GRU(
            input_size=2 * self.proj_dim + 3,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_drop = nn.Dropout(self.dropout_p)
        self.out_fc = nn.Linear(self.hidden_dim, 1)

        # Zero-init della correzione residua: all'inizio coincide esattamente col backbone
        nn.init.zeros_(self.out_fc.weight)
        nn.init.zeros_(self.out_fc.bias)

        self.logit_scale = nn.Parameter(torch.ones(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def forward(self, feats: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        """Forward causale sull'intera sequenza di chunk ``feats: (B, T, D)``."""
        bsz, seq_len, _ = feats.shape
        z = base_logits.reshape(bsz, seq_len, 1)
        u = self.drop(self.act(self.norm(self.proj(feats))))

        if seq_len > 1:
            denom = torch.arange(1, seq_len, device=u.device, dtype=u.dtype).view(1, seq_len - 1, 1)
            u_cumsum = torch.cumsum(u, dim=1)
            u_prev_mean = torch.cat([u[:, :1], u_cumsum[:, :-1] / denom], dim=1)

            z_cumsum = torch.cumsum(z, dim=1)
            z_prev_mean = torch.cat([z[:, :1], z_cumsum[:, :-1] / denom], dim=1)

            z_cummax, _ = torch.cummax(z, dim=1)
            z_prev_max = torch.cat([z[:, :1], z_cummax[:, :-1]], dim=1)
        else:
            u_prev_mean = u
            z_prev_mean = z
            z_prev_max = z

        du = u - u_prev_mean
        dz = z - z_prev_mean

        inp = torch.cat([u, du, z, dz, z_prev_max], dim=-1)
        h, _ = self.gru(inp)
        delta = self.out_fc(self.out_drop(self.out_norm(h)))
        return self.logit_scale * z + self.logit_bias + delta

    def init_state(self) -> dict[str, Any]:
        """Restituisce lo stato iniziale vuoto per lo streaming chunk-by-chunk."""
        return {
            "hidden": None,
            "u_sum": None,
            "z_sum": None,
            "z_max": None,
            "count": 0,
        }

    def step(
        self,
        feat: torch.Tensor,
        base_logit: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Esegue un singolo passo causale O(1) per inferenza streaming."""
        bsz = feat.shape[0]
        z = base_logit.reshape(bsz, 1)
        u = self.drop(self.act(self.norm(self.proj(feat))))

        if state is None or int(state.get("count", 0)) == 0:
            du = torch.zeros_like(u)
            dz = torch.zeros_like(z)
            z_prev_max = z
            hidden = None
            u_sum = u
            z_sum = z
            z_max = z
            count = 0
        else:
            count = int(state["count"])
            u_prev_mean = state["u_sum"] / float(count)
            du = u - u_prev_mean
            z_prev_mean = state["z_sum"] / float(count)
            dz = z - z_prev_mean
            z_prev_max = state["z_max"]
            hidden = state["hidden"]
            u_sum = state["u_sum"] + u
            z_sum = state["z_sum"] + z
            z_max = torch.maximum(state["z_max"], z)

        inp = torch.cat([u, du, z, dz, z_prev_max], dim=-1).unsqueeze(1)
        h, next_hidden = self.gru(inp, hidden)
        delta = self.out_fc(self.out_drop(self.out_norm(h.squeeze(1))))
        out = self.logit_scale * z + self.logit_bias + delta

        new_state = {
            "hidden": next_hidden,
            "u_sum": u_sum,
            "z_sum": z_sum,
            "z_max": z_max,
            "count": count + 1,
        }
        return out, new_state


class CausalTemporalActionModel(nn.Module):
    """Wrapper autonomo Backbone + CausalTemporalHead per inferenza streaming a singolo modello."""

    def __init__(
        self,
        backbone: nn.Module,
        backbone_name: str,
        temporal_head: CausalTemporalHead,
        temporal_cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone_name = str(backbone_name)
        self.temporal_head = temporal_head
        self.temporal_cfg = dict(temporal_cfg)
        self._stream_state: dict[str, Any] | None = None

    def reset_stream(self) -> None:
        """Azzera la memoria temporale all'inizio di un nuovo video."""
        self._stream_state = self.temporal_head.init_state()

    def forward_stream_chunk(self, x: torch.Tensor) -> torch.Tensor:
        """Valuta un chunk aggiornando in modo causale lo stato temporale interno."""
        feat, base_logit = extract_features_and_logit(self.backbone, self.backbone_name, x)
        logit, self._stream_state = self.temporal_head.step(
            feat, base_logit, self._stream_state
        )
        return logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fallback stateless su singolo chunk (compatibilita' standard nn.Module)."""
        feat, base_logit = extract_features_and_logit(self.backbone, self.backbone_name, x)
        logit, _ = self.temporal_head.step(feat, base_logit, state=None)
        return logit
