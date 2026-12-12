"""Post-processamento temporale causale e stima dell'onset (Fase 3).

Applica eventuale gating da detector/tracker, smoothing causale, soglia e persistenza
su chunk sequenziali, restituendo l'onset in secondi interi secondo config.ONSET_RULE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import config


@dataclass(frozen=True)
class ChunkDecision:
    """Risultato dettagliato della valutazione di un singolo chunk temporale."""

    chunk_idx: int
    t_start: float
    t_end: float
    raw_prob: float
    gated_prob: float
    smoothed_prob: float
    actor_present: bool | None
    consecutive_hits: int
    triggered_here: bool
    onset: int | None


def compute_onset_seconds(
    t_start: float,
    t_end: float,
    rule: str = config.ONSET_RULE,
) -> int:
    """Calcola il timestamp intero (in secondi) del chunk rilevato."""
    if rule == "floor_end_of_detecting_chunk":
        return max(0, int(math.floor(t_end)))
    if rule == "round_end":
        return max(0, int(round(t_end)))
    if rule == "mid":
        return max(0, int(round(0.5 * (t_start + t_end))))
    raise ValueError(f"ONSET_RULE non riconosciuta: {rule}")


class OnlineDumpingPostprocessor:
    """Stato causale chunk-by-chunk per decidere se e quando scatta l'allarme."""

    def __init__(
        self,
        threshold: float = config.THRESHOLD,
        persistence_k: int = config.PERSISTENCE_K,
        smooth_prev: bool = config.SMOOTH_PREV,
        onset_rule: str = config.ONSET_RULE,
        no_actor_factor: float = 0.25,
    ) -> None:
        self.threshold = float(threshold)
        self.persistence_k = max(1, int(persistence_k))
        self.smooth_prev = bool(smooth_prev)
        self.onset_rule = onset_rule
        self.no_actor_factor = float(no_actor_factor)
        self.reset()

    def reset(self) -> None:
        """Azzera lo stato tra un video e il successivo."""
        self.chunk_idx = 0
        self.prev_prob: float | None = None
        self.consecutive_hits = 0
        self.onset: int | None = None

    def update(
        self,
        raw_prob: float,
        t_start: float,
        t_end: float,
        actor_present: bool | None = None,
    ) -> ChunkDecision:
        """Aggiorna la decisione causale con la probabilita' del chunk corrente."""
        gated = float(raw_prob)
        if actor_present is False:
            gated *= self.no_actor_factor

        if self.smooth_prev and self.prev_prob is not None:
            smoothed = 0.5 * (self.prev_prob + gated)
        else:
            smoothed = gated
        self.prev_prob = gated

        if smoothed >= self.threshold:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        triggered_here = False
        if self.onset is None and self.consecutive_hits >= self.persistence_k:
            self.onset = compute_onset_seconds(t_start, t_end, rule=self.onset_rule)
            triggered_here = True

        decision = ChunkDecision(
            chunk_idx=self.chunk_idx,
            t_start=float(t_start),
            t_end=float(t_end),
            raw_prob=float(raw_prob),
            gated_prob=gated,
            smoothed_prob=smoothed,
            actor_present=actor_present,
            consecutive_hits=self.consecutive_hits,
            triggered_here=triggered_here,
            onset=self.onset,
        )
        self.chunk_idx += 1
        return decision
