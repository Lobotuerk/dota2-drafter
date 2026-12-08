"""Point-in-time roster strength and its calibrated serving model."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn


class PlayerRatings:
    """Online Elo-style ratings on the log-odds scale."""

    def __init__(self) -> None:
        self.ratings: dict[int, float] = {}

    def gap(self, players: Sequence[Sequence[int]]) -> float:
        radiant, dire = (
            sum(self.ratings.get(int(player), 0.0) for player in team) / 5
            for team in players
        )
        return radiant - dire

    def update(self, players: Sequence[Sequence[int]], outcome: float, gap: float) -> float:
        probability = 1 / (1 + math.exp(-gap))
        error = outcome - probability
        for side, team in enumerate(players):
            step = 0.10 * (error if side == 0 else -error)
            for player in team:
                if player:
                    self.ratings[int(player)] = self.ratings.get(int(player), 0.0) + step
        return error


def roster_tensor(radiant: Sequence[int] | None, dire: Sequence[int] | None,
                  device: torch.device) -> torch.Tensor | None:
    """Normalize optional account IDs into two complete pre-match rosters."""
    teams = [list(radiant or []), list(dire or [])]
    if any(len(team) > 5 for team in teams):
        raise ValueError("Supply at most five player IDs per team")
    supplied = [player for team in teams for player in team]
    if any(player < 0 for player in supplied):
        raise ValueError("Player IDs must be non-negative")
    known = [player for player in supplied if player]
    if len(set(known)) != len(known):
        raise ValueError("A player ID can appear only once in the rosters")
    if not known:
        return None
    padded = [team + [0] * (5 - len(team)) for team in teams]
    return torch.tensor(padded, dtype=torch.long, device=device)


class RosterWinForecast(nn.Module):
    """Forecast from the roster gap and hero pairs present at an observed prefix."""

    def __init__(self, heroes: int, num_players: int):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(heroes**2))
        self.bias = nn.Parameter(torch.zeros(()))
        self.strength_coef = nn.Parameter(torch.zeros(()))
        self.register_buffer("account_ids", torch.zeros(num_players, dtype=torch.long))
        self.register_buffer("ratings", torch.zeros(num_players))
        self.register_buffer("temperature", torch.ones(()))
        self.register_buffer("last_match_id", torch.zeros((), dtype=torch.long))

    def gap(self, rosters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up ratings from the checkpoint snapshot; unseen players start neutral."""
        if not len(self.account_ids):
            shape = rosters.shape[:-2]
            return self.ratings.new_zeros(shape), rosters.new_zeros(shape, dtype=torch.bool)
        indices = torch.searchsorted(self.account_ids, rosters.contiguous())
        indices = indices.clamp_max(len(self.account_ids) - 1)
        matched = (self.account_ids[indices] == rosters) & (rosters > 0)
        strength = self.ratings[indices].masked_fill(~matched, 0).mean(-1)
        complete = (rosters > 0).all(dim=(-2, -1))
        known_on_each_side = matched.any(dim=-1).all(dim=-1)
        return strength[..., 0] - strength[..., 1], complete & known_on_each_side

    def logits(self, pair_index: torch.Tensor, sign: torch.Tensor,
               strength: torch.Tensor) -> torch.Tensor:
        return self.bias + (self.weights[pair_index] * sign).sum(-1) + self.strength_coef * strength

    def predict(self, pair_index: torch.Tensor, sign: torch.Tensor,
                rosters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        strength, usable = self.gap(rosters)
        return (self.logits(pair_index, sign, strength) / self.temperature).sigmoid(), usable
