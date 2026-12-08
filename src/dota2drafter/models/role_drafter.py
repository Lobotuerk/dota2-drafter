"""The role-aware policy and its independent ally/counter value model."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dota2drafter.models.lineup import (
    SLOTS,
    LineupModel,
    exact_candidate_scores,
    permutations,
    role_tables,
)
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from dota2drafter.models.roster_forecast import RosterWinForecast

DEFAULT_CHECKPOINT = Path("models/role_drafter.pt")
CHECKPOINT_FORMAT = "role-drafter-v1"
DRAFT_LENGTH = 24


def teams_from_drafts(drafts: torch.Tensor, before: torch.Tensor | None = None) -> torch.Tensor:
    """Return padded Radiant and Dire picks in observed draft order."""
    steps = torch.arange(drafts.shape[1], device=drafts.device)
    pick = (drafts[..., 0] == 1) & (drafts[..., 2] > 0)
    if before is not None:
        pick = pick & (steps < before[:, None])
    sides = torch.arange(2, device=drafts.device)[None, :, None]
    observed = pick[:, None] & (drafts[:, None, :, 1] == sides)
    selected = torch.where(observed, steps, len(steps)).sort(-1).values[..., :SLOTS]
    heroes = drafts[:, None, :, 2].long().expand(-1, 2, -1)
    return heroes.gather(-1, selected.clamp_max(len(steps) - 1)).masked_fill(
        selected == len(steps), 0
    )


def fit_popularity(drafts: torch.Tensor, patches: torch.Tensor, heroes: int,
                   num_patches: int) -> torch.Tensor:
    """Fit smoothed pick and ban distributions for each patch and phase."""
    hero = drafts[..., 2].long()
    group = torch.arange(DRAFT_LENGTH, device=drafts.device) // 8 * 2 + drafts[..., 0].long()
    width = heroes + 1
    index = (patches[:, None] * 6 + group) * width + hero.clamp_min(0)
    counts = torch.bincount(index[hero > 0], minlength=num_patches * 6 * width)
    counts = counts.reshape(num_patches, 6, width).float()
    pooled = F.normalize(counts.sum(0) + 1, p=1, dim=-1)
    return F.normalize(counts + 100 * pooled, p=1, dim=-1).log()


def pair_value_features(teams: torch.Tensor, hero_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Index additive, symmetric ally and antisymmetric counter features."""
    radiant, dire = teams.unbind(1)
    pair_slots = torch.triu_indices(SLOTS, SLOTS, offset=1, device=teams.device)
    num_pairs = hero_count * (hero_count - 1) // 2

    def pairs(a, b):
        lo, hi = a.minimum(b) - 1, a.maximum(b) - 1
        valid = (lo >= 0) & (hi > lo)
        return (hi * (hi - 1) // 2 + lo).clamp_min(0), valid

    same = [pairs(team[:, pair_slots[0]], team[:, pair_slots[1]]) for team in (radiant, dire)]
    cross, cross_valid = pairs(radiant[:, :, None], dire[:, None, :])
    idx = torch.cat([
        (radiant - 1).clamp_min(0), (dire - 1).clamp_min(0),
        same[0][0] + hero_count, same[1][0] + hero_count,
        cross.flatten(1) + hero_count + num_pairs,
    ], dim=1)
    ordering = 2 * (radiant[:, :, None] < dire[:, None, :]).long() - 1
    sign = torch.cat([
        (radiant > 0).long(), -(dire > 0).long(),
        same[0][1].long(), -same[1][1].long(),
        (ordering * cross_valid).flatten(1),
    ], dim=1)
    return idx, sign


class AllyCounterValue(nn.Module):
    """Ridge logistic win model with an explicit Radiant intercept."""

    def __init__(self, heroes: int):
        super().__init__()
        self.heroes = heroes
        self.weights = nn.Parameter(torch.zeros(heroes**2, dtype=torch.float64))
        self.intercept = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, teams: torch.Tensor) -> torch.Tensor:
        index, sign = pair_value_features(teams, self.heroes)
        return self.intercept + (self.weights[index] * sign).sum(1)

    def fit(self, teams: torch.Tensor, radiant_wins: torch.Tensor) -> None:
        index, sign = pair_value_features(teams, self.heroes)
        labels = radiant_wins.to(self.weights)
        optimizer = torch.optim.LBFGS(
            self.parameters(), max_iter=100, line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            logits = self.intercept + (self.weights[index] * sign).sum(1)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss = loss + 0.0025 * self.weights[:self.heroes].square().sum()
            loss = loss + 0.01 * self.weights[self.heroes:].square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)


class RoleAwareDrafter(nn.Module):
    """Prefix policy with explicit role constraints and an independent win model."""

    def __init__(self, hero_api_ids: list[int], num_patches: int):
        super().__init__()
        self.hero_api_ids = tuple(hero_api_ids)
        self.hero_count = len(hero_api_ids)
        self.num_patches = num_patches
        self.policy = LineupModel(self.hero_count, "set", num_patches=num_patches)
        self.value = AllyCounterValue(self.hero_count)
        self.roster_forecast: RosterWinForecast | None = None
        self.value_training: dict | None = None
        width = self.hero_count + 1
        self.register_buffer("role_log_probs", torch.zeros(num_patches, width, SLOTS))
        self.register_buffer("credible_roles", torch.zeros(num_patches, width, SLOTS, dtype=torch.bool))
        self.register_buffer("popularity", torch.zeros(num_patches, 6, width))
        self.register_buffer("seen_patches", torch.zeros(num_patches, dtype=torch.bool))
        self.register_buffer("assignments", permutations("cpu"), persistent=False)

    def fitted_patch(self, requested: torch.Tensor) -> torch.Tensor:
        """Use the requested patch when trained, falling back to the nearest earlier one."""
        inventory = torch.arange(self.num_patches, device=requested.device)
        eligible = self.seen_patches & (inventory <= requested[..., None])
        fallback = inventory.masked_fill(~self.seen_patches, self.num_patches).amin()
        prior = inventory.expand_as(eligible).masked_fill(~eligible, -1).amax(-1)
        return torch.where(prior >= 0, prior, fallback)

    @torch.no_grad()
    def set_statistics(self, drafts, patches, position_counts) -> None:
        self.popularity.copy_(fit_popularity(drafts, patches, self.hero_count, self.num_patches))
        role_log, supported = role_tables(position_counts)
        self.role_log_probs.copy_(role_log)
        self.credible_roles.copy_(supported)
        self.seen_patches[patches.unique()] = True

    @torch.no_grad()
    def policy_logits(
        self, drafts: torch.Tensor, turns: torch.Tensor, patch_id: int = LATEST_PATCH_ID,
        *, enforce_final_roles: bool = True,
    ) -> torch.Tensor:
        """Score legal actions from the prefix, including the known action type and side."""
        rows = torch.arange(len(drafts), device=drafts.device)
        patch = self.fitted_patch(torch.full_like(turns, patch_id))
        action = drafts[rows, turns, 0].long()
        side = drafts[rows, turns, 1].long()
        phase = turns // 8 * 2 + action
        logits = self.popularity[patch, phase].clone()
        steps = torch.arange(drafts.shape[1], device=drafts.device)
        prefix = drafts[..., 2].long().masked_fill(steps >= turns[:, None], 0).clamp_min(0)
        legal = torch.ones_like(logits, dtype=torch.bool)
        legal.scatter_(1, prefix, False)
        legal[:, 0] = False
        pick = action == 1
        if pick.any():
            selected = teams_from_drafts(drafts[pick], turns[pick])
            team = side[pick]
            batch = torch.arange(len(selected), device=drafts.device)
            own, enemy = selected[batch, team], selected[batch, 1 - team]
            p = patch[pick]
            allowed = legal[pick]
            role_score, feasible = exact_candidate_scores(
                own, self.role_log_probs[p], self.credible_roles[p], allowed, self.assignments,
            )
            pick_logits, _ = self.policy(own, enemy, p, turns[pick])
            pick_probs = pick_logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)
            logits[pick] = 0.65 * (logits[pick] + 0.35 * role_score) + 0.35 * pick_probs
            if enforce_final_roles:
                require = ((own > 0).sum(1) == SLOTS - 1) & feasible.any(1)
                legal[pick] = allowed & (~require[:, None] | feasible)
        return logits.masked_fill(~legal, -torch.inf)

    @torch.no_grad()
    def positions(self, heroes: torch.Tensor, patch_id: int = LATEST_PATCH_ID):
        """Assign a complete lineup to distinct positions and return its feasibility."""
        patch = self.fitted_patch(torch.as_tensor(patch_id, device=heroes.device))
        rows = torch.arange(SLOTS, device=heroes.device)
        logp = self.role_log_probs[patch][heroes]
        scores = logp[:, rows, self.assignments].sum(-1)
        valid = self.credible_roles[patch][heroes][:, rows, self.assignments].all(-1)
        feasible = valid.any(1)
        scores = scores.masked_fill(~valid & feasible[:, None], -torch.inf)
        return self.assignments[scores.argmax(-1)] + 1, feasible

    def predict_proba(self, drafts: torch.Tensor) -> torch.Tensor:
        """Hero-only value used to rank candidate picks."""
        return self.value(teams_from_drafts(drafts)).sigmoid()

    def forecast(self, teams: torch.Tensor, rosters: torch.Tensor | None = None,
                 *, match_id: int | None = None) -> torch.Tensor:
        """Estimate win probability from the current lineup and optional pre-match rosters."""
        baseline = self.value(teams).sigmoid()
        model = self.roster_forecast
        if rosters is None or model is None:
            return baseline
        if match_id is not None and match_id <= model.last_match_id:
            raise ValueError("This roster snapshot includes the requested match or later matches")
        rosters = rosters.to(teams.device)
        if rosters.shape == (2, SLOTS):
            rosters = rosters.expand(len(teams), -1, -1)
        if rosters.shape != teams.shape:
            raise ValueError("Rosters must have shape (2, 5) or one roster per draft")
        indices, signs = pair_value_features(teams, self.hero_count)
        calibrated, usable = model.predict(indices, signs, rosters)
        return torch.where(usable, calibrated.to(baseline), baseline)

    def checkpoint(self) -> dict:
        checkpoint = {"format": CHECKPOINT_FORMAT, "hero_api_ids": list(self.hero_api_ids),
                      "num_patches": self.num_patches, "model_state": self.state_dict()}
        if self.roster_forecast is not None:
            checkpoint["roster_count"] = len(self.roster_forecast.account_ids)
        if self.value_training is not None:
            checkpoint["value_training"] = self.value_training
        return checkpoint

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, hero_api_ids: list[int], device):
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("Expected a role-aware drafter checkpoint")
        if checkpoint["hero_api_ids"] != list(hero_api_ids):
            raise ValueError("Checkpoint hero mapping differs from the current hero index")
        model = cls(hero_api_ids, checkpoint["num_patches"]).to(device)
        if "roster_count" in checkpoint:
            model.roster_forecast = RosterWinForecast(model.hero_count, checkpoint["roster_count"]).to(
                device
            )
        model.load_state_dict(checkpoint["model_state"])
        model.value_training = checkpoint.get("value_training")
        if not model.seen_patches.any():
            raise ValueError("Checkpoint contains no fitted patches")
        return model.eval()
