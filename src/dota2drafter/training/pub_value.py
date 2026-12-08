"""Train the patch-conditioned draft value head and materialize it for serving."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dota2drafter.dataset.holdout import batch_match_ids, batch_patch_ids
from dota2drafter.models.role_drafter import DRAFT_LENGTH, AllyCounterValue, pair_value_features, teams_from_drafts
from dota2drafter.models.roster_forecast import PlayerRatings, RosterWinForecast

PUB_PRIOR_SCALE = 1.5
PUB_MATCH_LIMIT = 500
SPARSE_PENALTY = 0.0003


def load_patch_audit(data_dir: Path) -> tuple[dict[int, int], dict[int, int], set[int]]:
    path = data_dir / "forecast_patch_audit.json"
    if not path.is_file():
        return {}, {}, set()
    audit = json.loads(path.read_text(encoding="utf-8"))
    return ({int(k): int(v) for k, v in audit["pro_overrides"].items()},
            {int(k): int(v) for k, v in audit["pub_overrides"].items()},
            set(map(int, audit["excluded_pro_ids"])))


def load_same_patch_pubs(data_dir: Path, patch: int, pro_ids: list[int], cutoff: int,
                        patch_overrides: dict[int, int], heroes: int, device: torch.device):
    """Load up to the latest 500 distinct current-patch pubs before the cutoff."""
    seen = set(pro_ids)
    teams, labels, ids = [], [], []
    for path in sorted(data_dir.glob("games_batch_*.pt")):
        batch = torch.load(path, weights_only=True, map_location="cpu")
        rows = []
        for i, (mid, version) in enumerate(zip(batch_match_ids(batch), batch_patch_ids(batch), strict=True)):
            mid = int(mid)
            if mid < cutoff and mid not in seen and patch_overrides.get(mid, version) == patch:
                rows.append(i)
                ids.append(mid)
                seen.add(mid)
        if rows:
            teams.append(teams_from_drafts(batch["x"].reshape(-1, DRAFT_LENGTH, 4)[rows]))
            labels.append(batch["y"].reshape(-1)[rows])
    if not teams:
        return None, None, []
    recent = sorted(range(len(ids)), key=ids.__getitem__)[-PUB_MATCH_LIMIT:]
    lineup = torch.cat(teams)[recent].to(device)
    outcomes = torch.cat(labels)[recent].to(device, dtype=torch.double)
    ordered = lineup.flatten(1).sort().values
    if ((ordered[:, 0] < 1) | (ordered[:, -1] > heroes)).any() or (ordered.diff() <= 0).any():
        raise ValueError("Each pub needs ten distinct, mapped hero picks")
    if not ((outcomes == 0) | (outcomes == 1)).all():
        raise ValueError("Invalid pub match outcome")
    return lineup, outcomes, [ids[i] for i in recent]


def _fit_dense(heroes, batch, offset, *, patch_count=0, anchor=None, weight_prior=None, patch_prior=None):
    index, sign, patches, y = batch
    initial = (offset.new_zeros(heroes**2), offset.new_zeros(())) if anchor is None else anchor[:2]
    weights, bias = (nn.Parameter(parameter.detach().clone()) for parameter in initial)
    patch = nn.Parameter(offset.new_zeros(patch_count, heroes)) if patch_count else None
    optimizer = torch.optim.LBFGS([weights, bias] if patch is None else [weights, bias, patch],
                                  max_iter=90, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = (weights[index] * sign).sum(1) + bias + offset
        shift = weights if weight_prior is None else weights - weight_prior
        penalty = 0.0025 * shift[:heroes].square().sum() + 0.01 * shift[heroes:].square().sum()
        if patch is not None:
            logits = logits + (patch[patches[:, None], index[:, :10]] * sign[:, :10]).sum(1)
            delta = patch if patch_prior is None else patch - patch_prior
            penalty = penalty + 0.01 * delta.square().sum() + 0.03 * patch.diff(dim=0).square().sum()
        loss = F.binary_cross_entropy_with_logits(logits, y) + penalty
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach(), bias.detach(), None if patch is None else patch.detach()


@torch.no_grad()
def _sparse_correction(index, sign, y, offset, width):
    params = offset.new_zeros(width)
    step = 1.0
    for _ in range(100):
        logits = offset + (params[index] * sign).sum(1)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        residual = (logits.sigmoid() - y)[:, None] * sign
        gradient = torch.zeros_like(params).scatter_add_(0, index.flatten(), residual.flatten()) / len(y)
        while True:
            proposal = params - step * gradient
            proposal = proposal.sign() * (proposal.abs() - step * SPARSE_PENALTY).clamp_min(0)
            change = proposal - params
            next_logits = offset + (proposal[index] * sign).sum(1)
            bound = loss + gradient.dot(change) + change.square().sum() / (2 * step)
            if F.binary_cross_entropy_with_logits(next_logits, y) <= bound + 1e-12:
                break
            step *= 0.5
        params = proposal
        if change.abs().max() < 1e-6:
            break
        step *= 1.2
    return params


def _fit_roster_prior(ids, roster, y):
    history = PlayerRatings()
    players, labels = roster.tolist(), y.detach().cpu().tolist()
    gaps = [0.0] * len(ids)
    for row in sorted(range(len(ids)), key=ids.__getitem__):
        gaps[row] = history.gap(players[row])
        history.update(players[row], labels[row], gaps[row])

    features = torch.tensor(gaps, dtype=torch.float32, device=y.device)[:, None]
    head = nn.Linear(1, 1).to(y.device)
    optimizer = torch.optim.LBFGS(head.parameters(), line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(features).flatten(), y.float())
        loss.backward()
        return loss

    optimizer.step(closure)
    return history, head.weight.detach().item(), head.bias.detach().item(), head(features).flatten().detach().double()


def fit_pub_value(heroes, teams, outcomes, patches, ids, roster, pub_teams, pub_outcomes, patch_count):
    """Fit the tested terminal model and freeze its current-patch coefficients."""
    target = int(patches.max())
    index, sign = pair_value_features(teams, heroes)
    y = outcomes.double()
    sign = sign.double()
    batch = index, sign, patches, y
    weight_prior = patch_prior = None
    if pub_teams is not None:
        pub_index, pub_sign = pair_value_features(pub_teams, heroes)
        pub_patch = torch.full_like(pub_outcomes, target, dtype=torch.long)
        pub_batch = pub_index, pub_sign.double(), pub_patch, pub_outcomes
        zeros = torch.zeros_like(pub_outcomes)
        pub_dense = _fit_dense(heroes, pub_batch, zeros)
        pub_weights, _, pub_patch_effect = _fit_dense(heroes, pub_batch, zeros, patch_count=patch_count,
                                                     anchor=pub_dense)
        weight_prior = PUB_PRIOR_SCALE * pub_weights
        patch_prior = torch.zeros_like(pub_patch_effect)
        patch_prior[target] = PUB_PRIOR_SCALE * pub_patch_effect[target]

    history, strength, intercept, offset = _fit_roster_prior(ids, roster, y)
    dense = _fit_dense(heroes, batch, offset, weight_prior=weight_prior)
    weights, bias, patch = _fit_dense(heroes, batch, offset, patch_count=patch_count, anchor=dense,
                                     weight_prior=weight_prior, patch_prior=patch_prior)
    logits = offset + bias + (weights[index] * sign).sum(1)
    logits = logits + (patch[patches[:, None], index[:, :10]] * sign[:, :10]).sum(1)
    weights = weights + _sparse_correction(index, sign, y, logits, heroes**2)
    weights[:heroes] += patch[target]

    device = y.device
    value = AllyCounterValue(heroes).to(device)
    accounts = sorted(history.ratings)
    forecast = RosterWinForecast(heroes, len(accounts)).to(device)
    with torch.no_grad():
        value.weights.copy_(weights)
        value.intercept.copy_(bias)
        forecast.weights.copy_(weights)
        forecast.bias.copy_(bias + intercept)
        forecast.strength_coef.fill_(strength)
        forecast.account_ids.copy_(torch.tensor(accounts, device=device))
        forecast.ratings.copy_(torch.tensor([history.ratings[p] for p in accounts], device=device))
        forecast.last_match_id.fill_(max(ids))

    metadata = {"architecture": "dense_patch_pub_sparse", "patch": target, "pub_prior_scale": PUB_PRIOR_SCALE,
                "sparse_penalty": SPARSE_PENALTY, "pro_matches": len(ids),
                "same_patch_pro_matches": int((patches == target).sum()),
                "pub_matches": 0 if pub_teams is None else len(pub_teams)}
    return value.eval(), forecast.eval(), metadata
