"""Learn hero positions and encode draft prefixes for the role-aware policy."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dota2drafter.processor.positions import SLOTS, position_assignments


def label_positions(path: Path, ids, picks, indexer, *, batches=(), cache_limit=None):
    """Load positions by match ID, preferring valid labels stored in match batches."""
    positions = torch.full_like(picks, -1)
    rows = {int(mid): i for i, mid in enumerate(ids)}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in itertools.islice(stream, cache_limit):
                if not line.strip():
                    continue
                row = json.loads(line)
                i = rows.get(int(row["id"]))
                if i is None:
                    continue
                for team, ordered in enumerate(position_assignments(row["players"], picks[i].tolist(), indexer)):
                    if ordered is not None:
                        positions[i, team] = torch.tensor(ordered, device=positions.device)
    for file in batches:
        batch = torch.load(file, weights_only=True, map_location="cpu")
        if "positions" not in batch:
            continue
        stored = batch["positions"]
        match_ids = batch["match_ids"]
        if stored.shape != (len(match_ids), 2, SLOTS):
            raise ValueError(f"Invalid position tensor shape in {file}")
        valid = (stored.sort(-1).values == torch.arange(SLOTS)).all(-1)
        for source, mid in enumerate(match_ids):
            i = rows.get(int(mid))
            if i is not None:
                positions[i] = torch.where(valid[source, :, None].to(positions.device),
                                           stored[source].to(positions.device), positions[i])
    return positions


def frequencies(teams, positions, patch, hero_count, num_patches=30):
    team_patch = patch[:, None, None].expand_as(teams)
    valid = positions >= 0
    indices = (team_patch[valid] * (hero_count + 1) + teams[valid]) * SLOTS + positions[valid]
    counts = torch.bincount(indices, minlength=num_patches * (hero_count + 1) * SLOTS)
    return counts.reshape(num_patches, hero_count + 1, SLOTS).float()


def role_tables(counts):
    total = counts.sum(0)
    pooled = (total + 0.25) / (total.sum(-1, keepdim=True) + 1.25)
    distr = (counts + 12 * pooled) / (counts.sum(-1, keepdim=True) + 12)
    # Preserve an explicit unsupported category rather than trusting the smoothed tail.
    credible = (distr >= 0.12) & (total >= 2)
    credible[:, 0] = False
    return distr.log(), credible


def permutations(device):
    return torch.tensor(list(itertools.permutations(range(SLOTS))), device=device)


def match_roles(hero_roles, perms):
    index = torch.arange(SLOTS, device=hero_roles.device)
    values = hero_roles[:, index, perms]
    best = values.sum(-1).argmax(1)
    return perms[best]


def feasible_lineups(teams, credible, perms):
    edges = credible.gather(1, teams[..., None].expand(-1, -1, SLOTS))
    return edges[:, torch.arange(SLOTS, device=edges.device), perms].all(-1).any(-1)


def exact_candidate_scores(teams, role_logits, credible, legal, perms):
    """Score candidate-role placements and the remaining capacity for each position."""
    device = teams.device
    count = (teams > 0).sum(1).clamp_max(SLOTS - 1)
    b = torch.arange(len(teams), device=device)
    slots = torch.arange(SLOTS, device=device)
    existing_log = role_logits[b[:, None], teams]
    existing_cred = credible[b[:, None], teams]
    assigned = slots[None, :] < count[:, None]
    remaining = slots[None, :] > count[:, None]
    role_pool = (credible & legal[:, :, None]).sum(1).float()
    availability = role_pool.log1p().clamp_max(4) * 0.22
    context = (existing_log[:, slots, perms] * assigned[:, None, :]).sum(-1)
    context += (availability[:, perms] * remaining[:, None, :]).sum(-1)
    valid = (existing_cred[:, slots, perms] | ~assigned[:, None, :]).all(-1)
    candidate_position = perms.T[count]
    options = torch.stack([
        context.masked_fill(candidate_position != k, -torch.inf).amax(-1) for k in range(SLOTS)
    ], dim=1)
    best = (role_logits + options[:, None, :]).amax(-1)
    best -= best.masked_fill(~legal, -torch.inf).amax(1, keepdim=True)
    feasible_roles = torch.stack([
        (valid & (candidate_position == k)).any(-1) for k in range(SLOTS)
    ], dim=1)
    feasible = (credible & feasible_roles[:, None, :]).any(-1) & legal
    return best, feasible


class LineupModel(nn.Module):
    """Set or two-hyperedge lineup encoder, with pick and role prediction heads."""

    def __init__(self, heroes, style, num_patches=30):
        super().__init__()
        dim = 64
        self.style = style
        self.heroes = heroes
        self.emb = nn.Embedding(heroes + 1, dim, padding_idx=0)
        self.patch = nn.Embedding(num_patches, dim)
        self.turn = nn.Embedding(25, dim)
        self.pool = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.incidence = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query = nn.Sequential(nn.Linear(4 * dim, 2 * dim), nn.GELU(),
                                   nn.Linear(2 * dim, dim))
        self.pick_bias = nn.Parameter(torch.zeros(heroes + 1))
        self.roles = nn.Linear(dim, SLOTS)
        self.role_key = nn.Linear(dim, dim, bias=False)
        self.role_out = nn.Linear(dim, SLOTS, bias=False)

    def forward(self, own, enemy, patch, turn):
        ids = torch.stack([own, enemy], dim=1)
        valid = ids > 0
        features = self.pool(self.emb(ids))
        count = valid.sum(-1, keepdim=True).clamp_min(1)
        edge = (features * valid[..., None]).sum(2) / count
        if self.style == "hypergraph":
            # Two hyperedges, one per team. Send each edge embedding back to its
            # heroes and aggregate contextualized hero messages into an updated edge.
            membership = edge[:, :, None].expand_as(features)
            opposed = membership.flip(1)
            messages = self.incidence(torch.cat([features, membership, opposed], dim=-1))
            edge = edge + (messages * valid[..., None]).sum(2) / count
        own_edge, enemy_edge = edge.unbind(1)
        context = self.query(torch.cat([
            own_edge, enemy_edge, self.patch(patch), self.turn(turn),
        ], dim=-1))
        table = self.emb.weight
        pick = context @ table.T / 8 + self.pick_bias
        role = self.roles(table)[None] + self.role_out(
            (context @ self.role_key.weight.T)[:, None] * table[None]
        )
        return pick, role


def logged_queries(drafts, patches, teams, roles, heroes):
    device = drafts.device
    is_pick = drafts[..., 0] == 1
    side = drafts[..., 1].long()
    actions = drafts[..., 2].long().clamp_min(0)
    match, turn = is_pick.nonzero().T
    acting = side[match, turn]
    steps = torch.arange(24, device=device)
    seen = (steps[None, :] < turn[:, None]) & is_pick[match]
    past = torch.where(seen, actions[match], 0)
    visible = torch.zeros((len(match), heroes + 1), device=device, dtype=torch.bool)
    visible.scatter_(1, past, True)

    def observed(selection):
        values = teams[match, selection]
        retained = torch.where(visible.gather(1, values), values, 0)
        # Stable compaction keeps picked heroes first for the matching routine.
        return retained.gather(1, (retained == 0).long().argsort(dim=1, stable=True))

    own, enemy = observed(acting), observed(1 - acting)
    history = torch.where(steps[None, :] < turn[:, None], actions[match], 0)
    legal = torch.ones_like(visible)
    legal.scatter_(1, history, False)
    target = actions[match, turn]
    slots = (teams[match, acting] == target[:, None]).long().argmax(1)
    return (own, enemy, patches[match], turn, legal, target, roles[match, acting, slots])


