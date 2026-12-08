"""Terminal minimax over the final four bans and two picks."""

import itertools
import math
import time

import numpy as np
import torch

from dota2drafter.models.role_drafter import teams_from_drafts

def reduce(values, side, axis):
    return (np.max if side == 0 else np.min)(values, axis=axis)


@torch.inference_mode()
def table(search, draft, turn):
    """Compute all terminal pick payoffs once, regardless of the future bans."""
    blank = draft.clone()
    blank[:, turn:, 2] = -1
    device = draft.device
    available = torch.ones(len(search.moves) + 1, dtype=torch.bool, device=device)
    available[0] = False
    available[draft[0, :turn, 2].long()] = False
    heroes = available.nonzero().flatten()
    n = len(heroes)
    roots = blank.expand(n, -1, -1).clone()
    root_mask = search.model.policy_logits(blank, torch.tensor([22], device=device), search.patch)[0, heroes].isfinite()
    roots[:, 22, 2] = heroes
    reply_mask = search.model.policy_logits(roots, torch.full((n,), 23, device=device), search.patch)[:, heroes].isfinite()
    row, col = (~torch.eye(n, dtype=torch.bool, device=device)).nonzero(as_tuple=True)
    q = np.full((n, n), np.nan)
    for rr, cc in zip(row.split(2048), col.split(2048), strict=True):
        terminal = roots[rr].clone()
        terminal[:, 23, 2] = heroes[cc]
        q[rr.cpu().numpy(), cc.cpu().numpy()] = search.model.forecast(
            teams_from_drafts(terminal), search.rosters
        ).cpu().numpy()
    return heroes.cpu().numpy(), root_mask.cpu().numpy(), reply_mask.cpu().numpy(), q


def pick_values(q, root_mask, reply_mask, excluded, sides):
    available = ~excluded
    root = available & root_mask
    root = np.where(root.any(1, keepdims=True), root, available)
    replies = available[:, None, :] & ~np.eye(len(q), dtype=bool)
    feasible = replies & reply_mask
    replies = np.where(feasible.any(2, keepdims=True), feasible, replies)
    value = reduce(np.where(replies, q, -np.inf if sides[1] == 0 else np.inf), sides[1], 2)
    return np.where(root, value, -np.inf if sides[0] == 0 else np.inf)


def ban_scores(search, draft, turn, deadline):
    heroes, roots, replies, q = table(search, draft, turn)
    sides = draft[0, :, 1].long().tolist()
    n = len(heroes)
    pairs = list(itertools.combinations(range(n), 22-turn))
    values = []
    for start in range(0, len(pairs), 128):
        if time.perf_counter() >= deadline:
            return None
        batch = np.asarray(pairs[start:start+128])
        excluded = np.zeros((len(batch), n), dtype=bool)
        excluded[np.arange(len(batch))[:, None], batch] = True
        values.extend(reduce(pick_values(q, roots, replies, excluded, sides[22:]), sides[22], 1))
    if turn == 19:
        cube = np.full((n, n, n), -np.inf if sides[21] == 0 else np.inf)
        for order in itertools.permutations(np.asarray(pairs).T):
            cube[order] = values
        matrix = reduce(cube, sides[21], 2)
        np.fill_diagonal(matrix, -np.inf if sides[20] == 0 else np.inf)
        values = reduce(matrix, sides[20], 1)
    elif turn == 20:
        matrix = np.full((n, n), -np.inf if sides[21] == 0 else np.inf)
        left, right = np.asarray(pairs).T
        matrix[left, right] = matrix[right, left] = values
        values = reduce(matrix, sides[21], 1)
    return heroes, np.asarray(values), len(pairs)


def four_bans(search, draft, deadline):
    heroes, root, reply, payoff = table(search, draft, 18)
    sides = draft[0, :, 1].long().tolist()
    n = len(heroes)
    # The last mover can recover the best surviving reply from the best five
    # before bans. If all feasible replies are banned, use the policy fallback.
    ordered = -payoff if sides[23] == 0 else payoff
    np.fill_diagonal(ordered, np.inf)
    best = np.argsort(np.where(reply, ordered, np.inf), axis=1)[:, :5]
    unrestricted = np.argsort(ordered, axis=1)[:, :5]
    full = math.comb(n, 4)
    sets = itertools.combinations(range(n), 4)
    offset = 0
    scores = np.empty(full, dtype=np.float32)
    row = np.arange(n)[None, :]
    while offset < full:
        if time.perf_counter() >= deadline:
            return None
        bans = np.asarray(list(itertools.islice(sets, 2048)))
        available = np.ones((len(bans), n), dtype=bool)
        available[np.arange(len(bans))[:, None], bans] = False
        surviving = available[:, best] & reply[row[:, :, None], best]
        legal_reply = best[row, surviving.argmax(2)]
        other = unrestricted[row, available[:, unrestricted].argmax(2)]
        chosen_reply = np.where(surviving.any(2), legal_reply, other)
        feasible_root = available & root
        legal_root = np.where(feasible_root.any(1, keepdims=True), feasible_root, available)
        q = payoff[row, chosen_reply]
        scores[offset:offset+len(bans)] = reduce(
            np.where(legal_root, q, -np.inf if sides[22] == 0 else np.inf), sides[22], 1)
        offset += len(bans)
    # Each unordered set is shared by all 24 orderings. Back up the
    # final ban into the corresponding ordered three-ban states.
    fill = -np.inf if sides[21] == 0 else np.inf
    triples = np.full((n, n, n), fill, dtype=np.float32)
    update = np.maximum.at if sides[21] == 0 else np.minimum.at
    sets = itertools.combinations(range(n), 4)
    for start in range(0, full, 65536):
        if time.perf_counter() >= deadline:
            return None
        batch = np.asarray(list(itertools.islice(sets, 65536))).T
        values = scores[start:start+batch.shape[1]]
        for surviving in itertools.combinations(range(4), 3):
            for order in itertools.permutations(surviving):
                update(triples, tuple(batch[i] for i in order), values)
    idx = np.arange(n)
    fill = -np.inf if sides[20] == 0 else np.inf
    triples[idx, :, idx] = fill
    triples[:, idx, idx] = fill
    pairs = reduce(triples, sides[20], 2)
    np.fill_diagonal(pairs, -np.inf if sides[19] == 0 else np.inf)
    roots = reduce(pairs, sides[19], 1)
    return heroes, roots, full


@torch.inference_mode()
def scores(search, history, deadline):
    turn = len(history)
    draft = search.drafts([history])
    if turn == 18:
        return four_bans(search, draft, deadline)
    if turn < 22:
        return ban_scores(search, draft, turn, deadline)
    if turn == 22:
        heroes, root, reply, payoff = table(search, draft, turn)
        sides = [side for _, side in search.schedule[turn:]]
        excluded = np.zeros((1, len(heroes)), dtype=bool)
        values = pick_values(payoff, root, reply, excluded, sides)[0]
        return heroes[root], values[root], int(reply[root].sum())
    turns = torch.tensor([turn], device=search.device)
    heroes = search.model.policy_logits(draft, turns, search.patch)[0].isfinite().nonzero().flatten()
    states = draft.expand(len(heroes), -1, -1).clone()
    states[:, turn, 2] = heroes
    values = search.model.forecast(teams_from_drafts(states), search.rosters)
    return heroes.cpu().numpy(), values.cpu().numpy(), len(heroes)

