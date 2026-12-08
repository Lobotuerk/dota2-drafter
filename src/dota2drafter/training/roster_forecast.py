"""Fit roster-aware win probabilities with a separate chronological calibration split."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from dota2drafter.models.role_drafter import pair_value_features, teams_from_drafts
from dota2drafter.models.roster_forecast import PlayerRatings, RosterWinForecast

FIT_PREFIXES = (4, 8, 12, 16, 20, 24)


def batch_rosters(batch: dict, rows: int) -> torch.Tensor:
    """Read account IDs in team order and zero-pad missing player metadata."""
    players = torch.zeros(rows, 2, 5, dtype=torch.long)
    for side, key in enumerate(("radiant_players", "dire_players")):
        metadata = batch.get(key)
        if metadata is None:
            continue
        for row, roster in enumerate(metadata):
            if row >= rows:
                raise ValueError(f"{key} has more entries than the draft batch")
            if roster is not None:
                account_ids = [int(player or 0) for player in roster[:5]]
                players[row, side, :len(account_ids)] = torch.tensor(account_ids)
    return players


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit one positive temperature from calibration logits only."""
    logits = logits.detach().double()
    labels = labels.double().unsqueeze(1).expand_as(logits)
    log_temp = logits.new_zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = log_temp.exp().clamp(0.05, 20)
        loss = F.binary_cross_entropy_with_logits(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temp.detach().exp().clamp(0.05, 20))


def fit_roster_forecast(
    drafts: torch.Tensor, labels: torch.Tensor, roster: torch.Tensor,
    ids: list[int], patches: torch.Tensor, heroes: int,
) -> RosterWinForecast | None:
    """Fit ratings and the prefix model without looking at calibration outcomes."""
    order = sorted(range(len(ids)), key=ids.__getitem__)
    roster_rows = roster.tolist()
    truth = labels.detach().cpu().tolist()
    versions = patches.detach().cpu().tolist()
    full = [i for i in order if all(all(team) for team in roster_rows[i])]
    if len(full) < 2:
        return None
    latest = versions[full[-1]]
    current = [i for i in full if versions[i] == latest]
    cal_size = min(len(full) - 1, max(1, min(250, len(current) // 5)))
    calibration = full[-cal_size:]
    cutoff = ids[calibration[0]]
    training = [i for i in full if ids[i] < cutoff]

    history = PlayerRatings()
    strength = [0.0] * len(ids)
    for i in order:
        if ids[i] >= cutoff:
            break
        gap = history.gap(roster_rows[i])
        strength[i] = gap
        history.update(roster_rows[i], truth[i], gap)
    for i in calibration:
        strength[i] = history.gap(roster_rows[i])

    device = drafts.device
    gaps = torch.tensor(strength, device=device)

    def design(rows, prefixes):
        turns = torch.as_tensor(prefixes, device=device)
        indices = torch.as_tensor(rows, device=device).repeat_interleave(len(turns))
        teams = teams_from_drafts(drafts[indices], turns.repeat(len(rows)))
        pair_indices, signs = pair_value_features(teams, heroes)
        return pair_indices, signs.float(), gaps[indices], labels[indices]

    # Fit coefficients against the same sampled prefix lengths as the experiment.
    index, signs, gap, target = design(training, FIT_PREFIXES)
    predictor = RosterWinForecast(heroes, 0).to(device)
    optimizer = torch.optim.LBFGS(
        predictor.parameters(), max_iter=75, line_search_fn="strong_wolfe",
        tolerance_grad=1e-7, tolerance_change=1e-9,
    )

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(predictor.logits(index, signs, gap), target)
        weights = predictor.weights
        penalty = 0.0025 * weights[:heroes].square().sum()
        penalty = penalty + 0.01 * weights[heroes:].square().sum()
        penalty = penalty + 0.005 * predictor.strength_coef.square()
        (loss + penalty).backward()
        return loss + penalty

    optimizer.step(closure)
    with torch.no_grad():
        ci, cs, cg, _ = design(calibration, range(1, 25))
        cal_logits = predictor.logits(ci, cs, cg).reshape(len(calibration), 24)
    temperature = fit_temperature(cal_logits, labels[calibration])

    # The final snapshot is for future matches. Calibration used the frozen earlier snapshot.
    for i in order:
        if ids[i] >= cutoff:
            history.update(roster_rows[i], truth[i], history.gap(roster_rows[i]))
    players = sorted(history.ratings)
    predictor.account_ids = torch.tensor(players, dtype=torch.long, device=device)
    predictor.ratings = torch.tensor([history.ratings[p] for p in players], device=device)
    predictor.temperature.fill_(temperature)
    predictor.last_match_id.fill_(max(ids))
    if not all(parameter.isfinite().all() for parameter in predictor.parameters()):
        raise RuntimeError("Roster forecast training produced non-finite coefficients")
    print(f"Roster forecast | fit {len(training)} | calibration {len(calibration)} | "
          f"rated players {len(players)} | temperature {temperature:.3f}", flush=True)
    return predictor.eval()
