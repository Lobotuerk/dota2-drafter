"""Validate STRATZ position labels against observed hero lineups."""

import torch

SLOTS = 5
POSITION_INDEX = {f"POSITION_{i + 1}": i for i in range(SLOTS)}


def position_assignments(players, picks, indexer):
    """Return complete side assignments in the same order as their hero picks."""
    rosters = [{}, {}]
    for player in players or []:
        raw_id = player.get("heroId")
        hero = indexer.get(int(raw_id)) if raw_id is not None else None
        slot = POSITION_INDEX.get(player.get("position"))
        radiant = player.get("isRadiant")
        if radiant is None and player.get("team") in (1, 2):
            radiant = player["team"] == 1
        if hero is not None and radiant is not None and slot is not None:
            rosters[not radiant][hero] = slot
    assignments = []
    for actual, roster in zip(picks, rosters, strict=True):
        ordered = [roster.get(hero, -1) for hero in actual]
        assignments.append(ordered if sorted(ordered) == list(range(SLOTS)) else None)
    return assignments


def positions_for_draft(draft, players, indexer):
    picks = [draft[(draft[:, 0] == 1) & (draft[:, 1] == team), 2].long().tolist()
             for team in (0, 1)]
    assignments = position_assignments(players, picks, indexer)
    return torch.tensor([team if team is not None else [-1] * SLOTS for team in assignments],
                        dtype=torch.long)
