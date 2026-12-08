"""Captains Mode draft order shared by inference strategies."""

# Standard Dota 2 Captains Mode draft schedule (24 steps).
# Each tuple: (action_type, team) where action_type is 'ban' or 'pick',
# and team is 0 (Radiant) or 1 (Dire).
DRAFT_SCHEDULE: list[tuple[str, int]] = [
    ("ban", 1),   # 0
    ("ban", 1),   # 1
    ("ban", 0),  # 2
    ("ban", 0),  # 3
    ("ban", 1),   # 4
    ("ban", 0),   # 5
    ("ban", 0),  # 6
    ("pick", 1),  # 7
    ("pick", 0),   # 8
    ("ban", 1),   # 9
    ("ban", 1),  # 10
    ("ban", 0),  # 11
    ("pick", 0),   # 12
    ("pick", 1),   # 13
    ("pick", 1),  # 14
    ("pick", 0),  # 15
    ("pick", 0),   # 16
    ("pick", 1),   # 17
    ("ban", 1),  # 18
    ("ban", 0),  # 19
    ("ban", 1),  # 20
    ("ban", 0),  # 21
    ("pick", 1),  # 22
    ("pick", 0),  # 23
]

def get_draft_schedule(first_pick_team: int = 1) -> tuple[tuple[str, int], ...]:
    """Return the configured draft order with the requested side picking first."""
    if first_pick_team not in (0, 1):
        raise ValueError("First pick team must be Radiant (0) or Dire (1)")
    return tuple((action, team if first_pick_team == 1 else 1 - team)
                 for action, team in DRAFT_SCHEDULE)


