"""Read cached draft tensors and compute paired benchmark intervals."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dota2drafter.dataset.holdout import batch_match_ids, batch_patch_ids  # noqa: E402


def load_matches(data_dir, pattern):
    batches = [
        torch.load(file, map_location="cpu", weights_only=True)
        for file in sorted(data_dir.glob(pattern))
    ]
    drafts = torch.cat([batch["x"].reshape(-1, 24, 4) for batch in batches])
    labels = torch.cat([batch["y"].reshape(-1) for batch in batches]).float()
    ids = np.array([int(match_id) for batch in batches for match_id in batch_match_ids(batch)])
    patches = np.array([patch for batch in batches for patch in batch_patch_ids(batch)])
    if len(np.unique(ids)) != len(drafts):
        raise ValueError(f"Duplicate match IDs in {pattern}")
    return drafts, labels, ids, patches


def team_picks(drafts, num_heroes):
    picks = drafts[:, :, 0] == 1
    teams = []
    for side in (0, 1):
        mask = picks & (drafts[:, :, 1] == side)
        if not torch.all(mask.sum(1) == 5):
            raise ValueError("Expected five picks per team")
        teams.append(drafts[:, :, 2][mask].long().reshape(-1, 5))
    teams = torch.stack(teams, dim=1)
    sorted_picks = teams.flatten(1).sort(dim=1).values
    if not torch.all((sorted_picks[:, 1:] > sorted_picks[:, :-1])
                     & (sorted_picks[:, 1:] <= num_heroes)) or sorted_picks.min() < 1:
        raise ValueError("Expected ten distinct, mapped heroes in each match")
    return teams


def paired_interval(folds, variant, control, metric):
    rng = np.random.default_rng(703)
    differences = [fold[variant][metric] - fold[control][metric] for fold in folds]
    resampled_sum = np.zeros(4000)
    for diff in differences:
        resampled_sum += diff[rng.integers(len(diff), size=(4000, len(diff)))].sum(1)
    count = sum(map(len, differences))
    return {"delta": float(sum(diff.sum() for diff in differences) / count),
            "interval": (np.quantile(resampled_sum / count, [0.025, 0.975])).tolist()}
