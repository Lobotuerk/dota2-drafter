#!/usr/bin/env python3
"""Fit a role-aware serving checkpoint from cached pro drafts and same-patch pubs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.nn import functional as F

from dota2drafter.dataset.holdout import batch_match_ids, batch_patch_ids
from dota2drafter.models.lineup import frequencies, label_positions, logged_queries
from dota2drafter.models.role_drafter import (
    DEFAULT_CHECKPOINT,
    DRAFT_LENGTH,
    RoleAwareDrafter,
    teams_from_drafts,
)
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from dota2drafter.training.pub_value import PUB_MATCH_LIMIT, fit_pub_value, load_patch_audit, load_same_patch_pubs
from dota2drafter.training.roster_forecast import batch_rosters


def prefix_policy_loss(policy, batch):
    own, enemy, patch, turn, legal, target, position = batch
    logits, roles = policy(own, enemy, patch, turn)
    pick_loss = F.cross_entropy(logits.masked_fill(~legal, -torch.inf), target)
    rows = torch.arange(len(target), device=target.device)
    role_loss = F.cross_entropy(roles[rows, target], position, ignore_index=-1,
                                reduction="sum") / (position >= 0).sum().clamp_min(1)
    return pick_loss, role_loss


def load_training_drafts(data_dir: Path, before_match_id: int | None = None, *,
                         patch_overrides: dict[int, int] | None = None,
                         excluded_ids: set[int] | None = None):
    hero_api_ids = sorted(map(int, json.loads((data_dir / "hero_indexer.json").read_text(
        encoding="utf-8"
    ))))
    paths = sorted(data_dir.glob("drafts_batch_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No pro draft batches in {data_dir}")
    drafts, wins, ids, patch_ids, rosters = [], [], [], [], []
    for path in paths:
        batch = torch.load(path, weights_only=True, map_location="cpu")
        ids.extend(int(match_id) for match_id in batch_match_ids(batch))
        patch_ids.extend(batch_patch_ids(batch))
        draft = batch["x"].reshape(-1, DRAFT_LENGTH, 4)
        drafts.append(draft)
        rosters.append(batch_rosters(batch, len(draft)))
        wins.append(batch["y"].reshape(-1))
    overrides = patch_overrides or {}
    patch = torch.tensor([overrides.get(mid, version) for mid, version in zip(ids, patch_ids, strict=True)])
    x, y = torch.cat(drafts), torch.cat(wins).float()
    roster = torch.cat(rosters)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate pro match IDs in the training dataset")
    if before_match_id is not None or excluded_ids:
        excluded = excluded_ids or set()
        keep = torch.tensor([mid not in excluded and (before_match_id is None or mid < before_match_id) for mid in ids])
        ids = [mid for mid, eligible in zip(ids, keep.tolist(), strict=True) if eligible]
        x, y, patch, roster = x[keep], y[keep], patch[keep], roster[keep]
    if not ids:
        raise ValueError("No training matches before the requested cutoff")
    if not ((y == 0) | (y == 1)).all() or patch.min() < 0:
        raise ValueError("Invalid match outcome or patch ID")
    return hero_api_ids, x, y, patch, ids, roster


def fit_win_heads(model, data_dir, teams, y, patch, ids, roster, before_match_id, pub_overrides,
                  *, pub_before_match_id=None):
    target = int(patch.max())
    cutoff = max(ids) + 1 if before_match_id is None else before_match_id
    if pub_before_match_id is not None:
        cutoff = min(cutoff, pub_before_match_id)
    pub_teams, pub_outcomes, pub_ids = load_same_patch_pubs(data_dir, target, ids, cutoff, pub_overrides,
                                                          model.hero_count, teams.device)
    model.value, model.roster_forecast, model.value_training = fit_pub_value(
        model.hero_count, teams, y, patch, ids, roster, pub_teams, pub_outcomes, max(LATEST_PATCH_ID, target) + 1)
    model.value_training.update(pub_rule="most_recent_same_patch", pub_limit=PUB_MATCH_LIMIT,
                                pub_cutoff_match_id=cutoff, pub_match_ids=pub_ids)
    if not all(parameter.isfinite().all() for head in (model.value, model.roster_forecast)
               for parameter in head.parameters()):
        raise RuntimeError("Win training produced non-finite weights")
    print(f"Win model | patch {target} | {len(ids)} pro drafts | {model.value_training['pub_matches']} pubs", flush=True)


def train_role_drafter(
    data_dir: Path, positions_path: Path, *, device: torch.device, seed: int = 42,
    updates: int = 960, batch_size: int = 256, before_match_id: int | None = None,
    pub_before_match_id: int | None = None,
) -> RoleAwareDrafter:
    """Train the policy, role priors and value independently on eligible pro matches."""
    pro_overrides, pub_overrides, excluded = load_patch_audit(data_dir)
    hero_api_ids, x, y, patch, ids, roster = load_training_drafts(
        data_dir, before_match_id, patch_overrides=pro_overrides, excluded_ids=excluded)
    heroes = len(hero_api_ids)
    teams = teams_from_drafts(x)
    all_picks = teams.flatten(1).sort(1).values
    if (all_picks[:, 0] < 1).any() or (all_picks[:, 1:] <= all_picks[:, :-1]).any():
        raise ValueError("Each training match needs ten distinct picks")
    if x[..., 2].max() > heroes or (x[..., 0].sum(1) != 10).any():
        raise ValueError("Drafts contain invalid picks or hero indices")
    indexer = {h: i + 1 for i, h in enumerate(hero_api_ids)}
    labels = label_positions(positions_path, ids, teams, indexer,
                             batches=sorted(data_dir.glob("drafts_batch_*.pt")))
    known_teams = int((labels >= 0).all(-1).sum())
    if not known_teams:
        raise ValueError("No complete position labels matched the eligible pro drafts")

    num_patches = max(LATEST_PATCH_ID, int(patch.max())) + 1
    torch.manual_seed(seed + 5800)
    model = RoleAwareDrafter(hero_api_ids, num_patches).to(device)
    x, y, patch = x.to(device), y.to(device), patch.to(device)
    teams, labels = teams.to(device), labels.to(device)
    counts = frequencies(teams, labels, patch, heroes, num_patches)
    model.set_statistics(x, patch, counts)
    print(f"{device} | {len(x)} pro matches | {known_teams} labeled teams", flush=True)

    queries = logged_queries(x, patch, teams, labels, heroes)
    generator = torch.Generator(device=device).manual_seed(seed + 7840)
    optimizer = torch.optim.AdamW(model.policy.parameters(), lr=0.0015, weight_decay=0.01)
    for step in range(updates):
        index = torch.randint(len(queries[0]), (batch_size,), generator=generator, device=device)
        loss, role_loss = prefix_policy_loss(model.policy, (field[index] for field in queries))
        optimizer.zero_grad(set_to_none=True)
        (loss + 0.2 * role_loss).backward()
        optimizer.step()
        if (step + 1) % 96 == 0 or step + 1 == updates:
            print(f"Prefix update {step + 1}/{updates} | pick loss {loss.item():.4f}",
                  flush=True)
    fit_win_heads(model, data_dir, teams, y, patch, ids, roster, before_match_id, pub_overrides,
                  pub_before_match_id=pub_before_match_id)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Training produced non-finite weights")
    return model.eval()


def save_checkpoint(model: RoleAwareDrafter, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        checkpoint = model.checkpoint()
        state = checkpoint["model_state"]
        for name, value in state.items():
            state[name] = value.detach().cpu()
        torch.save(checkpoint, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--positions", type=Path, help="Legacy STRATZ label cache (defaults inside --data-dir)")
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=960)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--before-match-id", type=int)
    parser.add_argument("--pub-before-match-id", type=int,
                        help="Optional earlier pub cutoff, such as the first tournament match ID")
    parser.add_argument("--refresh-forecast", action="store_true",
                        help="Refit the win heads in the existing checkpoint")
    args = parser.parse_args()
    if args.updates <= 0 or args.batch_size <= 0:
        parser.error("--updates and --batch-size must be positive")
    if args.pub_before_match_id is not None and args.pub_before_match_id < 1:
        parser.error("--pub-before-match-id must be positive")
    device = torch.device(args.device)
    if args.refresh_forecast:
        pro_overrides, pub_overrides, excluded = load_patch_audit(args.data_dir)
        heroes, x, y, patch, match_ids, roster = load_training_drafts(
            args.data_dir, args.before_match_id, patch_overrides=pro_overrides, excluded_ids=excluded)
        checkpoint = torch.load(args.output, weights_only=True, map_location=device)
        model = RoleAwareDrafter.from_checkpoint(checkpoint, heroes, device)
        fit_win_heads(model, args.data_dir, teams_from_drafts(x.to(device)), y.to(device), patch.to(device),
                      match_ids, roster, args.before_match_id, pub_overrides,
                      pub_before_match_id=args.pub_before_match_id)
    else:
        model = train_role_drafter(
            args.data_dir, args.positions or args.data_dir / "pro_positions.jsonl", device=device,
            updates=args.updates, batch_size=args.batch_size, seed=args.seed,
            before_match_id=args.before_match_id,
            pub_before_match_id=args.pub_before_match_id,
        )
    save_checkpoint(model, args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
