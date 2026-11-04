#!/usr/bin/env python3
"""Build point-in-time and career player comfort mapping.

Processes draft matches (drafts_batch_*.pt) and high-MMR pub matches (games_batch_*.pt)
chronologically so that each draft match receives a point-in-time comfort tensor (10, C)
built strictly from matches played before it, eliminating temporal and validation data
leakage. High-MMR pub games are incorporated strictly for players seen in draft batches.
Also compiles the final career snapshot for live inference and scouting.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from rich.console import Console

logger = logging.getLogger(__name__)
console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build point-in-time player comfort mapping.")
    parser.add_argument(
        "--data_dir", type=str, default="data", help="Directory with match batches (drafts_batch_*.pt)"
    )
    parser.add_argument(
        "--pub_data_dir",
        type=str,
        default=None,
        help="Optional directory with high-MMR pub batches (games_batch_*.pt). If not set, checks data_dir.",
    )
    parser.add_argument(
        "--players_file",
        type=str,
        default="players.txt",
        help="Optional file with player account IDs to track (default: players.txt)",
    )
    parser.add_argument(
        "--output", type=str, default="data/player_comfort.pt", help="Output pt file"
    )
    return parser.parse_args()


def parse_seed_players(players_file: str | Path | None) -> list[int]:
    """Parse player account IDs from players.txt or dotabuff links."""
    if not players_file:
        return []
    path = Path(players_file)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    import re
    url_ids = [int(x) for x in re.findall(r"/players/(\d+)", text)]
    bare_ids = [int(x) for x in re.findall(r"^\s*(\d{6,10})\s*$", text, re.MULTILINE)]
    return list(dict.fromkeys(url_ids + bare_ids))


def load_vocab_size(data_dir: Path) -> int:
    import json
    indexer_path = data_dir / "hero_indexer.json"
    if not indexer_path.exists():
        console.print("[bold yellow]Warning:[/bold yellow] hero_indexer.json not found, defaulting to K=127")
        return 127
    with open(indexer_path, "r") as f:
        data = json.load(f)
    return max([int(v) for v in data.keys()])


def wilson_score(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.5
    p = wins / n
    denominator = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    spread = z * math.sqrt((p * (1 - p) / n) + z**2 / (4 * n**2))
    return (center - spread) / denominator


def get_match_sort_key(m: dict[str, Any]) -> tuple[int, int | str]:
    """Sort key for chronological ordering of matches."""
    patch_id = m.get("patch_id", 0)
    if hasattr(patch_id, "item"):
        patch_id = patch_id.item()
    elif isinstance(patch_id, torch.Tensor):
        patch_id = int(patch_id.item())
    patch_val = int(patch_id) if patch_id is not None else 0

    mid = m.get("match_id", "")
    try:
        return (patch_val, int(mid))
    except (ValueError, TypeError):
        return (patch_val, str(mid))


def compute_player_vector(
    account_id: int,
    vocab_size: int,
    hero_match_count: dict[tuple[int, int], int],
    hero_win_count: dict[tuple[int, int], int],
    player_totals: dict[int, int],
) -> torch.Tensor:
    """Compute (2 * vocab_size,) comfort vector for an account given current statistics."""
    vector = torch.zeros(vocab_size * 2, dtype=torch.float32)
    vector[vocab_size:] = 0.5  # default Wilson score

    total_games = player_totals.get(account_id, 0)
    if total_games > 0 and account_id != 0:
        for hero_idx in range(vocab_size):
            pair = (account_id, hero_idx)
            games = hero_match_count.get(pair, 0)
            if games > 0:
                wins = hero_win_count.get(pair, 0)
                vector[hero_idx] = games / total_games
                vector[vocab_size + hero_idx] = wilson_score(wins, games)

    return vector


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    pub_dir = Path(args.pub_data_dir) if args.pub_data_dir else data_dir

    draft_files = sorted(data_dir.glob("drafts_batch_*.pt"))
    if not draft_files:
        console.print(f"[bold red]Error:[/bold red] No drafts_batch_*.pt found in {data_dir}")
        sys.exit(1)

    vocab_size = load_vocab_size(data_dir)
    console.print(f"[bold blue]Building Point-in-Time Player Comfort map from {len(draft_files)} draft batches...[/bold blue]")
    console.print(f"[bold blue]Vocab size (heroes): {vocab_size}[/bold blue]")
    console.print(f"[bold blue]Player vector size: {vocab_size * 2} (Affinity + Wilson Score)[/bold blue]")

    # 1. Discover all unique players appearing in draft batches + seed players file
    draft_players: set[int] = set()
    seed_players: set[int] = set()
    if args.players_file:
        seed_players = set(parse_seed_players(args.players_file))
        if seed_players:
            console.print(f"  Loaded {len(seed_players)} seed players from {args.players_file}")

    all_draft_matches: list[dict[str, Any]] = []

    for batch_idx, batch_path in enumerate(draft_files):
        batch = torch.load(batch_path, weights_only=True)
        y = batch["y"]
        if y.dim() == 2:
            y = y.squeeze(-1)

        r_players = batch["radiant_players"]
        d_players = batch["dire_players"]
        r_heroes = batch["radiant_heroes"]
        d_heroes = batch["dire_heroes"]
        patch_ids = batch.get("patch_ids")
        match_ids = batch.get("match_ids")

        n_matches = len(y)
        for i in range(n_matches):
            if match_ids and i < len(match_ids):
                mid = str(match_ids[i])
            else:
                mid = f"draft_b{batch_idx}_m{i}"

            pid = patch_ids[i] if patch_ids is not None and i < len(patch_ids) else 0
            r_p = [int(p) for p in r_players[i]]
            d_p = [int(p) for p in d_players[i]]

            for p in r_p:
                if p != 0:
                    draft_players.add(p)
            for p in d_p:
                if p != 0:
                    draft_players.add(p)

            all_draft_matches.append(
                {
                    "match_id": mid,
                    "patch_id": pid,
                    "y": y[i].item() if hasattr(y[i], "item") else float(y[i]),
                    "radiant_players": r_p,
                    "dire_players": d_p,
                    "radiant_heroes": [int(h) for h in r_heroes[i]],
                    "dire_heroes": [int(h) for h in d_heroes[i]],
                    "is_draft": True,
                }
            )

    target_players = draft_players | seed_players
    console.print(
        f"  Tracking {len(target_players)} total players "
        f"({len(draft_players)} from drafts, {len(seed_players)} from seed file) "
        f"across {len(all_draft_matches)} pro draft matches."
    )

    # 2. Ingest high-MMR pub matches (games_batch_*.pt) strictly for players in target_players
    pub_files = sorted(pub_dir.glob("games_batch_*.pt"))
    all_pub_matches: list[dict[str, Any]] = []

    if pub_files:
        for batch_idx, batch_path in enumerate(pub_files):
            try:
                batch = torch.load(batch_path, weights_only=True)
            except Exception as e:
                logger.warning("Could not load pub batch %s: %s", batch_path.name, e)
                continue

            y = batch["y"]
            if y.dim() == 2:
                y = y.squeeze(-1)

            r_players = batch["radiant_players"]
            d_players = batch["dire_players"]
            r_heroes = batch["radiant_heroes"]
            d_heroes = batch["dire_heroes"]
            patch_ids = batch.get("patch_ids")
            match_ids = batch.get("match_ids")

            n_matches = len(y)
            for i in range(n_matches):
                r_p = [int(p) for p in r_players[i]]
                d_p = [int(p) for p in d_players[i]]

                # Check if this pub match contains any tracked player
                has_target = any(p in target_players for p in r_p if p != 0) or any(
                    p in target_players for p in d_p if p != 0
                )
                if not has_target:
                    continue

                if match_ids and i < len(match_ids):
                    mid = str(match_ids[i])
                else:
                    mid = f"pub_b{batch_idx}_m{i}"

                pid = patch_ids[i] if patch_ids is not None and i < len(patch_ids) else 0

                all_pub_matches.append(
                    {
                        "match_id": mid,
                        "patch_id": pid,
                        "y": y[i].item() if hasattr(y[i], "item") else float(y[i]),
                        "radiant_players": r_p,
                        "dire_players": d_p,
                        "radiant_heroes": [int(h) for h in r_heroes[i]],
                        "dire_heroes": [int(h) for h in d_heroes[i]],
                        "is_draft": False,
                    }
                )

        console.print(f"  Ingested {len(all_pub_matches)} high-MMR pub matches containing tracked players.")

    # 3. Combine and sort all matches chronologically: (patch_id, numeric_match_id)
    all_matches = all_draft_matches + all_pub_matches
    all_matches.sort(key=get_match_sort_key)
    console.print(f"  Merged and sorted {len(all_matches)} total matches chronologically for leakage-free point-in-time calculation.")

    # 4. Chronological simulation for point-in-time per-match comfort
    hero_match_count: dict[tuple[int, int], int] = defaultdict(int)
    hero_win_count: dict[tuple[int, int], int] = defaultdict(int)
    player_totals: dict[int, int] = defaultdict(int)

    match_comfort_map: dict[str, torch.Tensor] = {}

    for m in all_matches:
        mid = str(m["match_id"])

        # If this is a draft match, capture its point-in-time comfort snapshot before updating
        if m["is_draft"]:
            comfort_rows: list[torch.Tensor] = []
            all_players = m["radiant_players"] + m["dire_players"]
            for account_id in all_players:
                vec = compute_player_vector(
                    account_id=account_id,
                    vocab_size=vocab_size,
                    hero_match_count=hero_match_count,
                    hero_win_count=hero_win_count,
                    player_totals=player_totals,
                )
                comfort_rows.append(vec)

            match_comfort_map[mid] = torch.stack(comfort_rows)  # shape (10, vocab_size * 2)

        # Update running stats for TRACKED PLAYERS ONLY
        radiant_win = (m["y"] == 1.0)
        for p_acc, h_idx in zip(m["radiant_players"], m["radiant_heroes"]):
            if h_idx != -1 and p_acc in target_players:
                pair = (p_acc, h_idx - 1)
                hero_match_count[pair] += 1
                player_totals[p_acc] += 1
                if radiant_win:
                    hero_win_count[pair] += 1

        for p_acc, h_idx in zip(m["dire_players"], m["dire_heroes"]):
            if h_idx != -1 and p_acc in target_players:
                pair = (p_acc, h_idx - 1)
                hero_match_count[pair] += 1
                player_totals[p_acc] += 1
                if not radiant_win:
                    hero_win_count[pair] += 1

    # 5. Compile final career snapshot across all matches (for live inference)
    player_comfort_map: dict[int, torch.Tensor] = {}
    for account_id in target_players:
        if account_id == 0:
            continue
        player_comfort_map[account_id] = compute_player_vector(
            account_id=account_id,
            vocab_size=vocab_size,
            hero_match_count=hero_match_count,
            hero_win_count=hero_win_count,
            player_totals=player_totals,
        )

    # 6. Save unified comfort structure
    final_comfort_map: dict[int | str, Any] = {}
    final_comfort_map.update(player_comfort_map)
    final_comfort_map.update(match_comfort_map)
    final_comfort_map["player_comfort"] = player_comfort_map
    final_comfort_map["match_comfort"] = match_comfort_map

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_comfort_map, output_path)

    console.print(
        f"[bold green]Saved Hybrid player comfort map:[/bold green] "
        f"{len(player_comfort_map)} career players, {len(match_comfort_map)} point-in-time draft matches -> {output_path}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        console.print_exception(show_locals=True)
        sys.exit(1)
