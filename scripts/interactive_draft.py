#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
"""Interactive draft support with a role-aware policy and optional legacy MCTS.

Provides a terminal UI for following the 24-step draft and assigning positions.
The legacy MCTS path also accepts player comfort data.

Usage::

    python scripts/interactive_draft.py

    python scripts/interactive_draft.py --legacy-mcts \\
        --checkpoint_dir checkpoints \\
        --rgcn_path models/rgcn.pt \\
        --comfort_path data/player_comfort.pt \\
        --data_dir data \\
        --d_model 64 \\
        --num_heroes 127 \\
        --max_iterations 1000 \\
        --max_seconds 30

Run scripts/train_role_drafter.py to create the default checkpoint.
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Disable optimized Scaled Dot Product Attention (SDPA) backends (FlashAttention, Memory-Efficient)
# and force stable 'math_sdp' fallback. This prevents CUDA crashes (e.g. CUDA error: unknown error)
# on newer GPU architectures and virtualized environments like WSL2, with zero impact on small sequence lengths.
if torch.cuda.is_available():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

from dota2drafter.models.match_network import MatchNetwork
from dota2drafter.processor.hero_indexer import HeroIndexer
from dota2drafter.models.checkpoint import (
    attention_heads, inference_dimensions, model_weights, value_temperature,
)
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from dota2drafter.processor.draft_schedule import DRAFT_SCHEDULE, get_draft_schedule
from dota2drafter.models.role_drafter import CHECKPOINT_FORMAT, DEFAULT_CHECKPOINT, RoleAwareDrafter
from dota2drafter.models.role_drafter import teams_from_drafts
from dota2drafter.models.roster_forecast import roster_tensor

if TYPE_CHECKING:
    from dota2drafter.search.state import DraftMove

logger = logging.getLogger(__name__)
console = Console()
torch.set_float32_matmul_precision('high')


import os
from dota2drafter.config import load_config

def parse_args(config=None, args=None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Interactive role-aware draft decision support tool.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Directory with .pt match batches and hero_indexer.json (default: data)",
    )
    parser.add_argument(
        "--rgcn_path",
        type=str,
        default="models/rgcn.pt",
        help="Path to RGCN weights (default: models/rgcn.pt)",
    )
    parser.add_argument(
        "--comfort_path",
        type=str,
        default="data/player_comfort.pt",
        help="Path to player_comfort.pt (default: data/player_comfort.pt)",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Use best_model.pt from this legacy checkpoint directory",
    )
    parser.add_argument("--checkpoint_path", type=Path, help="Explicit checkpoint file")
    parser.add_argument("--legacy-mcts", action="store_true", help="Use a legacy MCTS checkpoint")
    parser.add_argument("--rank-by-value", action="store_true",
                        help="Rerank the top role-aware picks by one-ply win probability")
    parser.add_argument("--radiant_players", "--radiant-players",
                        help="Five comma-separated Radiant account IDs for the win forecast")
    parser.add_argument("--dire_players", "--dire-players",
                        help="Five comma-separated Dire account IDs for the win forecast")
    parser.add_argument(
        "--frozen_embeddings_path",
        type=str,
        default="models/skip_gram_dgi.pt",
        help="Path to frozen skip-gram/DGI embeddings (default: models/skip_gram_dgi.pt)",
    )
    
    d_model_default = config.model.d_model if config else 64
    nhead_default = config.model.nhead if config else None
    num_layers_default = config.model.num_layers_transformer if config else 2
    dim_feedforward_default = config.model.dim_feedforward if config else 128
    dropout_default = config.model.dropout if config else 0.1
    wilson_threshold_default = config.graph.wilson_threshold if config else 0.50
    gamma_default = config.graph.gamma if config else 0.80

    parser.add_argument("--d_model", type=int, default=d_model_default, help=f"Transformer d_model (default: {d_model_default})")
    parser.add_argument("--nhead", type=int, default=nhead_default, help=f"Number of attention heads (default: {nhead_default})")
    parser.add_argument(
        "--num_layers", type=int, default=num_layers_default, help=f"Number of transformer layers (default: {num_layers_default})"
    )
    parser.add_argument(
        "--dim_feedforward",
        type=int,
        default=dim_feedforward_default,
        help=f"Feedforward dimension (default: {dim_feedforward_default})",
    )
    parser.add_argument("--dropout", type=float, default=dropout_default, help=f"Dropout rate (default: {dropout_default})")
    parser.add_argument(
        "--num_heroes", type=int, default=127, help="Number of heroes (default: 127)"
    )
    parser.add_argument(
        "--max_iterations", type=int, default=1000, help="Max MCTS iterations (default: 1000)"
    )
    parser.add_argument(
        "--max_seconds", type=float, default=30.0, help="Max MCTS search time (default: 30)"
    )
    parser.add_argument("--first-pick-side", choices=("radiant", "dire"), default="dire")
    parser.add_argument(
        "--max_candidates", type=int, default=20, help="Max candidate moves to evaluate per MCTS node (default: 20)"
    )
    parser.add_argument(
        "--top_n", type=int, default=5, help="Number of recommendations to show (default: 5)"
    )
    parser.add_argument(
        "--c_puct", type=float, default=1.414,
        help="PUCT exploration constant (default: 1.414)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="MCTS batch size for batched leaf evaluation (default: 64)",
    )
    parser.add_argument(
        "--num_search_threads", type=int, default=4,
        help="MCTS parallel search threads (default: 4)",
    )
    parser.add_argument(
        "--device", type=str, default=None, help='Device: "cpu" or "cuda" (auto-detect if None)'
    )
    parser.add_argument(
        "--hero_mapping",
        type=str,
        default="hero_mapping.json",
        help="Path to hero name mapping JSON (default: hero_mapping.json)",
    )
    parser.add_argument(
        "--wilson_threshold",
        type=float,
        default=wilson_threshold_default,
        help=f"Wilson Score threshold for pruning edges (default: {wilson_threshold_default})",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=gamma_default,
        help=f"Decay factor per major patch (default: {gamma_default})",
    )
    return parser.parse_args(args)


def load_hero_indexer(data_dir: str) -> HeroIndexer:
    """Load HeroIndexer from data/hero_indexer.json."""
    indexer_path = Path(data_dir) / "hero_indexer.json"
    if not indexer_path.exists():
        raise FileNotFoundError(f"Hero indexer not found at: {indexer_path}")
    import json
    with open(indexer_path) as f:
        hero_data = json.load(f)
    heroes = [{"id": int(api_id), "playable": True} for api_id in hero_data.keys()]
    indexer = HeroIndexer()
    indexer.build_mapping(heroes)
    return indexer


def load_hero_names(path: str, indexer: HeroIndexer) -> dict[int, str]:
    """Load hero name mapping from JSON file and map to contiguous hero indices.

    Args:
        path: Path to hero_mapping.json.
        indexer: The HeroIndexer mapping API ID to contiguous index.

    Returns:
        Dict mapping contiguous hero index to hero name.
    """
    import json

    mapping_path = Path(path)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Hero mapping file not found at: {mapping_path}")

    with open(mapping_path) as f:
        raw = json.load(f)

    hero_names: dict[int, str] = {}
    for api_id_str, name in raw.items():
        api_id = int(api_id_str)
        idx = indexer.map_hero_id(api_id)
        if idx is not None:
            hero_names[idx] = name

    return hero_names


def load_h_gnn(
    rgcn_path: Path,
    frozen_embeddings_path: Path,
    max_hero_idx: int,
    d_model: int,
    data_dir: Path,
    wilson_threshold: float = 0.50,
    gamma: float = 0.80,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Load RGCN embeddings, dynamically extracting them if a state_dict is provided."""
    h_gnn_loaded = torch.load(rgcn_path, weights_only=True, map_location=device)
    if isinstance(h_gnn_loaded, dict) and any(k.startswith("rgcn_layers.") for k in h_gnn_loaded):
        from dota2drafter.embeddings.data_extractor import DataExtractor
        from dota2drafter.embeddings.rgcn import HeroRGCN

        frozen_weights = torch.load(frozen_embeddings_path, weights_only=True, map_location=device)

        rgcn_model = HeroRGCN.load(
            path=rgcn_path,
            frozen_embeddings=frozen_weights,
            d_model=d_model,
        )

        extractor = DataExtractor(num_heroes=max_hero_idx)
        batches = extractor.load_batches(data_dir, training_only=True)
        hero_graph = extractor.build_pruned_hero_graph(
            batches,
            wilson_threshold=wilson_threshold,
            gamma=gamma,
        )

        h_gnn = rgcn_model.get_embeddings(hero_graph, device=torch.device(device))
        console.print(f"[bold green]Extracted raw H_GNN embeddings of shape {tuple(h_gnn.shape)} from loaded model state_dict.[/bold green]")
        return h_gnn
    return h_gnn_loaded


def build_comfort_tensor(
    comfort_map: dict[int, torch.Tensor],
    player_account_ids: list[int],
    player_input_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a (10, C) comfort tensor from player account IDs.

    Args:
        comfort_map: Dict mapping account_id to comfort vector.
        player_account_ids: List of 10 account IDs (5 Radiant + 5 Dire).
        player_input_dim: Dimension of comfort vectors.
        device: PyTorch device.

    Returns:
        Tensor of shape (10, player_input_dim).
    """
    rows: list[torch.Tensor] = []
    for account_id in player_account_ids:
        if account_id in comfort_map:
            rows.append(comfort_map[account_id])
        else:
            anon = torch.zeros(player_input_dim, dtype=torch.float32)
            anon[player_input_dim // 2 :] = 0.5
            rows.append(anon)
    return torch.stack(rows).to(device)


def display_recommendations(
    recommendations: list[tuple],
    step: int,
    hero_names: dict[int, str],
    top_n: int,
    *,
    schedule=DRAFT_SCHEDULE,
) -> None:
    """Display MCTS recommendations as a rich table.

    Args:
        recommendations: List of (move, visit_count, win_prob) tuples.
        step: Current draft step.
        hero_names: Mapping from hero index to name.
        top_n: Number of recommendations to show.
    """
    schedule_action, schedule_team = schedule[step]
    team_name = "Radiant" if schedule_team == 0 else "Dire"
    action_word = "pick" if schedule_action == "pick" else "ban"

    console.print()
    console.print(Panel(
        f"[bold]Step {step + 1}: {team_name} {action_word}[/bold]",
        title="[bold blue]MCTS Recommendations[/bold blue]",
        border_style="blue",
    ))

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Rank", style="cyan", width=6)
    table.add_column("Hero", style="green", width=20)
    table.add_column("Action", width=8)
    table.add_column("Win Prob", style="yellow", width=10)
    table.add_column("Prior", style="yellow", width=10)
    table.add_column("Visits", style="cyan", width=8)

    for rank, rec in enumerate(recommendations[:top_n], 1):
        move = rec.move
        visit_count = rec.visit_count
        win_prob = rec.win_probability
        prior_prob = rec.prior_probability
        hero_name = hero_names.get(move.hero_id, f"Hero {move.hero_id}")
        action_word = "Pick" if move.is_pick else "Ban"
        table.add_row(
            str(rank),
            hero_name,
            action_word,
            f"{win_prob:.3f}" if win_prob is not None else "—",
            f"{prior_prob:.3f}",
            str(visit_count),
        )

    console.print(table)


def display_principal_variation(variation: list[DraftMove], hero_names: dict[int, str]) -> None:
    """Display the principal variation (expected draft plan).

    Args:
        variation: List of DraftMove objects.
        hero_names: Mapping from hero index to name.
    """
    if not variation:
        return

    console.print()
    console.print(Panel(
        "[bold]Expected Draft Plan (Principal Variation)[/bold]",
        title="[bold green]MCTS Principal Variation[/bold green]",
        border_style="green",
    ))

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Step", style="cyan", width=6)
    table.add_column("Team", width=10)
    table.add_column("Action", width=8)
    table.add_column("Hero", style="green", width=20)

    for move in variation:
        team_name = "Radiant" if move.team == 0 else "Dire"
        action_word = "Pick" if move.is_pick else "Ban"
        hero_name = hero_names.get(move.hero_id, f"Hero {move.hero_id}")
        table.add_row(
            str(move.step_index + 1),
            team_name,
            action_word,
            hero_name,
        )

    console.print(table)


def get_user_move(step, hero_names, *, schedule=DRAFT_SCHEDULE, allowed_heroes=None,
                  return_hero_id=False):
    """Prompt the user to input their draft action by entering a hero name.

    Args:
        step: Current draft step.
        hero_names: Mapping from contiguous hero index to name.

    Returns:
        The selected hero ID or a legacy DraftMove.
    """
    schedule_action, schedule_team = schedule[step]
    team_name = "Radiant" if schedule_team == 0 else "Dire"
    action_word = "pick" if schedule_action == "pick" else "ban"

    # Invert hero_names for case-insensitive lookup
    name_to_idx = {name.lower().strip(): idx for idx, name in hero_names.items()}

    while True:
        console.print()
        hero_input = console.input(
            f"[bold]Step {step + 1} - {team_name} {action_word}[/bold] "
            f"Enter hero name: "
        ).strip()

        if hero_input.lower() in ("q", "quit", "exit"):
            console.print("[bold yellow]Exiting draft...[/bold yellow]")
            sys.exit(0)

        if not hero_input:
            console.print("[bold red]Input cannot be empty. Please enter a hero name.[/bold red]")
            continue

        if hero_input.lower() == "skip":
            console.print("[bold red]Draft moves cannot be skipped in Captains Mode. Please enter a hero name.[/bold red]")
            continue

        # Try exact case-insensitive match
        match_idx = name_to_idx.get(hero_input.lower())

        # If not exact match, try partial match (e.g. "anti" matches "Anti-Mage")
        if match_idx is None:
            matches = [
                (idx, name) for idx, name in hero_names.items()
                if hero_input.lower() in name.lower()
            ]
            if len(matches) == 1:
                match_idx = matches[0][0]
                console.print(f"[dim]Auto-resolved to: {matches[0][1]}[/dim]")
            elif len(matches) > 1:
                console.print(f"[bold yellow]Multiple matches found:[/bold yellow] {', '.join(name for _, name in matches)}")
                console.print("Please be more specific.")
                continue

        if match_idx is not None:
            if allowed_heroes is not None and match_idx not in allowed_heroes:
                console.print("[bold red]That hero is unavailable. Choose another hero.[/bold red]")
                continue
            if return_hero_id:
                return match_idx
            from dota2drafter.search.state import DraftMove

            return DraftMove(
                hero_id=match_idx,
                is_pick=(schedule_action == "pick"),
                team=schedule_team,
                step_index=step,
            )

        console.print(f"[bold red]Hero '{hero_input}' not found. Please try again.[/bold red]")


@torch.no_grad()
def run_role_draft(model: RoleAwareDrafter, hero_names, args, device) -> None:
    schedule = get_draft_schedule(0 if args.first_pick_side == "radiant" else 1)
    side = console.input("Your team ([bold]1[/bold] Radiant / [bold]2[/bold] Dire): ").strip()
    while side not in ("1", "2"):
        if side.lower() in {"q", "quit", "exit"}:
            return
        side = console.input("Enter 1 for Radiant or 2 for Dire: ").strip()
    active = int(side) - 1
    draft = torch.tensor([[(kind == "pick"), team, -1, i]
                          for i, (kind, team) in enumerate(schedule)],
                         dtype=torch.float32, device=device).unsqueeze(0)
    rosters = roster_tensor(
        [int(p) for p in args.radiant_players.split(",")] if args.radiant_players else None,
        [int(p) for p in args.dire_players.split(",")] if args.dire_players else None,
        device,
    )
    if rosters is not None:
        forecast = model.roster_forecast
        if forecast is not None and forecast.gap(rosters)[1].item():
            prob = model.forecast(teams_from_drafts(draft), rosters).item()
            console.print(f"Pre-draft forecast · Radiant {prob:.2%} · Dire {1 - prob:.2%}")
        else:
            console.print("Using the hero-only win forecast for these rosters.")
    available = set(range(1, model.hero_count + 1))
    hero_names = {i: hero_names.get(i, f"Hero {i}") for i in sorted(available)}
    for step, (kind, team) in enumerate(schedule):
        hero = None
        if team == active:
            turn = torch.tensor([step], device=device)
            scores = model.policy_logits(draft, turn)[0]
            cap = max(args.max_candidates, args.top_n) if args.rank_by_value else args.top_n
            cap = min(cap, int(scores.isfinite().sum()))
            candidates = scores.topk(cap).indices
            probabilities = scores.softmax(0)
            if kind == "pick":
                branches = draft.repeat(len(candidates), 1, 1)
                branches[:, step, 2] = candidates
                estimates = model.forecast(teams_from_drafts(branches), rosters)
                if active == 1:
                    estimates = 1 - estimates
                if args.rank_by_value:
                    values = model.predict_proba(branches)
                    if active == 1:
                        values = 1 - values
                    order = values.argsort(descending=True, stable=True)
                    candidates, estimates = candidates[order], estimates[order]
            table = Table(title=f"Step {step + 1}: role-aware {kind} recommendations")
            table.add_column("Hero")
            table.add_column("Policy", justify="right")
            if kind == "pick":
                table.add_column("Win estimate after pick", justify="right")
            for rank, index in enumerate(candidates[:args.top_n].tolist()):
                cells = [hero_names[index], f"{probabilities[index]:.1%}"]
                if kind == "pick":
                    cells.append(f"{estimates[rank]:.1%}")
                table.add_row(*cells)
            console.print(table)
            if len(candidates) and console.input("Accept top recommendation? [y/n]: ").strip().lower() == "y":
                hero = int(candidates[0])
        if hero is None:
            hero = get_user_move(step, hero_names, schedule=schedule, allowed_heroes=available,
                                 return_hero_id=True)
        draft[0, step, 2] = hero
        available.remove(hero)
    ranked_teams = torch.stack([
        draft[0, (draft[0, :, 0] == 1) & (draft[0, :, 1] == team), 2].long()
        for team in (0, 1)
    ])
    assignments, credible = model.positions(ranked_teams)
    table = Table(title="Final role assignments")
    table.add_column("Position")
    table.add_column("Radiant")
    table.add_column("Dire")
    slots = [{slot: hero_names[hero] for slot, hero in zip(position, heroes, strict=True)}
             for position, heroes in zip(assignments.tolist(), ranked_teams.tolist(), strict=True)]
    for position in range(1, 6):
        table.add_row(str(position), slots[0][position], slots[1][position])
    console.print(table)
    for team, valid in zip(("Radiant", "Dire"), credible.tolist(), strict=True):
        if not valid:
            console.print(f"[yellow]{team} has no fully supported position assignment.[/yellow]")
    prob = model.forecast(ranked_teams.unsqueeze(0), rosters).item()
    console.print(f"Radiant win probability {prob:.2%} · Dire win probability {1 - prob:.2%}")


def main() -> None:
    """Run the interactive draft tool."""
    # Pre-parse --config to load dynamic defaults
    config_path = "config.yaml"
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            config_path = sys.argv[i + 1]
            break
            
    config = None
    if os.path.exists(config_path):
        try:
            config = load_config(config_path)
        except Exception as e:
            logger.warning(f"Could not load config from {config_path}: {e}")

    args = parse_args(config)

    # Setup device
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    console.print(f"[bold blue]Using device: {device}[/bold blue]")

    # Load checkpoint
    legacy = args.legacy_mcts or args.checkpoint_dir is not None
    best_checkpoint = args.checkpoint_path or (
        Path(args.checkpoint_dir or "checkpoints") / "best_model.pt" if legacy
        else DEFAULT_CHECKPOINT
    )
    if not best_checkpoint.exists():
        console.print(f"[bold red]Error:[/bold red] Best checkpoint not found: {best_checkpoint}")
        console.print("Train first with scripts/train_role_drafter.py or supply a checkpoint.")
        sys.exit(1)

    checkpoint = torch.load(best_checkpoint, weights_only=True, map_location=device)
    if checkpoint.get("format") == CHECKPOINT_FORMAT:
        if args.top_n < 1 or args.max_candidates < 1:
            raise ValueError("Recommendation limits must be positive")
        indexer = load_hero_indexer(args.data_dir)
        model = RoleAwareDrafter.from_checkpoint(checkpoint, sorted(indexer.get_mapping()), device)
        run_role_draft(model, load_hero_names(args.hero_mapping, indexer), args, device)
        return

    from dota2drafter.search.mcts_agent import Dota2DraftAgent

    comfort_path = Path(args.comfort_path)
    if not comfort_path.exists():
        console.print(f"[bold red]Error:[/bold red] Comfort map not found: {comfort_path}")
        sys.exit(1)

    state_dict = model_weights(checkpoint)
    h_gnn = state_dict.get("match_network.h_gnn")
    if h_gnn is None:
        h_gnn = load_h_gnn(
            Path(args.rgcn_path), Path(args.frozen_embeddings_path), args.num_heroes,
            args.d_model, Path(args.data_dir), wilson_threshold=args.wilson_threshold,
            gamma=args.gamma, device=device,
        )

    console.print("[bold blue]Loading comfort map...[/bold blue]")
    player_comfort_map = torch.load(args.comfort_path, weights_only=True)

    console.print("[bold blue]Loading hero indexer...[/bold blue]")
    hero_indexer = load_hero_indexer(args.data_dir)
    if len(player_comfort_map) > 0:
        first_tensor = next(iter(player_comfort_map.values()))
        player_input_dim = first_tensor.size(0)
    else:
        player_input_dim = (hero_indexer.get_contiguous_count() if hero_indexer.get_contiguous_count() > 0 else args.num_heroes) * 2

    # Build model
    console.print("[bold blue]Loading model...[/bold blue]")
    dimensions = dict(
        d_model=args.d_model,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        num_heroes=args.num_heroes,
        player_input_dim=player_input_dim,
    )
    dimensions.update(inference_dimensions(state_dict))
    player_input_dim = dimensions["player_input_dim"]
    model = MatchNetwork(
        **dimensions,
        nhead=attention_heads(checkpoint, args.nhead),
        dropout=args.dropout,
        h_gnn=h_gnn,
    ).to(device)

    # Load checkpoint into model
    model.load_state_dict(state_dict)
    model.match_network.temperature = value_temperature(checkpoint)
    model.eval()

    # Load hero names
    hero_names = load_hero_names(args.hero_mapping, hero_indexer)

    # Team selection
    console.print()
    console.print(Panel(
        "[bold]Interactive MCTS Draft Support[/bold]\n\n"
        "This tool provides MCTS-based draft recommendations.\n"
        "You will be prompted at each step to either input your\n"
        "action or let the MCTS engine recommend one.\n",
        title="[bold cyan]Dota 2 Draft Assistant[/bold cyan]",
        border_style="cyan",
    ))

    console.print("Select your team:")
    console.print("  [bold]1[/bold] - Radiant (team 0)")
    console.print("  [bold]2[/bold] - Dire (team 1)")
    team_input = console.input("Enter team number (1 or 2): ").strip()
    active_team = 0 if team_input == "1" else 1
    team_name = "Radiant" if active_team == 0 else "Dire"
    console.print(f"[bold green]Active team: {team_name}[/bold green]")

    # Build comfort tensor from user input
    console.print()
    console.print("[bold]Player Account IDs[/bold]")
    console.print("Enter 10 account IDs (5 Radiant + 5 Dire), comma-separated:")
    console.print("  Format: r1,r2,r3,r4,r5,d1,d2,d3,d4,d5")
    console.print("  (Use 0 for unknown players to use default comfort vectors)")

    account_input = console.input("Account IDs: ").strip()
    account_ids = [int(x.strip()) for x in account_input.split(",") if x.strip()]

    # Pad to 10 if needed
    while len(account_ids) < 10:
        account_ids.append(0)

    comfort_tensor = build_comfort_tensor(
        player_comfort_map,
        account_ids[:10],
        player_input_dim,
        device,
    )

    # Set global pymcts threads to match agent
    import pymcts
    pymcts.set_rollout_threads(args.num_search_threads)
    
    patch_tensor = torch.tensor([LATEST_PATCH_ID], dtype=torch.long, device=device)
    
    # Wrap model to automatically inject the patch_tensor
    class PatchWrappedModel(torch.nn.Module):
        def __init__(self, m, p):
            super().__init__()
            self.model = m
            self.p = p
        def predict_proba(self, x_draft, player_comfort):
            expanded_patch = self.p.expand(x_draft.size(0))
            return self.model.predict_proba(x_draft, player_comfort, patch_ids=expanded_patch)
        @property
        def value_temperature(self):
            return self.model.value_temperature
        def forward(self, x_draft, player_comfort, *args, **kwargs):
            expanded_patch = self.p.expand(x_draft.size(0))
            return self.model(x_draft, player_comfort, patch_ids=expanded_patch, *args, **kwargs)
        def fuse_embeddings_for_inference(self):
            """Forward embedding fusion to underlying MatchNetwork for MCTS acceleration."""
            if hasattr(self.model, "fuse_embeddings_for_inference"):
                self.model.fuse_embeddings_for_inference()
            
    wrapped_model = PatchWrappedModel(model, patch_tensor)
    
    agent = Dota2DraftAgent(
        model=wrapped_model,
        comfort_matrix=comfort_tensor,
        active_team=active_team,
        max_iterations=args.max_iterations,
        max_seconds=args.max_seconds,
        c_puct=args.c_puct,
        batch_size=args.batch_size,
        num_search_threads=args.num_search_threads,
        top_n=args.top_n,
        hero_indexer=hero_indexer,
        max_candidates=args.max_candidates,
        first_pick_team=0 if args.first_pick_side == "radiant" else 1,
    )

    # Main draft loop
    console.print()
    console.print(Panel(
        f"[bold]Draft starting![/bold]\n"
        f"Team: {team_name} | "
        f"Iterations: {args.max_iterations} | "
        f"Time limit: {args.max_seconds}s",
        title="[bold yellow]Draft Session[/bold yellow]",
        border_style="yellow",
    ))

    schedule = agent.state.schedule
    total_steps = len(schedule)
    for step, (schedule_action, schedule_team) in enumerate(schedule):
        acting_team = "Radiant" if schedule_team == 0 else "Dire"
        console.print(f"\n[bold cyan]Step {step + 1}/{total_steps}[/bold cyan] "
                      f"[bold]{acting_team} {schedule_action}[/bold]")

        move = None
        if schedule_team == active_team:
            started = time.monotonic()
            root = agent.agent.tree.root
            previous_visits = root.visit_count
            recommendations = agent.search()
            if recommendations:
                elapsed = time.monotonic() - started
                iterations = root.visit_count - previous_visits
                console.print(f"[dim]Search completed in {elapsed:.1f}s ({iterations} iterations)[/dim]")
                display_recommendations(recommendations, step, hero_names, args.top_n,
                                        schedule=schedule)
                display_principal_variation(agent.get_principal_variation(), hero_names)
                choice = console.input("[bold]Accept top recommendation? [y/n]: [/bold]")
                if choice.strip().lower() == "y":
                    move = recommendations[0].move

        if move is None:
            legal_heroes = {candidate.hero_id for candidate in agent.state.actions_to_try()}
            move = get_user_move(step, hero_names, schedule=schedule, allowed_heroes=legal_heroes)

        agent.update_state(move)
        hero_name = hero_names.get(move.hero_id, f"Hero {move.hero_id}")
        action_past = "Picked" if move.is_pick else "Banned"
        console.print(f"[bold green]{acting_team} {action_past} {hero_name} (Step {step + 1})[/bold green]")

    # Final summary
    console.print()
    console.print(Panel(
        "[bold]Draft Complete![/bold]\n\n"
        "All picks and bans have been recorded.",
        title="[bold green]Session Complete[/bold green]",
        border_style="green",
    ))

    # Calculate and display final win probability
    if hasattr(agent, "state") and agent.state is not None:
        console.print()
        with console.status("[bold blue]Evaluating final draft win probability...[/bold blue]"):
            active_win_prob = agent.state.rollout()

        if active_team == 0:
            radiant_win_prob = active_win_prob
            dire_win_prob = 1.0 - active_win_prob
        else:
            radiant_win_prob = 1.0 - active_win_prob
            dire_win_prob = active_win_prob

        console.print(Panel(
            f"Active Team ([bold]{team_name}[/bold]) Win Probability: [bold green]{active_win_prob:.2%}[/bold green]\n"
            f"Radiant Win Probability: [bold cyan]{radiant_win_prob:.2%}[/bold cyan]\n"
            f"Dire Win Probability: [bold magenta]{dire_win_prob:.2%}[/bold magenta]",
            title="[bold gold3]Final Draft Win Probability[/bold gold3]",
            border_style="gold3",
        ))

    # Display final draft summary table
    if hasattr(agent, "state") and hasattr(agent.state, "actions") and agent.state.actions:
        console.print()
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Step", style="cyan", width=6)
        table.add_column("Team", width=10)
        table.add_column("Action", width=8)
        table.add_column("Hero", style="green", width=20)

        for move in agent.state.actions:
            team_name = "Radiant" if move.team == 0 else "Dire"
            action_word = "Pick" if move.is_pick else "Ban"
            hero_name = hero_names.get(move.hero_id, f"Hero {move.hero_id}")
            table.add_row(
                str(move.step_index + 1),
                team_name,
                action_word,
                hero_name,
            )

        console.print(Panel(table, title="[bold blue]Final Draft Summary[/bold blue]", border_style="blue"))


if __name__ == "__main__":
    main()
