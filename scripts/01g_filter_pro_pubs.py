#!/usr/bin/env python3
"""Filter public matches to retain only games containing verified tournament pro players.

Inspects all tournament draft batches (drafts_batch_*.pt) to identify active
professional player account IDs. Then scans all public match batches (games_batch_*.pt)
and deletes/prunes matches that do not meet the minimum pro player threshold (default: >= 2).
The surviving pro-mimetic matches are cleanly re-chunked into uniform games_batch_*.pt files.

Usage::

    # Dry-run inspection (reports counts without modifying files)
    python scripts/01g_filter_pro_pubs.py --dry_run

    # Execute pruning and re-chunking (default: min 2 pro players)
    python scripts/01g_filter_pro_pubs.py

    # Filter with custom threshold or custom data directory
    python scripts/01g_filter_pro_pubs.py --min_pro_players 3 --data_dir data
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dota2drafter.config import OutputConfig, load_config
from dota2drafter.dataset.builder import DatasetBuilder
from dota2drafter.processor.tensor_transformer import ProcessedMatch

console = Console()


def load_tournament_pro_players(
    data_dir: Path,
    min_appearances: int = 20,
    target_patch: int | None = None,
) -> set[int]:
    """Extract verified core pro players with at least min_appearances in tournament drafts."""
    from collections import Counter
    pro_counts = Counter()
    draft_files = sorted(data_dir.glob("drafts_batch_*.pt"))

    for batch_file in draft_files:
        try:
            data = torch.load(batch_file, weights_only=False)
            patch_ids = data.get("patch_ids", [])
            radiant_players = data.get("radiant_players", [])
            dire_players = data.get("dire_players", [])

            for i in range(len(radiant_players)):
                if target_patch is not None and len(patch_ids) > i:
                    pid = patch_ids[i].item() if hasattr(patch_ids[i], "item") else patch_ids[i]
                    if pid != target_patch:
                        continue

                for p in radiant_players[i]:
                    val = p.item() if hasattr(p, "item") else p
                    if val > 0:
                        pro_counts[int(val)] += 1
                for p in dire_players[i]:
                    val = p.item() if hasattr(p, "item") else p
                    if val > 0:
                        pro_counts[int(val)] += 1
        except Exception as exc:
            console.print(f"[yellow]Warning: Could not read {batch_file.name}: {exc}[/yellow]")

    core_pros = {pid for pid, count in pro_counts.items() if count >= min_appearances}
    if not core_pros:
        core_pros = {pid for pid, count in pro_counts.items() if count >= 1}
    return core_pros


def _sample_from_batch(batch: dict[str, Any], idx: int) -> ProcessedMatch:
    """Reconstruct a ProcessedMatch object from a batch slice."""
    patch_ids = batch.get("patch_ids")
    positions = batch.get("positions")
    p_id = int(patch_ids[idx].item()) if patch_ids is not None else 22
    pos_tensor = positions[idx] if positions is not None else None

    return ProcessedMatch(
        x_tensor=batch["x"][idx],
        y_tensor=batch["y"][idx].reshape(1),
        match_id=str(batch["match_ids"][idx]),
        patch_id=p_id,
        positions=pos_tensor,
        radiant_players=batch["radiant_players"][idx],
        dire_players=batch["dire_players"][idx],
        radiant_heroes=batch["radiant_heroes"][idx],
        dire_heroes=batch["dire_heroes"][idx],
    )


def filter_pro_pubs(
    data_dir: Path,
    min_pro_players: int = 2,
    max_pro_players: int = 6,
    min_tournament_appearances: int = 20,
    min_patch: int | None = 21,
    chunk_size: int = 1000,
    dry_run: bool = False,
    target_patch: int | None = None,
) -> dict[str, int]:
    """Filter games_batch_*.pt to retain only matches with core pro players on modern patches."""
    console.rule("[bold blue]Filter Public Matches for Pro Players[/bold blue]")
    console.print(f"Data Directory: [cyan]{data_dir.resolve()}[/cyan]")
    console.print(f"Core Pro Range Required: [bold green]{min_pro_players}..{max_pro_players}[/bold green] pros / match")
    console.print(f"Min Tournament Appearances: [bold green]{min_tournament_appearances}[/bold green] drafts")
    if min_patch is not None:
        console.print(f"Min Patch ID Required: [bold green]{min_patch}[/bold green] (7.41e+ modern meta)")
    if dry_run:
        console.print("[bold yellow]Mode: DRY-RUN (no files will be deleted or modified)[/bold yellow]")

    # 1. Extract verified pro player IDs from tournament drafts
    pro_players = load_tournament_pro_players(
        data_dir,
        min_appearances=min_tournament_appearances,
        target_patch=target_patch,
    )
    if not pro_players:
        console.print("[bold red]Error: No pro players found in tournament drafts batches.[/bold red]")
        sys.exit(1)

    console.print(f"Identified [bold green]{len(pro_players):,}[/bold green] verified core pro player IDs.")

    # 2. Locate all pub match batch files
    game_files = sorted(data_dir.glob("games_batch_*.pt"))
    if not game_files:
        console.print("[yellow]No games_batch_*.pt files found to filter.[/yellow]")
        return {"total": 0, "retained": 0, "deleted": 0}

    console.print(f"Found [cyan]{len(game_files)}[/cyan] pub match batch files to inspect.")

    # 3. Scan batches and count / filter matches
    total_matches = 0
    retained_matches = 0
    deleted_matches = 0
    pro_count_distribution: dict[int, int] = {}

    staging_dir = data_dir / "_filtered_pubs_staging"
    dataset_builder = None
    if not dry_run:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        dataset_builder = DatasetBuilder(
            OutputConfig(directory=str(staging_dir), chunk_size=chunk_size),
            prefix="games_batch_",
        )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Processing pub matches...", total=len(game_files))

        for batch_file in game_files:
            try:
                batch = torch.load(batch_file, weights_only=False)
            except Exception as exc:
                console.print(f"[yellow]Warning: Could not read {batch_file.name}: {exc}[/yellow]")
                progress.update(task, advance=1)
                continue

            r_players = batch.get("radiant_players", [])
            d_players = batch.get("dire_players", [])
            patch_ids = batch.get("patch_ids", [])
            num_in_batch = len(batch["y"])
            total_matches += num_in_batch

            for i in range(num_in_batch):
                p_id = patch_ids[i].item() if hasattr(patch_ids[i], "item") else patch_ids[i]
                if min_patch is not None and p_id < min_patch:
                    deleted_matches += 1
                    continue
                if target_patch is not None and p_id != target_patch:
                    deleted_matches += 1
                    continue

                match_pids: set[int] = set()
                for p in r_players[i]:
                    val = p.item() if hasattr(p, "item") else p
                    if val > 0:
                        match_pids.add(int(val))
                for p in d_players[i]:
                    val = p.item() if hasattr(p, "item") else p
                    if val > 0:
                        match_pids.add(int(val))

                num_pros = len(match_pids & pro_players)
                pro_count_distribution[num_pros] = pro_count_distribution.get(num_pros, 0) + 1

                if min_pro_players <= num_pros <= max_pro_players:
                    retained_matches += 1
                    if not dry_run and dataset_builder is not None:
                        dataset_builder.add(_sample_from_batch(batch, i))
                else:
                    deleted_matches += 1

            progress.update(task, advance=1)

    if not dry_run and dataset_builder is not None:
        dataset_builder.flush()

    # 4. Display Distribution Table
    dist_table = Table(title="Pro Player Representation Distribution", header_style="bold magenta")
    dist_table.add_column("Pro Players in Match", justify="center")
    dist_table.add_column("Match Count", justify="right")
    dist_table.add_column("Percentage", justify="right")
    dist_table.add_column("Action", justify="center")

    for k in sorted(pro_count_distribution.keys()):
        count = pro_count_distribution[k]
        pct = (count / max(total_matches, 1)) * 100
        action = "[green]RETAIN[/green]" if k >= min_pro_players else "[red]DELETE[/red]"
        dist_table.add_row(f"{k} pros", f"{count:,}", f"{pct:.2f}%", action)

    console.print("\n")
    console.print(dist_table)

    # 5. Swap staging files if not dry-run
    new_batches_count = 0
    if not dry_run and dataset_builder is not None:
        new_batch_files = sorted(staging_dir.glob("games_batch_*.pt"))
        new_batches_count = len(new_batch_files)

        if retained_matches > 0 and new_batch_files:
            console.print(f"\n[bold yellow]Deleting {len(game_files)} old pub batch files...[/bold yellow]")
            for old_file in game_files:
                old_file.unlink()

            console.print(f"[bold green]Moving {new_batches_count} re-chunked pro-mimetic batch files to {data_dir}...[/bold green]")
            for new_file in new_batch_files:
                dest = data_dir / new_file.name
                shutil.move(str(new_file), str(dest))

            shutil.rmtree(staging_dir, ignore_errors=True)
        else:
            console.print("[bold red]No matches met criteria. Staging directory left intact.[/bold red]")

    # 6. Final Summary Table
    summary_table = Table(title="Filter Pro Pubs Summary", header_style="bold cyan")
    summary_table.add_column("Metric", style="bold")
    summary_table.add_column("Value", justify="right")

    summary_table.add_row("Total Pub Matches Inspected", f"{total_matches:,}")
    summary_table.add_row(f"Matches Retained (>= {min_pro_players} pros)", f"[bold green]{retained_matches:,}[/bold green] ({(retained_matches/max(total_matches,1))*100:.1f}%)")
    summary_table.add_row(f"Matches Deleted (< {min_pro_players} pros)", f"[bold red]{deleted_matches:,}[/bold red] ({(deleted_matches/max(total_matches,1))*100:.1f}%)")
    summary_table.add_row("Original Batch Files", f"{len(game_files)}")
    if not dry_run:
        summary_table.add_row("New Uniform Batch Files", f"{new_batches_count}")

    console.print("\n")
    console.print(summary_table)

    return {
        "total": total_matches,
        "retained": retained_matches,
        "deleted": deleted_matches,
        "new_batches": new_batches_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Directory containing batch files (default: output.directory from config)",
    )
    parser.add_argument(
        "--min_pro_players",
        type=int,
        default=2,
        help="Minimum number of core pro players required per pub match (default: 2)",
    )
    parser.add_argument(
        "--max_pro_players",
        type=int,
        default=6,
        help="Maximum number of core pro players allowed per pub match (default: 6, avoids narrow cheese stacks)",
    )
    parser.add_argument(
        "--min_tournament_appearances",
        type=int,
        default=20,
        help="Minimum tournament drafts played to count as a core pro (default: 20)",
    )
    parser.add_argument(
        "--min_patch",
        type=int,
        default=21,
        help="Minimum patch ID to keep (default: 21 for 7.41e+ modern meta)",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=None,
        help="Chunk size for new batch files (default: output.chunk_size from config)",
    )
    parser.add_argument(
        "--patch_id",
        type=int,
        default=None,
        help="Specific target patch ID to keep (optional)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Inspect match distribution and report counts without modifying or deleting files",
    )

    args = parser.parse_args()

    # Load config defaults
    config = None
    if Path(args.config).exists():
        try:
            config = load_config(args.config)
        except Exception:
            pass

    data_dir_str = args.data_dir or (config.output.directory if config else "data")
    chunk_size = args.chunk_size or (config.output.chunk_size if config else 1000)

    filter_pro_pubs(
        data_dir=Path(data_dir_str),
        min_pro_players=args.min_pro_players,
        max_pro_players=args.max_pro_players,
        min_tournament_appearances=args.min_tournament_appearances,
        min_patch=args.min_patch,
        chunk_size=chunk_size,
        dry_run=args.dry_run,
        target_patch=args.patch_id,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Process interrupted by user.[/bold yellow]")
        sys.exit(130)
