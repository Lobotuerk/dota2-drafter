"""Entry points for the Dota 2 draft ingestion pipelines."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from rich.console import Console
from rich.logging import RichHandler

from dota2drafter.api.opendota_client import OpenDotaClient
from dota2drafter.api.stratz_client import StratzClient
from dota2drafter.config import PipelineConfig
from dota2drafter.dataset.builder import DatasetBuilder
from dota2drafter.discovery.league_manifest import (
    approved_entries,
    load_manifest,
    manifest_path,
)
from dota2drafter.discovery.league_mapper import LeagueMapper
from dota2drafter.discovery.match_finder import MatchFinder
from dota2drafter.processor.draft_validator import DraftValidator
from dota2drafter.processor.hero_indexer import HeroIndexer
from dota2drafter.processor.tensor_transformer import TensorTransformer
from dota2drafter.state import StateDatabase

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger = logging.getLogger(__name__)


async def _process_match(
    match_id: str,
    stratz_client: StratzClient,
    opendota_client: OpenDotaClient,
    transformer: TensorTransformer,
    state_db: StateDatabase,
    dataset_builder: DatasetBuilder,
) -> str:
    """Fetch and process a single match using STRATZ first, with OpenDota fallback."""
    try:
        stratz_data = await stratz_client.fetch_match_details(match_id)
        processed = transformer.transform(stratz_data, source="stratz") if stratz_data is not None else None
        opendota_data = None
        if processed is None:
            opendota_data = await opendota_client.fetch_match(int(match_id))
            if opendota_data is not None:
                processed = transformer.transform(opendota_data, source="opendota")
                if processed is not None and stratz_data and stratz_data.get("players"):
                    processed.positions = transformer.stratz_positions(processed.x_tensor, stratz_data["players"])

        if stratz_data is None and opendota_data is None:
            state_db.mark_failed(match_id, "No data from either STRATZ or OpenDota API")
            return "failed"

        if processed is None:
            state_db.mark_invalid(match_id)
            return "invalid"

    except Exception as e:
        import aiohttp

        # Check if the error is temporary (rate limit, timeout, server errors)
        is_temporary = False

        # Check for aiohttp.ClientResponseError
        if isinstance(e, aiohttp.ClientResponseError):
            if e.status in (429, 500, 502, 503, 504, 520):
                is_temporary = True

        # Check for connection or timeout errors
        elif isinstance(e, (aiohttp.ClientConnectorError, asyncio.TimeoutError)):
            is_temporary = True

        if is_temporary:
            logger.warning(
                "Temporary error processing match %s (will remain pending for next run): %s",
                match_id,
                e,
            )
            state_db.mark_temp_failed(match_id)
            return "failed"

        # For actual permanent code/schema or hard errors, mark as failed in DB
        state_db.mark_failed(match_id, str(e))
        return "failed"

    dataset_builder.add(processed)
    return "processed"


async def _build_hero_index(
    opendota_client: OpenDotaClient, stratz_client: StratzClient
) -> HeroIndexer:
    """Fetch the hero roster and build the indexer used by the transformer."""
    hero_indexer = HeroIndexer()

    console.print("\n[bold yellow]Step 1/1:[/bold yellow] Fetching hero roster...")
    heroes = []
    try:
        raw_heroes = await opendota_client.fetch_heroes()
        heroes = [
            {"id": h.get("id"), "name": h.get("name"), "playable": True}
            for h in raw_heroes
        ]
    except Exception as e:
        logger.warning("Failed to fetch heroes from OpenDota (%s). Trying STRATZ...", e)

    if not heroes:
        try:
            heroes = await stratz_client.fetch_heroes()
        except Exception as e:
            logger.error("Failed to fetch heroes from fallback STRATZ API: %s", e)
            raise RuntimeError(
                "Could not retrieve hero roster from either OpenDota or STRATZ APIs."
            ) from e

    hero_indexer.build_mapping(heroes)
    console.print(
        f"  [green]OK[/green] Hero mapping built: K={hero_indexer.get_contiguous_count()}"
    )
    return hero_indexer


async def run_discovery_pipeline(config: PipelineConfig) -> None:
    """Discover leagues and merge new entries into the reviewable manifest."""
    console.rule("[bold blue]Dota 2 Draft Discovery Pipeline[/bold blue]")

    stratz_client = StratzClient(config.stratz)
    opendota_client = OpenDotaClient(config.opendota)
    try:
        await _build_hero_index(opendota_client, stratz_client)

        # Step 2: League discovery
        console.print("\n[bold yellow]Step 2/2:[/bold yellow] Discovering leagues...")
        league_mapper = LeagueMapper(
            opendota_client, config, config.concurrency, stratz_client
        )
        discovered = await league_mapper.discover_leagues()
        console.print(f"  [green]OK[/green] Discovered {len(discovered)} leagues")

        # Merge newly discovered leagues into the human-reviewable manifest.
        manifest_file = manifest_path(config.output.directory)
        existing = load_manifest(manifest_file)
        entries = {str(entry["id"]): entry for entry in existing}
        added = refreshed = 0
        for league in discovered:
            key = str(league["id"])
            if key not in entries:
                entries[key] = {**league, "review": False}
                added += 1
                continue
            entry = entries[key]
            updated = entry.copy()
            for field, bound in (("start_date", min), ("end_date", max)):
                dates = [date for date in (entry.get(field), league.get(field)) if date]
                if dates:
                    updated[field] = bound(dates)
            if updated != entry:
                entries[key] = updated
                refreshed += 1

        if added or refreshed:
            _save_manifest(manifest_file, list(entries.values()))
            console.print(f"  Added {added} new leagues and refreshed {refreshed} in {manifest_file}")
        else:
            console.print("  No league changes to save")
    finally:
        await stratz_client.close()


async def run_match_gather_pipeline(config: PipelineConfig) -> None:
    """Gather matches for approved leagues and build the dataset batches."""
    console.rule("[bold blue]Dota 2 Draft Match Gather Pipeline[/bold blue]")

    stratz_client = StratzClient(config.stratz)
    opendota_client = OpenDotaClient(config.opendota)
    try:
        state_db = StateDatabase(config.state.database_path)
        state_db.reset_temp_failures()
        hero_indexer = await _build_hero_index(opendota_client, stratz_client)
        validator = DraftValidator()
        transformer = TensorTransformer(hero_indexer, validator)
        dataset_builder = DatasetBuilder(config.output, on_commit=state_db.mark_completed_batch)

        # Load only the leagues approved for inclusion.
        approved = approved_entries(
            load_manifest(manifest_path(config.output.directory))
        )

        if approved:
            # Register approved leagues so match references stay consistent in state.db
            for league in approved:
                state_db.insert_league(
                    str(league["id"]), league.get("name", ""), league.get("tier", 2)
                )

            # Step 2: Match discovery
            console.print("\n[bold yellow]Step 2/3:[/bold yellow] Discovering matches...")
            match_finder = MatchFinder(
                stratz_client, opendota_client, state_db, config, config.concurrency
            )
            total_new = await match_finder.find_all_matches(approved)
            console.print(f"  [green]OK[/green] Registered {total_new} new matches")
        else:
            console.print(
                "\n[bold yellow]No approved leagues in the manifest. Skipping match "
                "discovery and proceeding to process existing pending matches.[/bold yellow]"
            )

        # Step 3: Fetch, process, and save
        console.print("\n[bold yellow]Step 3/3:[/bold yellow] Processing matches...")
        try:
            total_processed, total_invalid, total_failed = await _process_pending_matches(
                stratz_client, opendota_client, state_db, transformer, dataset_builder, config
            )
        finally:
            dataset_builder.flush()
            state_db.reset_temp_failures()

        # Print summary
        console.print("\n[bold blue]Pipeline Complete![/bold blue]")
        stats = state_db.get_stats()
        console.print(f"  Completed:  {stats.get('completed', 0)}")
        console.print(f"  Invalid:    {stats.get('invalid', 0)}")
        console.print(f"  Failed:     {stats.get('failed', 0)}")
        console.print(f"  Pending:    {stats.get('pending', 0)}")
        console.print(f"  Processed in this run: {total_processed}")
        ds_stats = dataset_builder.get_stats()
        console.print(f"  Batches:    {ds_stats['batches_saved']}")
        console.print(f"  Output:     {ds_stats['output_dir']}")
    finally:
        await stratz_client.close()


async def _process_pending_matches(
    stratz_client: StratzClient,
    opendota_client: OpenDotaClient,
    state_db: StateDatabase,
    transformer: TensorTransformer,
    dataset_builder: DatasetBuilder,
    config: PipelineConfig,
) -> tuple[int, int, int]:
    """Process all pending matches in bounded batches and report tallies."""
    total_processed = 0
    total_invalid = 0
    total_failed = 0
    batch_size = config.concurrency.max_workers

    state_db.mark_completed_batch(dataset_builder.saved_match_results())

    while True:
        pending = state_db.get_pending_matches(limit=max(batch_size, config.output.chunk_size))
        if not pending:
            break

        for start in range(0, len(pending), batch_size):
            results = await asyncio.gather(*(
                _process_match(match_id, stratz_client, opendota_client, transformer,
                               state_db, dataset_builder)
                for match_id, _ in pending[start:start + batch_size]
            ))
            total_invalid += results.count("invalid")
            total_processed += results.count("processed")
            total_failed += results.count("failed")
        dataset_builder.flush()

        console.print(
            f"  Progress: {total_processed} processed, "
            f"{total_invalid} invalid, {total_failed} failed"
        )

    return total_processed, total_invalid, total_failed


def _save_manifest(path: Path, entries: list[dict]) -> None:
    """Replace the manifest after the new JSON has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    temporary = Path(handle.name)
    try:
        with handle as f:
            json.dump(entries, f, indent=2)
            f.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
