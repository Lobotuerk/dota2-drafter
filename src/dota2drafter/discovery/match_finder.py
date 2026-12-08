"""Match discovery engine - fetches match IDs from discovered leagues."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any

from dota2drafter.api.opendota_client import OpenDotaClient
from dota2drafter.api.stratz_client import StratzClient
from dota2drafter.config import ConcurrencyConfig
from dota2drafter.state import StateDatabase

logger = logging.getLogger(__name__)


class MatchFinder:
    """Collects match IDs from discovered leagues and registers them in the state DB."""

    def __init__(
        self,
        stratz_client: StratzClient,
        opendota_client: OpenDotaClient,
        state_db: StateDatabase,
        config: Any,
        concurrency: ConcurrencyConfig,
        batch_size: int = 1000,
    ) -> None:
        self._stratz = stratz_client
        self._opendota = opendota_client
        self._state_db = state_db
        self._config = config
        self._semaphore = asyncio.Semaphore(concurrency.max_connections_per_host)
        self._batch_size = batch_size
        self.inserted = 0

    async def find_matches_for_league(self, league_id: str) -> list[tuple[str, str]]:
        """Fetch match IDs for a single league using both Stratz and OpenDota."""
        match_ids: set[str] = set()
        stratz_count = 0
        opendota_count = 0
        succeeded = True
        
        # Try Stratz First
        try:
            # League discovery fans out across many approved leagues. Respect the
            # configured per-host concurrency so a large manifest does not burst
            # hundreds of simultaneous STRATZ requests and lose results to 429s.
            async with self._semaphore:
                st_matches = await self._stratz.fetch_matches_by_league(
                    league_id, self._config.cutoff_date
                )
            for m in st_matches:
                match_id = str(m.get("id", ""))
                if match_id:
                    match_ids.add(match_id)
                    stratz_count += 1
        except Exception as e:
            succeeded = False
            logger.warning("Failed to fetch matches for league %s from Stratz: %s", league_id, e)
            
        # Try OpenDota
        try:
            od_matches = await self._opendota.fetch_league_matches(int(league_id))
            cutoff_timestamp = int(datetime.fromisoformat(self._config.cutoff_date).timestamp())
            if not od_matches:
                for mid in await self._opendota.fetch_league_match_ids(int(league_id)):
                    details = await self._opendota.fetch_match(int(mid))
                    if details is None:
                        succeeded = False
                        continue
                    if details.get('start_time') and details['start_time'] >= cutoff_timestamp:
                        match_ids.add(str(mid))
                        opendota_count += 1
            for m in od_matches:
                start_time = m.get("start_time")
                if start_time and start_time >= cutoff_timestamp:
                    match_id = str(m.get("match_id", ""))
                    if match_id:
                        match_ids.add(match_id)
                        opendota_count += 1
        except Exception as e:
            succeeded = False
            logger.warning("Failed to fetch matches for league %s from OpenDota: %s", league_id, e)

        new_matches = [(match_id, "pending", league_id) for match_id in sorted(match_ids)]

        if new_matches:
            self.inserted += self._state_db.upsert_matches(new_matches) or 0
        if succeeded:
            self._state_db.record_discovery(str(league_id), self._config.cutoff_date, time.time())
        logger.info(
            "League %s match discovery: STRATZ=%d, OpenDota=%d, unique=%d",
            league_id, stratz_count, opendota_count, len(match_ids),
        )

        return new_matches

    async def find_all_matches(self, leagues: list[dict[str, Any]]) -> int:
        """Discover matches from all leagues concurrently."""
        tasks = [self.find_matches_for_league(league["id"]) for league in leagues]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        total = 0
        for result in results:
            if isinstance(result, Exception):
                logger.error("Failed to discover matches: %s", result)
            elif isinstance(result, list):
                total += len(result)

        logger.info("Total new matches registered: %d", total)
        logger.info("Discovered %d unique source IDs; inserted %d new matches", total, self.inserted)
        return self.inserted
