"""Async STRATZ GraphQL API client for Dota 2 match data."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, cast

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from dota2drafter.config import StratzConfig

logger = logging.getLogger(__name__)

# GraphQL queries
LEAGUES_QUERY = """
    query Leagues($request: LeagueRequestType!) {
        leagues(request: $request) {
            id
            name
            displayName
            tier
            lastMatchDate
        }
    }
"""

MATCHES_BY_LEAGUE_QUERY = """
    query MatchesByLeague($leagueId: Int!, $request: LeagueMatchesRequestType!) {
        league(id: $leagueId) {
            matches(request: $request) {
                id
            }
        }
    }
"""

MATCH_DETAILS_QUERY = """
    query MatchDetails($matchId: Long!) {
        match(id: $matchId) {
            id
            didRadiantWin
            startDateTime
            gameMode
            gameVersionId
            league {
                id
                name
            }
            players {
                isRadiant
                steamAccountId
                heroId
                position
            }
            pickBans {
                isPick
                heroId
                order
                isRadiant
            }
        }
    }
"""

LEADERBOARD_PLAYERS_QUERY = """
    query LeaderboardPlayers($division: LeaderboardDivision!, $take: Long, $skip: Long) {
        leaderboard {
            season(request: { leaderBoardDivision: $division }) {
                playerCount
                players(take: $take, skip: $skip) {
                    steamAccountId
                    rank
                }
            }
        }
    }
"""

PLAYER_MATCHES_QUERY = """
    query PlayerMatches($id: Long!, $take: Int!) {
        player(steamAccountId: $id) {
            matches(request: { take: $take }) {
                id
                didRadiantWin
                startDateTime
                gameMode
                gameVersionId
                lobbyType
                bracket
                rank
                actualRank
                regionId
                players {
                    heroId
                    isRadiant
                    steamAccountId
                    position
                }
            }
        }
    }
"""

HEROES_QUERY = """
    query Heroes {
        constants {
            heroes {
                id
                name
                stats {
                    enabled
                }
            }
        }
    }
"""


class StratzClient:
    """Async GraphQL client for the STRATZ API."""

    def __init__(self, config: StratzConfig) -> None:
        self._config = config
        self._headers: dict[str, str] = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "STRATZ_API",
        }
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "StratzClient":
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    async def _ensure_session(self) -> None:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                headers=self._headers,
                timeout=aiohttp.ClientTimeout(total=30),
            )

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=1, max=30),
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        reraise=True,
    )
    async def _graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a GraphQL query with retry logic."""
        await self._ensure_session()
        assert self._session is not None

        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables

        base_url = self._config.base_url
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        elif base_url.endswith("/v1/"):
            base_url = base_url[:-4]
        url = f"{base_url.rstrip('/')}/graphql"

        async with self._session.post(url, json=payload) as resp:
            if resp.status == 429:
                logger.warning("Rate limited by STRATZ API, waiting...")
                await asyncio.sleep(self._config.retry_delay)
                raise aiohttp.ClientResponseError(
                    request_info=resp.request_info,
                    history=resp.history,
                    status=429,
                )
            if resp.status == 400:
                try:
                    data = await resp.json()
                    if "errors" in data:
                        errors = data["errors"]
                        logger.error("GraphQL 400 errors: %s", errors)
                        raise RuntimeError(f"GraphQL 400 errors: {errors}")
                except Exception as json_err:
                    if isinstance(json_err, RuntimeError):
                        raise
                    logger.error("Failed to parse 400 error body: %s", json_err)
            resp.raise_for_status()
            data = await resp.json()

        if "errors" in data:
            errors = data["errors"]
            logger.error("GraphQL errors: %s", errors)
            raise RuntimeError(f"GraphQL errors: {errors}")

        return data

    async def fetch_leagues(self, tiers: list[int], cutoff_date: str) -> list[dict[str, Any]]:
        """Fetch tier 1 and 2 leagues with matches on or after cutoff_date."""
        int_tier_to_stratz = {
            1: ["INTERNATIONAL", "MAJOR", "DPC_LEAGUE_FINALS", "DPC_LEAGUE"],
            2: ["PROFESSIONAL", "MINOR", "DPC_QUALIFIER", "DPC_LEAGUE_QUALIFIER"],
            3: ["AMATEUR"],
        }
        stratz_tier_to_int = {
            "INTERNATIONAL": 1,
            "MAJOR": 1,
            "DPC_LEAGUE_FINALS": 1,
            "DPC_LEAGUE": 1,
            "PROFESSIONAL": 2,
            "MINOR": 2,
            "DPC_QUALIFIER": 2,
            "DPC_LEAGUE_QUALIFIER": 2,
            "AMATEUR": 3,
            "UNSET": 0
        }
        
        stratz_tiers = []
        for t in tiers:
            stratz_tiers.extend(int_tier_to_stratz.get(t, []))
            
        request_params: dict[str, Any] = {"take": 1000}
        if stratz_tiers:
            request_params["tiers"] = stratz_tiers
            
        cutoff_timestamp = int(datetime.fromisoformat(cutoff_date).timestamp())
            
        data = await self._graphql(LEAGUES_QUERY, {"request": request_params})
        leagues_data = data.get("data", {}).get("leagues", [])
        
        mapped = []
        for league in leagues_data:
            t_str = league.get("tier", "UNSET")
            last_match = league.get("lastMatchDate")
            if last_match is None or last_match < cutoff_timestamp:
                continue
            mapped.append({
                "id": league.get("id"),
                "name": league.get("displayName") or league.get("name") or "",
                "tier": stratz_tier_to_int.get(t_str, 0),
            })
        return mapped

    async def fetch_matches_by_league(
        self, league_id: str, cutoff_date: str, limit: int = 1000
    ) -> list[dict[str, Any]]:
        """Fetch match IDs for a specific league with matches after cutoff_date."""
        league_id_int = int(league_id)
        cutoff_timestamp = int(datetime.fromisoformat(cutoff_date).timestamp())
        matches: dict[str, dict[str, Any]] = {}
        skip = 0
        while len(matches) < limit:
            take = min(limit - len(matches), 100)
            # Match discovery only needs match IDs. Requiring parsed matches here
            # silently drops league games whose replays STRATZ has not processed.
            request_params = {"take": take, "skip": skip, "startDateTime": cutoff_timestamp}
            data = await self._graphql(
                MATCHES_BY_LEAGUE_QUERY, {"leagueId": league_id_int, "request": request_params},
            )
            league_data = data.get("data", {}).get("league") or {}
            page = league_data.get("matches") or []
            before = len(matches)
            for match in page:
                if match.get("id") is not None:
                    matches.setdefault(str(match["id"]), match)
            if len(page) < take or len(matches) == before:
                break
            skip += len(page)
        return list(matches.values())[:limit]

    async def fetch_match_details(self, match_id: str) -> dict[str, Any] | None:
        """Fetch detailed match data including draft picks/bans."""
        match_id_long = int(match_id)
        data = await self._graphql(MATCH_DETAILS_QUERY, {"matchId": match_id_long})
        match_data = data.get("data", {}).get("match")
        if match_data is None:
            return None
            
        # Map back to legacy expected structure for compatibility
        mapped_picks_bans = []
        picks_bans = match_data.get("pickBans") or []
        orders = [pb.get("order") for pb in picks_bans]
        if all(isinstance(order, int) for order in orders) and len(set(orders)) == len(orders):
            picks_bans = sorted(picks_bans, key=lambda pb: pb["order"])
        for pb in picks_bans:
            mapped_picks_bans.append({
                "type": "pick" if pb.get("isPick") else "ban",
                "hero": {"id": pb.get("heroId")} if pb.get("heroId") is not None else None,
                "team": 0 if pb.get("isRadiant") else 1,
                "order": pb.get("order")
            })
            
        mapped_players = []
        for p in match_data.get("players", []) or []:
            mapped_players.append({
                "team": 1 if p.get("isRadiant") else 2,
                "isRadiant": p.get("isRadiant"),
                "accountid": p.get("steamAccountId"),
                "heroId": p.get("heroId"),
                "position": p.get("position"),
            })
            
        mapped_match = {
            "id": str(match_data.get("id", "")),
            "radiantWin": match_data.get("didRadiantWin"),
            "startDateTime": match_data.get("startDateTime"),
            "draft": {
                "picksBans": mapped_picks_bans
            },
            "players": mapped_players
        }
        
        # Add league details if present
        league = match_data.get("league")
        if league:
            mapped_match["league"] = league
            
        return mapped_match

    async def fetch_leaderboard_players(
        self, division: str = "AMERICAS", take: int = 100, skip: int = 0
    ) -> list[dict[str, Any]]:
        """Fetch top ranked players from a regional division leaderboard.

        Args:
            division: One of 'AMERICAS', 'SE_ASIA', 'EUROPE', 'CHINA'.
            take: Number of players to fetch.
            skip: Offset in leaderboard.

        Returns:
            List of player dicts containing steamAccountId and rank.
        """
        variables = {"division": division, "take": take, "skip": skip}
        data = await self._graphql(LEADERBOARD_PLAYERS_QUERY, variables)
        return data.get("data", {}).get("leaderboard", {}).get("season", {}).get("players") or []

    async def fetch_player_matches(
        self, steam_account_id: int, take: int = 100
    ) -> list[dict[str, Any]]:
        """Fetch recent matches for a player with full 10-player draft/team outcomes.

        Args:
            steam_account_id: Steam account ID (32-bit).
            take: Number of matches to fetch (up to 100).

        Returns:
            List of match dictionaries containing players, hero selections, and winner.
        """
        variables = {"id": steam_account_id, "take": take}
        data = await self._graphql(PLAYER_MATCHES_QUERY, variables)
        return data.get("data", {}).get("player", {}).get("matches") or []

    async def fetch_high_rank_pubs(self, skip: int = 0, take: int = 100) -> list[dict[str, Any]]:
        """Fetch recent Immortal bracket public matches with 10-player data.

        Seeds from the leaderboard divisions and fetches recent matches for top players.
        """
        divisions = ["AMERICAS", "EUROPE", "SE_ASIA", "CHINA"]
        all_matches: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for div in divisions:
            try:
                players = await self.fetch_leaderboard_players(division=div)
                for player in players:
                    account_id = player.get("steamAccountId")
                    if not account_id:
                        continue
                    matches = await self.fetch_player_matches(account_id, take=min(take, 50))
                    for m in matches:
                        mid = str(m.get("id", ""))
                        if mid and mid not in seen_ids:
                            seen_ids.add(mid)
                            # Assign patch_id based on timestamp
                            from dota2drafter.processor.patch_catalog import get_patch_id
                            m["patch_id"] = get_patch_id(m.get("startDateTime"))
                            all_matches.append(m)
                            if len(all_matches) >= take:
                                return all_matches
            except Exception as e:
                logger.warning("Error fetching leaderboard matches for division %s: %s", div, e)

        return all_matches

    async def fetch_heroes(self) -> list[dict[str, Any]]:
        """Fetch the current hero roster."""
        data = await self._graphql(HEROES_QUERY)
        heroes_data = data.get("data", {}).get("constants", {}).get("heroes", [])
        
        # Map fields to match what the HeroIndexer expects (including 'playable')
        mapped_heroes = []
        for hero in heroes_data:
            stats = hero.get("stats") or {}
            mapped_heroes.append({
                "id": hero.get("id"),
                "name": hero.get("name"),
                "playable": stats.get("enabled", False)
            })
        return mapped_heroes
