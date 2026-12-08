"""Cache STRATZ position labels for local matches without storing credentials."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np

from research_data import ROOT, load_matches, team_picks
from dota2drafter.processor.positions import position_assignments


def credential(path):
    if value := os.getenv("STRATZ_API_KEY"):
        return value
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("STRATZ_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("STRATZ_API_KEY is unavailable")


def fetch(ids, key):
    query = "{" + " ".join(
        f"m{match}:match(id:{match}){{id players{{heroId isRadiant position}}}}" for match in ids
    ) + "}"
    request = urllib.request.Request(
        "https://api.stratz.com/graphql", json.dumps({"query": query}).encode(),
        {"Authorization": f"Bearer {key}", "User-Agent": "STRATZ_API",
         "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                payload = json.load(response)
                data = payload.get("data") or {}
                errors = payload.get("errors") or []
                if errors or any(f"m{match}" not in data for match in ids):
                    message = errors[0].get("message", "GraphQL error") if errors else "missing match aliases"
                    raise ValueError(f"Incomplete STRATZ graph response: {message[:180]}")
                return data
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"STRATZ returned HTTP {error.code}") from None
            retry_after = error.headers.get("Retry-After")
            delay = 5 * (attempt + 1)
            if retry_after:
                try:
                    delay = int(retry_after)
                except ValueError:
                    try:
                        retry_at = parsedate_to_datetime(retry_after)
                        delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
                    except (TypeError, ValueError):
                        pass
            time.sleep(max(0, delay))
        except (TimeoutError, urllib.error.URLError):
            if attempt == 3:
                raise
            time.sleep(4 * (attempt + 1))


class PositionCoverage:
    def __init__(self, path, picks, indexer):
        self.picks, self.indexer = picks, indexer
        self.checked = {}
        self.counts = Counter({"not_fetched": len(picks)})
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        self.record(json.loads(line))

    @staticmethod
    def status(state):
        if state is None:
            return "not_fetched"
        radiant, dire, has_players = state
        if radiant and dire:
            return "both_teams"
        if radiant or dire:
            return "one_team"
        return "no_complete_team" if has_players else "no_players_returned"

    def record(self, row):
        match = int(row["id"])
        expected = self.picks.get(match)
        if expected is None:
            return False
        previous = self.checked.get(match)
        roles = position_assignments(row["players"], expected, self.indexer)
        current = (roles[0] is not None, roles[1] is not None, bool(row["players"]))
        if previous is not None:
            current = tuple(old or new for old, new in zip(previous, current, strict=True))
        if previous == current:
            return False
        self.counts[self.status(previous)] -= 1
        self.counts[self.status(current)] += 1
        self.checked[match] = current
        return True

    def report(self):
        return {name: self.counts[name] for name in
                ("both_teams", "one_team", "no_complete_team", "no_players_returned", "not_fetched")}


def run(args):
    pattern = "drafts_batch_*.pt" if args.source == "pro" else "games_batch_*.pt"
    x, _, ids, patch = load_matches(args.data_dir, pattern)
    hero_ids = sorted(map(int, json.loads((args.data_dir / "hero_indexer.json").read_text(encoding="utf-8"))))
    indexer = {hero: i + 1 for i, hero in enumerate(hero_ids)}
    picks = dict(zip(map(int, ids), team_picks(x, len(hero_ids)).tolist(), strict=True))
    keep = np.ones(len(ids), dtype=bool) if args.before_match_id is None else ids < args.before_match_id
    ids, patch = ids[keep], patch[keep]
    final = sorted(set(map(int, ids)))
    if args.limit and args.limit < len(final):
        if args.source == "pub":
            final = [final[i] for i in np.linspace(0, len(final) - 1, args.limit, dtype=int)]
        else:
            historical = sorted(int(match) for match in ids if int(match) < 9074459510)
            held = []
            for pid in (18, 19, 20, 21, 22):
                matches = sorted(int(match) for match in ids[patch == pid])
                count = int(0.4 * len(matches))
                if count:
                    held.extend(matches[-count:])
            priority = sorted(set(held) | set(historical[::4]))
            final = list(dict.fromkeys(priority + final))[:args.limit]
    coverage = PositionCoverage(args.output, {mid: picks[mid] for mid in final}, indexer)
    remaining = [mid for mid in final if mid not in coverage.checked or
                 (args.retry_incomplete and coverage.status(coverage.checked[mid]) != "both_teams")]
    print(f"{args.source} position coverage: {coverage.report()}", flush=True)
    if remaining and not args.audit:
        key = credential(ROOT / ".env")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as f:
            for start in range(0, len(remaining), args.batch):
                chunk = remaining[start:start + args.batch]
                data = fetch(chunk, key)
                rows = [data[f"m{match}"] or {"id": match, "players": []} for match in chunk]
                if any(int(row["id"]) != match for match, row in zip(chunk, rows, strict=True)):
                    raise ValueError("A STRATZ match response did not match the requested ID")
                updated = [row for row in rows if coverage.record(row)]
                f.write("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in updated))
                f.flush()
                if start % (10 * args.batch) == 0:
                    print(f"{args.source}: processed {start + len(chunk)}/{len(remaining)} requested matches; "
                          f"coverage {coverage.report()}", flush=True)
                time.sleep(0.55)
        print(f"{args.source} final position coverage: {coverage.report()}", flush=True)
    return int(args.require_complete and coverage.counts["both_teams"] != len(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--source", choices=("pro", "pub"), default="pro")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--before-match-id", type=int)
    parser.add_argument("--audit", action="store_true", help="Report position coverage without requesting data")
    parser.add_argument("--retry-incomplete", action="store_true", help="Request matches already cached with incomplete labels again")
    parser.add_argument("--require-complete", action="store_true", help="Return an error if any match lacks a complete two-team assignment")
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch and --limit must be positive")
    raise SystemExit(run(args))
