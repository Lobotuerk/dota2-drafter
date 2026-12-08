"""Serve the local Dota draft assistant and its model-backed API."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from secrets import token_urlsafe
import sys

from aiohttp import web
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from dota2drafter.processor.draft_schedule import get_draft_schedule
from dota2drafter.processor.patch_catalog import LATEST_PATCH_ID
from ui.engine import DraftEngine

PORTRAITS = "https://cdn.cloudflare.steamstatic.com/apps/dota2/images/dota_react/heroes"


def make_app(engine: DraftEngine, slugs: dict, patch: str) -> web.Application:
    worker = ThreadPoolExecutor(max_workers=1)
    analyses = {}
    static = HERE / "static"
    heroes = [{"id": hero, "name": engine.names[str(hero)],
               "image": f"{PORTRAITS}/{slugs[str(hero)]}.png" if str(hero) in slugs else None}
              for hero in engine.model.hero_api_ids]
    heroes.sort(key=lambda hero: hero["name"].casefold())
    config = {"patch": patch, "device": str(engine.device), "heroes": heroes,
              "schedules": [[{"action": action, "team": team} for action, team in get_draft_schedule(side)]
                            for side in (0, 1)]}

    async def home(_request):
        return web.FileResponse(static / "index.html")

    async def settings(_request):
        return web.json_response(config)

    async def close_worker(_app):
        yield
        await asyncio.to_thread(worker.shutdown, cancel_futures=True)

    async def start_analysis(request, *, reuse=False):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Expected a draft object")
        history, rosters = payload.get("history", []), payload.get("rosters", [[], []])
        if not isinstance(history, list) or not isinstance(rosters, list):
            raise ValueError("Draft history and rosters must be lists")
        continuation = payload.get("continuation")
        previous = analyses.pop(continuation, None) if reuse and isinstance(continuation, str) else None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(worker, engine.start, history, payload.get("first", 0), rosters, previous)

    async def evaluate(request):
        try:
            analysis = await start_analysis(request)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)
        result = await asyncio.get_running_loop().run_in_executor(worker, analysis.advance)
        return web.json_response(result)

    async def live(request):
        try:
            analysis = await start_analysis(request, reuse=True)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)
        loop = asyncio.get_running_loop()
        token = token_urlsafe(24)
        if not analysis.finished:
            analyses[token] = analysis
        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store",
                                               "X-Draft-Continuation": token})
        try:
            await response.prepare(request)
            while analysis.finished or token in analyses:
                result = await loop.run_in_executor(worker, analysis.advance)
                await response.write((json.dumps(result) + "\n").encode())
                if analysis.finished:
                    break
        except ConnectionResetError:
            pass
        finally:
            if token in analyses:
                # The old request can disconnect just before the next turn claims its tree.
                loop.call_later(10, analyses.pop, token, None)
        return response

    app = web.Application(client_max_size=8192)
    app.cleanup_ctx.append(close_worker)
    app.router.add_get("/", home)
    app.router.add_get("/api/config", settings)
    app.router.add_post("/api/analyze", evaluate)
    app.router.add_post("/api/analyze/live", live)
    app.router.add_static("/static/", static)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/role_drafter.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--iterations", type=int, default=128, help="Maximum visits per live update")
    parser.add_argument("--seconds", type=float, default=2.5, help="Search time limit per live update")
    parser.add_argument("--strategy", choices=("pikl", "endgame", "mcts"), default="pikl",
                        help="Draft strategy for live recommendations (default: pikl)")
    args = parser.parse_args()
    if min(args.iterations, args.seconds, args.port) <= 0 or args.port > 65535:
        parser.error("Iterations, time budget and port must be positive, with port at most 65535")
    torch.set_num_threads(2)
    hero_names = json.loads((ROOT / "data/hero_indexer.json").read_text(encoding="utf-8"))
    slugs = json.loads((HERE / "hero_slugs.json").read_text(encoding="utf-8"))
    patch_file = ROOT / "src/dota2drafter/processor/patch_dates.json"
    versions = {item["id"]: item["version"] for item in json.loads(patch_file.read_text(encoding="utf-8"))}
    engine = DraftEngine(args.checkpoint, hero_names, args.device, args.iterations, args.seconds,
                         strategy=args.strategy)
    if engine.device.type == "cuda":
        print("Warming up draft inference on CUDA…", flush=True)
        engine.analyze([], 0, [[], []])
    web.run_app(make_app(engine, slugs, versions[LATEST_PATCH_ID]), host="127.0.0.1", port=args.port,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
