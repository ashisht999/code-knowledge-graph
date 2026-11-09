"""Command line: `ckg serve`, `ckg ingest`, `ckg distill`, `ckg archive`."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
from pathlib import Path

from . import graph, worker
from .config import Settings
from .db import DB
from .ingest import ingest_transcript
from .model import TranscriptMeta


async def _ingest(args, settings: Settings) -> None:
    db = DB(settings)
    await db.init_schema()
    try:
        for p in args.paths:
            path = Path(p)
            meta = TranscriptMeta(repo=args.repo, repo_root=args.repo_root, branch=args.branch,
                                  author=args.author, ended=True)
            result = await ingest_transcript(db, settings, path.stem, path.read_text(encoding="utf-8"), meta)
            print(json.dumps(result))
    finally:
        await db.close()


async def _distill(settings: Settings) -> None:
    db = DB(settings)
    await db.init_schema()
    try:
        # Don't wait for sessions to go quiet when asked explicitly.
        results = await worker.run_once(db, dataclasses.replace(settings, settle_minutes=0), include_waiting=True)
        print(json.dumps(results, indent=2) if results else "Nothing pending.")
    finally:
        await db.close()


async def _archive(args, settings: Settings) -> None:
    db = DB(settings)
    try:
        found = await graph.archive(db, months=args.months, dry_run=not args.apply)
        verb = "Archived" if args.apply else "Would archive"
        print(f"{verb} {len(found)} node(s)")
        for n in found:
            print(f"  {n['id']}  {n['kind']:<8} last seen {n['last_seen']}  {n['title'][:70]}")
    finally:
        await db.close()


def main() -> None:
    p = argparse.ArgumentParser(prog="ckg", description="Code knowledge graph")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="Run the API, MCP server, viewer and distill worker")
    ing = sub.add_parser("ingest", help="Import existing Claude Code transcripts (*.jsonl)")
    ing.add_argument("paths", nargs="+")
    ing.add_argument("--repo", required=True, help="Repo key, e.g. github.com/org/name")
    ing.add_argument("--repo-root", required=True, help="Absolute path the sessions ran in")
    ing.add_argument("--branch")
    ing.add_argument("--author")
    sub.add_parser("distill", help="Distill all pending sessions now")
    arc = sub.add_parser("archive", help="Archive knowledge nobody needs anymore (dry run unless --apply)")
    arc.add_argument("--months", type=float, default=6)
    arc.add_argument("--apply", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings()
    if args.cmd == "serve":
        from .main import run

        run()
    elif args.cmd == "ingest":
        asyncio.run(_ingest(args, settings))
    elif args.cmd == "distill":
        asyncio.run(_distill(settings))
    elif args.cmd == "archive":
        asyncio.run(_archive(args, settings))
