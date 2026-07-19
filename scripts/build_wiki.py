#!/usr/bin/env python3
"""
scripts/build_wiki.py
=======================
Manually trigger a wiki-memory rebuild -- see backend/knowledge/wiki_builder.py.

v1 is manual-trigger-only by design (see WikiSettings docstring in
backend/shared/config.py): no automatic rebuild-on-ingest hook yet.
Re-run this after ingesting new documents or refining the knowledge graph
to keep the wiki in sync.

Usage:
    uv run python scripts/build_wiki.py
    uv run python scripts/build_wiki.py --config config/settings.toml
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.knowledge.wiki_builder import WikiBuilder
from backend.shared.config import get_settings
from backend.shared.database import Database


async def build(config_path: str) -> None:
    settings = get_settings(config_path)

    if not settings.wiki.enabled:
        print("Wiki memory is disabled (wiki.enabled=false in settings) -- nothing to do.")
        return

    print(f"Connecting to {settings.database.sqlite_path} ...")
    async with Database(settings.database.sqlite_path) as db:
        print(f"Building wiki maintainer agent (model={settings.llm.model}) ...")
        builder = WikiBuilder.create(settings, db)

        print(f"Rebuilding wiki at {builder.wiki_dir} ...")
        print("(this runs the maintainer agent -- may take a while depending on corpus size)")
        summary = await builder.run()

    print(f"\nDone. {len(summary['pages'])} page(s) written to {summary['wiki_dir']}:")
    for page in summary["pages"]:
        print(f"  - {page}")
    if not summary["has_index"]:
        print("\nWARNING: the agent did not write index.md -- wiki_search will fall back to a "
              "slower filename scan. Check the logs (wiki_builder.missing_index) and consider "
              "re-running.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild PAEKA's wiki-memory layer")
    parser.add_argument("--config", default="config/settings.toml",
                        help="Path to settings.toml (default: config/settings.toml)")
    args = parser.parse_args()

    asyncio.run(build(args.config))


if __name__ == "__main__":
    main()
