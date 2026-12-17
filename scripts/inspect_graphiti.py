"""Inspect or export a completed, isolated Graphiti knowledge graph."""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("graphiti_core.driver.neo4j_driver").setLevel(logging.CRITICAL)

from src.providers.graphiti_provider import GraphitiProvider


async def run(args):
    provider = GraphitiProvider.open_existing_run(args.run_id)
    try:
        await provider.initialize(existing=True)
        inspection = await provider.inspect()
        exported = provider.graph_export(inspection, entity=args.entity,
                                         relationship_type=args.relationship_type,
                                         temporal_status=args.temporal_status)
    finally:
        await provider.close()
    if args.export_json:
        destination = Path(args.export_json)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    print(json.dumps(exported["summary"] if args.summary or not args.export_json else
                     {"export": args.export_json, "displayed_counts": exported["displayed_counts"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--export-json")
    parser.add_argument("--entity")
    parser.add_argument("--relationship-type")
    parser.add_argument("--temporal-status", choices=["current", "historical", "unknown"])
    asyncio.run(run(parser.parse_args()))
