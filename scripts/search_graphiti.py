"""Search an existing completed Graphiti run without writing to its graph."""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("graphiti_core.driver.neo4j_driver").setLevel(logging.CRITICAL)

from src.providers.graphiti_provider import GraphitiProvider

SMOKE = [
    "What is the inventory replay queue named?",
    "How does Order Service use Inventory Service and its Redis reservation lock?",
    "Does Maple Stationery maple-stock integrate with NovaCart?",
    "What was the approved fix for retrying permanent payment declines?",
    "What changed in the inventory reservation expiry on April 8?",
]


async def run(args):
    provider = GraphitiProvider.open_existing_run(args.run_id)
    responses = []
    try:
        await provider.initialize(existing=True)
        for query in SMOKE if args.smoke else [args.query]:
            response = await provider.search(query, args.top_k, strategy=args.strategy,
                                             as_of=datetime.fromisoformat(args.as_of) if args.as_of else None)
            responses.append(response.model_dump(mode="json"))
    finally:
        await provider.close()
    payload = {"run_id": args.run_id, "observations": responses}
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.persist_artifact:
        from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig
        storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
        try:
            ArtifactManager(storage).store_artifact("graphiti", args.run_id, "retrieval-smoke.json",
                                                    json.dumps(payload, indent=2).encode())
        finally:
            storage.close()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for response in responses:
            print(f"{response['query']} | {response['duration_seconds']:.3f}s | {len(response['results'])} results")
            for result in response["results"]:
                print(f"  {result['rank']}. {result['content']} [{result['memory_id']}]")
                print(f"     sources: {', '.join(r['document_id'] or r['source_uri'] for r in result['source_references'] or [])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--query")
    selection.add_argument("--smoke", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategy", choices=["edge_hybrid_rrf", "current_valid", "valid_at"],
                        default="edge_hybrid_rrf")
    parser.add_argument("--as-of", help="ISO 8601 timestamp with timezone; required for valid_at")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--persist-artifact", action="store_true")
    asyncio.run(run(parser.parse_args()))
