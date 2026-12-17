"""Search an existing completed Cognee run without ingesting data."""
import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.providers.cognee_provider import CogneeProvider, NATIVE_STRATEGIES


async def run(args):
    provider = await CogneeProvider.open_existing_run(args.run_id, root=ROOT)
    try:
        response = await provider.search(args.query, args.top_k, strategy=args.strategy)
        result = {
            "run_id": args.run_id,
            "strategy": args.strategy,
            "response": response.model_dump(mode="json"),
        }
        raw = json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
        if args.json_output:
            destination = Path(args.json_output).resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            print(f"JSON: {destination}")
        if args.persist_artifact:
            from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig
            storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
            try:
                name = f"retrieval-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
                manager = ArtifactManager(storage)
                manager.store_artifact("cognee", args.run_id, name, raw,
                                       content_type="application/json")
                if manager.get_artifact("cognee", args.run_id, name) != raw:
                    raise RuntimeError("retrieval artifact roundtrip failed")
                print(f"SeaweedFS artifact: cognee/{args.run_id}/{name}")
            finally:
                storage.close()
        print(f"Run: {args.run_id} | strategy: {args.strategy} | results: {len(response.results)}/{args.top_k}")
        print(f"Retrieval: {response.duration_seconds:.3f}s | initialization: {provider.initialization_seconds:.3f}s")
        metrics = response.native_metadata or {}
        print(f"Requests: LLM {metrics.get('llm_requests', 0)}, embedding {metrics.get('embedding_requests', 0)}")
        print(f"Tokens: LLM input {metrics.get('llm_input_tokens')}, LLM output {metrics.get('llm_output_tokens')}, embedding input {metrics.get('embedding_input_tokens')}")
        for item in response.results:
            sources = ", ".join(
                f"{ref.document_id or '?'} ({ref.source_uri or 'URI unavailable'})"
                for ref in item.source_references or []
            ) or "source unavailable"
            score = "unavailable" if item.score is None else f"{item.score:.6f}"
            print(f"\n{item.rank}. score={score} | {sources}")
            print(item.content)
        if metrics.get("generated_answer"):
            print("\nCognee generated answer (separate from retrieved evidence):")
            print(metrics["generated_answer"])
        return 0
    finally:
        await provider.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-strategies", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategy", choices=sorted(NATIVE_STRATEGIES), default="chunks")
    parser.add_argument("--json-output", metavar="PATH")
    parser.add_argument("--persist-artifact", action="store_true")
    args = parser.parse_args()
    if args.list_strategies:
        for name, (native, only_context) in NATIVE_STRATEGIES.items():
            print(f"{name}: Cognee {native}" + (" (context only)" if only_context else ""))
        return 0
    if not args.run_id or not args.query:
        parser.error("--run-id and --query are required for a search")
    try:
        return asyncio.run(run(args))
    except Exception as error:
        print(f"Search failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
