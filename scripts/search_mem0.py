"""Search a completed Mem0 run without ingesting data."""
import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.providers.mem0_provider import Mem0Provider


def save_artifact(raw: bytes, run_id: str, name: str) -> str:
    from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig

    storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
    try:
        manager = ArtifactManager(storage)
        manager.store_artifact("mem0", run_id, name, raw, content_type="application/json")
        if manager.get_artifact("mem0", run_id, name) != raw:
            raise RuntimeError("retrieval artifact roundtrip failed")
    finally:
        storage.close()
    return f"mem0/{run_id}/{name}"


async def run(args) -> int:
    provider = await Mem0Provider.open_existing_run(args.run_id, root=ROOT)
    try:
        if args.smoke:
            previous = json.loads((ROOT / "results/cognee-retrieval-smoke.json").read_text(encoding="utf-8"))
            queries = [item["query"] for item in previous["observations"]]
        else:
            queries = [args.query]
        observations = []
        top_k = args.top_k or provider.settings.retrieval_top_k
        for query in queries:
            response = await provider.search(query, top_k)
            observations.append(response.model_dump(mode="json"))
            print(f"Query: {query}\nResults: {len(response.results)} | retrieval: {response.duration_seconds:.3f}s "
                  f"| cold initialization: {provider.initialization_seconds:.3f}s")
            print(f"Requests and tokens: {json.dumps(response.native_metadata['requests'], sort_keys=True)} "
                  f"| token usage: {response.token_usage.model_dump()}")
            for result in response.results:
                refs = ", ".join(ref.document_id or "?" for ref in result.source_references or []) or "unavailable"
                print(f"{result.rank}. {result.memory_id} score={result.score} sources={refs}\n{result.content}")
        export = {"run_id": args.run_id, "collection": provider.collection,
                  "initialization_seconds": provider.initialization_seconds,
                  "strategy": "mem0_native_search", "observations": observations}
        raw = json.dumps(export, indent=2, ensure_ascii=False).encode("utf-8")
        destination = Path(args.json_output).resolve() if args.json_output else (
            ROOT / "results" / f"mem0-retrieval-smoke-{args.run_id}.json" if args.smoke else None)
        if destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            print(f"JSON: {destination}")
        if args.persist_artifact:
            name = f"retrieval-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
            print(f"SeaweedFS artifact: {save_artifact(raw, args.run_id, name)}")
        return 0
    finally:
        await provider.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query")
    group.add_argument("--smoke", action="store_true")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--json-output", metavar="PATH")
    parser.add_argument("--persist-artifact", action="store_true")
    args = parser.parse_args()
    try:
        return asyncio.run(run(args))
    except Exception as error:
        print(f"Search failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
