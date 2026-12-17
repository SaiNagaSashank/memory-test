"""Inspect persisted memories and history from a completed Mem0 run."""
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
from scripts.search_mem0 import save_artifact


def build_memory_export(inspection) -> dict:
    data = inspection.model_dump(mode="json")
    return {"summary": data["memory_metadata"][0],
            "memories": data["memory_metadata"][1:],
            "source_references": data["source_references"],
            "capabilities": data["capabilities"]}


async def run(args) -> int:
    provider = await Mem0Provider.open_existing_run(args.run_id, root=ROOT)
    try:
        inspection = await provider.inspect()
        export = build_memory_export(inspection)
        summary = export["summary"]
        print(f"Run: {args.run_id} | dataset: {summary['dataset_id']}")
        print(f"Memories: {summary['retained_memory_count']} | vectors: {summary['vector_count']} "
              f"| dimensions: {summary['embedding_dimensions']}")
        print(f"Sources: {summary['source_document_coverage']}/{summary['processed_document_count']} "
              f"| history: {summary['history_event_distribution']} | graph: N/A")
        if args.export_json or args.persist_artifact:
            raw = json.dumps(export, indent=2, ensure_ascii=False).encode("utf-8")
            if args.export_json:
                destination = Path(args.export_json).resolve()
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
                print(f"JSON: {destination}")
            if args.persist_artifact:
                name = f"inspection-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
                print(f"SeaweedFS artifact: {save_artifact(raw, args.run_id, name)}")
        return 0
    finally:
        await provider.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--export-json", metavar="PATH")
    parser.add_argument("--persist-artifact", action="store_true")
    args = parser.parse_args()
    try:
        return asyncio.run(run(args))
    except Exception as error:
        print(f"Inspection failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
