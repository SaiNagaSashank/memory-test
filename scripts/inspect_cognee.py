"""Inspect and export the scoped graph of a completed Cognee run."""
import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.providers.cognee_provider import CogneeProvider, build_graph_export


async def run(args):
    provider = await CogneeProvider.open_existing_run(args.run_id, root=ROOT)
    try:
        inspection = await provider.inspect()
        summary = inspection.memory_metadata[0]
        print(f"Run: {args.run_id} | dataset: {summary['dataset_id']}")
        print(f"Nodes: {summary['total_nodes']} | relationships: {summary['total_relationships']}")
        print(f"Semantic entities: {summary['semantic_entity_count']} | documents: {summary['document_count']} | chunks: {summary['chunk_count']}")
        print(f"Relationship classes: {json.dumps(summary['relationship_class_distribution'], sort_keys=True)}")
        print(f"Source coverage: {summary['source_document_coverage']}/71")
        if args.export_json or args.persist_artifact:
            export = build_graph_export(
                inspection, entity_type=args.entity_type,
                relationship_type=args.relationship_type,
                entity_name=args.entity_name, max_nodes=args.max_nodes,
                max_edges=args.max_edges,
            )
            raw = json.dumps(export, indent=2, ensure_ascii=False).encode("utf-8")
            if args.export_json:
                destination = Path(args.export_json).resolve()
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
                print(f"JSON export: {destination}")
            print(f"Displayed: {export['displayed_counts']['nodes']} nodes, {export['displayed_counts']['edges']} edges (full counts above)")
            if args.persist_artifact:
                from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig
                storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
                try:
                    name = f"knowledge-graph-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json"
                    manager = ArtifactManager(storage)
                    manager.store_artifact("cognee", args.run_id, name, raw,
                                           content_type="application/json")
                    if manager.get_artifact("cognee", args.run_id, name) != raw:
                        raise RuntimeError("graph export artifact roundtrip failed")
                    print(f"SeaweedFS artifact: cognee/{args.run_id}/{name}")
                finally:
                    storage.close()
        return 0
    finally:
        await provider.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--export-json", metavar="PATH")
    parser.add_argument("--persist-artifact", action="store_true")
    parser.add_argument("--entity-type")
    parser.add_argument("--relationship-type")
    parser.add_argument("--entity-name")
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--max-edges", type=int)
    args = parser.parse_args()
    try:
        return asyncio.run(run(args))
    except Exception as error:
        print(f"Inspection failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
