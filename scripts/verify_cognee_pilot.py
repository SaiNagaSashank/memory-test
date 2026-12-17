"""Verify one completed Cognee pilot or full ingestion and archive its evidence."""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def verify_search(run_id: str, state: Path, dataset_name: str) -> dict:
    from src.providers.cognee_config import load_cognee_config

    settings = load_cognee_config(ROOT)
    with TemporaryDirectory(prefix="pilot-search-", dir=ROOT / ".cache") as directory:
        temporary = Path(directory)
        settings.prepare_process(temporary, run_id, vector_storage_path=temporary / "vectors")
        os.environ.update(
            DB_PATH=str(state),
            SYSTEM_ROOT_DIRECTORY=str(state / "system"),
            DATA_ROOT_DIRECTORY=str(state / "data"),
            VECTOR_DB_URL=str(state / "vectors"),
        )
        import cognee
        from cognee.modules.search.types import SearchType

        results = await cognee.search(
            "Which components are in the NovaCart architecture?",
            query_type=SearchType.CHUNKS, datasets=dataset_name, top_k=5,
        )
        rendered = str(results).lower()
        if not results or "novacart" not in rendered or "architecture" not in rendered:
            raise RuntimeError("Cognee search did not retrieve relevant pilot memory")
        return {"query_type": "CHUNKS", "hits": len(results), "relevant": True}


async def verify(run_id: str) -> dict:
    import lancedb
    from dotenv import dotenv_values
    from neo4j import GraphDatabase
    from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig, load_dataset

    state = (ROOT / ".cache" / "cognee-runs" / run_id).resolve()
    final_report = ROOT / "results" / f"cognee-final-{run_id}.json"
    recovery_report = ROOT / "results" / f"cognee-recovery-{run_id}.json"
    source_report = (final_report if final_report.is_file() else
                     recovery_report if recovery_report.is_file() else
                     ROOT / "results" / f"cognee-{run_id}.json")
    report = json.loads(source_report.read_text(encoding="utf-8"))
    source_dataset=load_dataset(ROOT / "datasets")
    approved=source_dataset.sources if report["dataset_id"] == "novacart-full" else [
        source for source in source_dataset.sources if source.entry.category == "architecture"
    ]
    expected_ids = {source.entry.source_id for source in approved}
    expected_categories = {source.entry.category for source in approved}
    observed_ids = {row["id"] for row in report["documents"]}
    observed_categories = {row["category"] for row in report["documents"]}
    if (report["status"] != "searchable" or observed_ids != expected_ids
            or observed_categories != expected_categories):
        raise RuntimeError("ingestion report does not match approved sources and categories")
    database = state / f"cognee-compat-{run_id}"
    with sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True) as connection:
        datasets = connection.execute("SELECT id, name FROM datasets").fetchall()
        if len(datasets) != 1 or datasets[0][1] != report["ingestion"]["metadata"]["dataset"]:
            raise RuntimeError("pilot SQLite dataset scope is not isolated")
        dataset_id = str(uuid.UUID(datasets[0][0]))
        usage = connection.execute(
            "SELECT operation_name, tokens_in, tokens_out, embedding_tokens "
            "FROM pipeline_runs WHERE status='DATASET_PROCESSING_COMPLETED'"
        ).fetchall()
    llm_input = sum(row[1] or 0 for row in usage)
    llm_output = sum(row[2] or 0 for row in usage)
    embedding_tokens = sum(row[3] or 0 for row in usage)

    vector_db = lancedb.connect(str(state / "vectors"))
    vector_counts = {}
    traced_ids = set()
    category_search = {}
    for table_name in vector_db.table_names():
        table = vector_db.open_table(table_name)
        rows = table.to_arrow().to_pylist()
        vector_counts[table_name] = len(rows)
        for row in rows:
            if len(row["vector"]) != 1024:
                raise RuntimeError("pilot vector width differs from 1024")
            payload = str(row.get("payload", ""))
            traced_ids.update(source_id for source_id in expected_ids if source_id in payload)
        if table_name == "DocumentChunk_text":
            for category in expected_categories:
                matching = next((row for row in rows if f"Category: {category}" in str(row.get("payload", ""))), None)
                if matching is None:
                    raise RuntimeError(f"missing searchable chunk for category {category}")
                hits = table.search(matching["vector"]).limit(1).to_list()
                category_search[category] = bool(hits and f"Category: {category}" in str(hits[0].get("payload", "")))
    if not vector_counts or traced_ids != expected_ids:
        raise RuntimeError("pilot vectors lack complete source traceability")
    if not all(category_search.values()):
        raise RuntimeError("vector search failed for one or more source categories")

    environment = {**dotenv_values(ROOT / ".env.setup"), **dotenv_values(ROOT / ".env"), **os.environ}
    driver = GraphDatabase.driver(
        environment["NEO4J_URI"],
        auth=(environment.get("NEO4J_USER") or "neo4j", environment["NEO4J_PASSWORD"]),
    )
    try:
        with driver.session(default_access_mode="READ") as session:
            graph_nodes = session.run(
                "MATCH (n) WHERE $id IN coalesce(n.source_dataset_ids, []) RETURN count(n) AS count",
                id=dataset_id,
            ).single()["count"]
            graph_entities = session.run(
                "MATCH (n:Entity) WHERE $id IN coalesce(n.source_dataset_ids, []) RETURN count(n) AS count",
                id=dataset_id,
            ).single()["count"]
            graph_documents = session.run(
                "MATCH (n:TextDocument) WHERE $id IN coalesce(n.source_dataset_ids, []) "
                "AND size(coalesce(n.source_ref_keys, [])) > 0 RETURN count(n) AS count",
                id=dataset_id,
            ).single()["count"]
            graph_relationships = session.run(
                "MATCH ()-[r]->() WHERE $id IN coalesce(r.source_dataset_ids, []) "
                "RETURN count(r) AS count", id=dataset_id,
            ).single()["count"]
            shared_nodes = session.run(
                "MATCH (n) WHERE $id IN coalesce(n.source_dataset_ids, []) "
                "AND size(n.source_dataset_ids) > 1 RETURN count(n) AS count", id=dataset_id,
            ).single()["count"]
    finally:
        driver.close()
    if graph_documents != len(expected_ids) or graph_entities < 1 or graph_relationships < 1:
        raise RuntimeError("pilot graph lacks documents, entities, or relationships")

    search = await verify_search(run_id, state, datasets[0][1])
    evidence = {
        "run_id": run_id,
        "scope": "full" if report["dataset_id"] == "novacart-full" else "pilot",
        "status": "PASS",
        "documents_processed": len(expected_ids),
        "categories": {category: sum(row["category"] == category for row in report["documents"])
                       for category in sorted(expected_categories)},
        "ingestion_order": report.get("ingestion_order"),
        "batching_strategy": report.get("batching_strategy"),
        "configuration": report.get("configuration"),
        "ingestion_seconds": report["ingestion"]["duration_seconds"],
        "seaweedfs_retrieval_seconds": report["seaweedfs_retrieval_seconds"],
        "request_metrics": report.get("request_metrics"),
        "pipeline_token_usage": {
            "llm_input_tokens": llm_input,
            "llm_output_tokens": llm_output,
            "embedding_input_tokens": embedding_tokens,
        },
        "lancedb": {"vector_counts": vector_counts, "total_vectors": sum(vector_counts.values()),
                    "dimensions": 1024, "source_ids": sorted(traced_ids)},
        "neo4j": {"dataset_id": dataset_id, "nodes": graph_nodes,
                  "entities": graph_entities, "relationships": graph_relationships,
                  "source_document_refs": graph_documents, "nodes_shared_with_other_datasets": shared_nodes},
        "dataset_isolation": {"sqlite_dataset_count": 1, "vector_path": str(state / "vectors"),
                              "graph_scope": dataset_id, "graph_isolation": "source_dataset_ids scoped"},
        "search": search,
        "category_vector_search": category_search,
    }
    scope = evidence["scope"]
    output = ROOT / "results" / f"cognee-{scope}-verification-{run_id}.json"
    raw = json.dumps(evidence, indent=2).encode("utf-8")
    output.write_bytes(raw)
    storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
    try:
        manager = ArtifactManager(storage)
        manager.store_artifact("cognee", run_id, f"{scope}-verification.json", raw,
                               content_type="application/json")
        if manager.get_artifact("cognee", run_id, f"{scope}-verification.json") != raw:
            raise RuntimeError("SeaweedFS verification artifact roundtrip failed")
    finally:
        storage.close()
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    evidence = asyncio.run(verify(args.run_id))
    print(json.dumps({key: evidence[key] for key in ("run_id", "status", "documents_processed",
                                                   "ingestion_seconds", "pipeline_token_usage",
                                                   "request_metrics", "search")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
