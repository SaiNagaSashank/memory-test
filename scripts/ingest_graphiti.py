"""Ingest approved SeaweedFS NovaCart sources into an isolated Graphiti run."""

import argparse
import asyncio
import json
import logging
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("graphiti_core.driver.neo4j_driver").setLevel(logging.CRITICAL)

from src.providers.graphiti_bedrock import CallMetrics
from src.providers.graphiti_config import load_settings
from src.providers.graphiti_provider import GraphitiProvider, _metrics
from src.providers.models import ProviderConfig
from src.providers.registry import provider_registry, register_graphiti_provider
from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig, UploadStatus, load_dataset


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def selected_sources(dataset, pilot: bool):
    selected = [item for item in dataset.sources if not pilot or item.entry.category == "architecture"]
    selected.sort(key=lambda item: (item.entry.recorded_at, item.entry.source_id))
    if len(selected) != (6 if pilot else 71):
        raise ValueError("approved source inventory differs from expected count")
    cognee = json.loads((ROOT / "results/cognee-cognee-full-20261217-f3bfc712.json").read_text())
    expected = cognee["ingestion_order"][:6] if pilot else cognee["ingestion_order"]
    if [item.entry.source_id for item in selected] != expected:
        raise ValueError("Graphiti source order differs from completed Cognee run")
    return selected


async def graph_summary(provider: GraphitiProvider, documents: list[dict]) -> dict:
    group = provider.config.namespace
    graph = provider.graph
    assert graph is not None
    episodes = await provider._query(
        "MATCH (n:Episodic {group_id:$group}) "
        "RETURN n.uuid AS uuid, n.name AS name, n.content AS content, "
        "n.source_description AS source_description, n.valid_at AS valid_at, "
        "n.created_at AS created_at",
        group=group)
    nodes = await provider._query(
        "MATCH (n:Entity {group_id:$group}) "
        "RETURN n.uuid AS uuid, n.name AS name, size(coalesce(n.name_embedding,[])) AS dimensions",
        group=group)
    relationships = await provider._query(
        "MATCH (:Entity {group_id:$group})-[e:RELATES_TO]->(:Entity {group_id:$group}) "
        "RETURN e.uuid AS uuid, e.fact AS fact, e.episodes AS episodes, "
        "e.valid_at AS valid_at, e.invalid_at AS invalid_at, e.expired_at AS expired_at, "
        "e.created_at AS created_at, size(coalesce(e.fact_embedding,[])) AS dimensions",
        group=group)
    structural = await provider._query(
        "MATCH (a {group_id:$group})-[e]->(b {group_id:$group}) "
        "RETURN type(e) AS kind, count(e) AS count", group=group)
    categories = Counter({row["kind"]: row["count"] for row in structural})
    expected_ids = {row["episode_id"]: row
                    for row in documents if row.get("status") == "processed"}
    actual_ids = {row["uuid"] for row in episodes}
    if actual_ids != set(expected_ids) or any(row["name"] != expected_ids[row["uuid"]]["document_id"]
                                               for row in episodes):
        raise ValueError("persisted Graphiti episodes differ from source records")
    for row in episodes:
        expected = expected_ids[row["uuid"]]
        if (sha256((row["content"] or "").encode("utf-8")).hexdigest() != expected["sha256"]
                or expected["source_uri"] not in (row["source_description"] or "")
                or datetime.fromisoformat(str(row["valid_at"])).astimezone(timezone.utc)
                != datetime.fromisoformat(expected["original_timestamp"]).astimezone(timezone.utc)):
            raise ValueError("Graphiti episode content, source URI or original timestamp changed")
    cross_scope = await provider._query(
        "MATCH (a {group_id:$group})-[e]-(b) "
        "WHERE b.group_id IS NULL OR b.group_id <> $group RETURN count(e) AS count", group=group)
    if cross_scope[0]["count"]:
        raise ValueError("Graphiti graph contains cross-scope relationships")
    if any(row["dimensions"] != provider.settings.dimensions for row in nodes + relationships):
        raise ValueError("persisted Graphiti vector dimensions differ from Titan configuration")
    return {"episode_count": len(episodes), "semantic_entity_count": len(nodes),
            "semantic_relationship_count": len(relationships),
            "structural_relationship_counts": dict(categories),
            "structural_relationship_count": sum(categories.values()) - categories.get("RELATES_TO", 0),
            "stored_vector_count": len(nodes) + len(relationships),
            "vector_dimensions": provider.settings.dimensions,
            "temporal_relationship_count": sum(e["valid_at"] is not None for e in relationships),
            "invalidated_relationship_count": sum(e["invalid_at"] is not None for e in relationships),
            "expired_relationship_count": sum(e["expired_at"] is not None for e in relationships),
            "source_provenance_coverage": len(expected_ids),
            "cross_scope_relationship_count": cross_scope[0]["count"],
            "episodes": [{key: value for key, value in row.items() if key not in ("content", "source_description")}
                         for row in episodes],
            "sample_entities": nodes[:12],
            "sample_relationships": relationships[:12]}


async def verify_native_search(provider: GraphitiProvider, query: str) -> dict:
    started = perf_counter()
    edges = await provider.graph.search(query, group_ids=[provider.config.namespace],
                                        num_results=provider.settings.retrieval_limit)
    if any(edge.group_id != provider.config.namespace for edge in edges):
        raise ValueError("native Graphiti search returned a cross-scope relationship")
    return {"strategy": provider.settings.retrieval_strategy,
            "query": query, "duration_seconds": perf_counter() - started,
            "result_count": len(edges),
            "facts": [{"uuid": edge.uuid, "fact": edge.fact,
                       "group_id": edge.group_id,
                       "source_episode_ids": edge.episodes,
                       "valid_at": str(edge.valid_at) if edge.valid_at else None,
                       "invalid_at": str(edge.invalid_at) if edge.invalid_at else None}
                      for edge in edges]}


async def preflight(provider: GraphitiProvider) -> dict:
    graph = provider.graph
    started = perf_counter()
    await graph.llm_client._run(lambda: graph.llm_client.client.generate(
        "Reply with OK.", system="Credential preflight."))
    vector = await graph.embedder.create("Graphiti credential preflight")
    if len(vector) != provider.settings.dimensions:
        raise ValueError("credential preflight embedding dimension mismatch")
    metrics = _metrics(graph)
    graph.llm_client.metrics = CallMetrics()
    graph.embedder.metrics = CallMetrics()
    return {"status": "passed", "duration_seconds": perf_counter() - started,
            "request_metrics": metrics}


async def run(args) -> int:
    if not re.fullmatch(r"graphiti-(?:pilot|full)-[0-9]{8}-[a-f0-9]{8,32}", args.run_id):
        raise ValueError("invalid Graphiti run ID")
    if ("-pilot-" in args.run_id) != args.pilot:
        raise ValueError("run ID and dataset mode disagree")
    settings = load_settings()
    dataset_id = "novacart-pilot" if args.pilot else "novacart-full"
    config = ProviderConfig(provider_name="graphiti", evaluation_run_id=args.run_id,
                            dataset_id=dataset_id, namespace=args.run_id)
    register_graphiti_provider()
    provider = provider_registry.get_provider("graphiti", config)
    dataset = load_dataset(ROOT / "datasets")
    selected = selected_sources(dataset, args.pilot)
    report_path = ROOT / "results" / f"graphiti-{args.run_id}.json"
    verify_path = ROOT / "results" / f"graphiti-verification-{args.run_id}.json"
    storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
    manager = ArtifactManager(storage)
    report = {"provider": "graphiti", "run_id": args.run_id, "dataset_id": dataset_id,
              "namespace": args.run_id, "status": "not_started", "planned_count": len(selected),
              "ingestion_order": [item.entry.source_id for item in selected],
              "source_order_reference": "cognee-full-20261217-f3bfc712",
              "processing_strategy": "sequential, one complete source per Graphiti add_episode",
              "configuration": {"graphiti_version": "0.32.1", "llm_model": settings.llm_model,
                                "llm_region": settings.llm_region,
                                "embedding_model": settings.embedding_model,
                                "embedding_region": settings.embedding_region,
                                "embedding_dimensions": settings.dimensions,
                                "llm_pacing_seconds": settings.llm_pacing_seconds,
                                "embedding_pacing_seconds": settings.embedding_pacing_seconds,
                                "max_sdk_attempts": settings.total_attempts,
                                "retrieval_strategy": settings.retrieval_strategy},
              "started_at": datetime.now(timezone.utc).isoformat(), "documents": [], "errors": []}
    overall_started = perf_counter()
    try:
        if args.verify_only:
            if not report_path.is_file():
                raise ValueError("completed Graphiti report is unavailable")
            completed = json.loads(report_path.read_text(encoding="utf-8"))
            if (completed.get("status") != "searchable" or completed.get("run_id") != args.run_id
                    or completed.get("dataset_id") != dataset_id
                    or completed.get("ingestion_order") != report["ingestion_order"]
                    or completed.get("processed_count") != len(selected)):
                raise ValueError("Graphiti run report is incomplete or has a different dataset")
            await provider.initialize(existing=True)
            summary = await graph_summary(provider, completed["documents"])
            probe = await verify_native_search(provider, "What does NovaCart Order Service do?")
            if not probe["result_count"]:
                raise ValueError("completed Graphiti run has no native search results")
            category_queries = {
                "architecture": "What are the NovaCart User Service customer ID prefix and membership levels?",
                "conversations": "What is the inventory replay queue named?",
                "decisions": "Why does Inventory Service use Redis for reservation locking?",
                "bugs": "What was the fix for retrying permanent payment declines?",
                "updates": "What changed in inventory reservation expiry?",
                "distractors": "What is Maple Stationery maple-stock?",
            }
            category_retrieval = {}
            if not args.pilot:
                for category, text in category_queries.items():
                    category_retrieval[category] = await verify_native_search(provider, text)
            verification = {"provider": "graphiti", "run_id": args.run_id, "status": "verified",
                            "verified_at": datetime.now(timezone.utc).isoformat(),
                            "cross_process_restart": True, "persistence": summary,
                            "native_search": probe, "category_retrieval": category_retrieval,
                            "verification_request_metrics": _metrics(provider.graph)}
            write_report(verify_path, verification)
            uploaded = manager.store_artifact("graphiti", args.run_id, "verification-report.json",
                                              verify_path.read_bytes(), content_type="application/json")
            if uploaded.status != UploadStatus.UPLOADED:
                raise RuntimeError("Graphiti verification artifact upload failed")
            print(json.dumps({"run_id": args.run_id, "status": "verified",
                              "episodes": summary["episode_count"], "report": str(verify_path)}))
            return 0

        if report_path.exists() or manager.list_artifacts("graphiti", args.run_id):
            raise ValueError("Graphiti run report or artifact already exists; duplicate ingestion refused")
        write_report(report_path, report)
        await provider.initialize()
        report["initialization_seconds"] = provider.initialization_seconds
        health = await provider.health_check()
        report["health"] = health.model_dump(mode="json")
        if health.status.value != "healthy":
            raise RuntimeError("Graphiti backend health check failed")
        report["credential_preflight"] = await preflight(provider)
        report["status"] = "in_progress"
        write_report(report_path, report)
        documents = []
        retrieval_started = perf_counter()
        for source in selected:
            doc = manager.get_source_document(dataset, source.entry.source_id)
            if sha256(doc.content.encode("utf-8")).hexdigest() != source.entry.sha256:
                raise ValueError("SeaweedFS source content checksum mismatch")
            documents.append(doc)
        report["seaweedfs_retrieval_seconds"] = perf_counter() - retrieval_started
        report["retrieved_count"] = len(documents)
        write_report(report_path, report)

        def checkpoint(current):
            report["documents"] = current.document_records
            report["submitted_count"] = len(current.document_records)
            report["processed_count"] = sum(row["status"] == "processed" for row in current.document_records)
            report["failed_count"] = sum(row["status"] == "failed" for row in current.document_records)
            report["not_submitted_count"] = report["planned_count"] - report["submitted_count"]
            report["request_metrics"] = _metrics(current.graph)
            write_report(report_path, report)

        provider.progress_callback = checkpoint
        ingestion = await provider.ingest(documents)
        checkpoint(provider)
        report["ingestion"] = ingestion.model_dump(mode="json")
        report["memory_processing_wall_seconds"] = provider.processing_seconds
        report["request_metrics"] = provider.last_stats
        report["status"] = ingestion.status.value
        report["end_to_end_seconds"] = perf_counter() - overall_started
        if report["processed_count"] == len(selected) and not report["failed_count"]:
            report["persistence"] = await graph_summary(provider, report["documents"])
            report["native_search"] = await verify_native_search(
                provider, "How do NovaCart services handle inventory and payments?")
            report["verification_request_metrics"] = {
                kind: {key: (value - (report["request_metrics"][kind][key] or 0)
                              if isinstance(value, (int, float)) else None)
                       for key, value in values.items()}
                for kind, values in _metrics(provider.graph).items()}
            if not report["native_search"]["result_count"]:
                raise ValueError("Graphiti native search found no evidence after ingestion")
        else:
            report["errors"] = ingestion.errors or []
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_report(report_path, report)
        artifact = manager.store_artifact("graphiti", args.run_id, "ingestion-report.json",
                                          report_path.read_bytes(), content_type="application/json")
        if artifact.status != UploadStatus.UPLOADED:
            raise RuntimeError("Graphiti ingestion report upload failed")
        if manager.get_artifact("graphiti", args.run_id, "ingestion-report.json") != report_path.read_bytes():
            raise RuntimeError("Graphiti ingestion artifact roundtrip failed")
        print(json.dumps({"run_id": args.run_id, "status": report["status"],
                          "processed": report["processed_count"], "report": str(report_path)}))
        return 0 if report["status"] == "searchable" else 1
    except Exception as error:
        detail = type(error).__name__
        report["errors"].append(detail)
        if report_path.exists() and not args.verify_only:
            report["status"] = "partial" if report.get("processed_count", 0) else "failed"
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_report(report_path, report)
            try:
                manager.store_artifact("graphiti", args.run_id, "failed-report.json",
                                       report_path.read_bytes(), content_type="application/json")
            except Exception:
                pass
        print(f"Graphiti ingestion failed ({detail})", file=sys.stderr)
        return 1
    finally:
        await provider.close()
        storage.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--pilot", action="store_true")
    choice.add_argument("--full", action="store_true")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        return asyncio.run(run(args))
    except Exception as error:
        print(f"Graphiti ingestion setup failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
