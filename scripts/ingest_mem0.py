"""Ingest the manifest-approved NovaCart corpus into an isolated Mem0 run."""

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MEM0_TELEMETRY"] = "False"

from src.providers.mem0_config import load_settings
from src.providers.mem0_bedrock import RequestStats
from src.providers.mem0_provider import Mem0Provider, collection_for, _stat_snapshot
from src.providers.models import IngestionStatus, ProviderConfig
from src.providers.registry import provider_registry, register_mem0_provider
from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig, UploadStatus, load_dataset


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _ordered_sources(dataset, pilot: bool):
    selected = [item for item in dataset.sources if not pilot or item.entry.category == "architecture"]
    selected.sort(key=lambda item: (item.entry.recorded_at, item.entry.source_id))
    expected = 6 if pilot else 71
    if len(selected) != expected:
        raise ValueError("approved source count differs from the expected dataset")
    cognee_path = ROOT / "results/cognee-cognee-full-20261217-f3bfc712.json"
    cognee = json.loads(cognee_path.read_text(encoding="utf-8"))
    expected_order = cognee["ingestion_order"][:6] if pilot else cognee["ingestion_order"]
    if [item.entry.source_id for item in selected] != expected_order:
        raise ValueError("Mem0 source order differs from completed Cognee run")
    return selected


def _check_bedrock_credentials(provider: Mem0Provider) -> dict:
    """Validate both configured bearer keys before submitting any source."""
    memory = provider.memory
    assert memory is not None
    started = perf_counter()
    memory.llm.generate_response([{"role": "user", "content": "Reply with OK."}])
    vector = memory.embedding_model.embed("Bedrock credential preflight", "search")
    if len(vector) != provider.settings.dimensions:
        raise ValueError("Bedrock credential preflight returned invalid embedding dimensions")
    metrics = _stat_snapshot(memory)
    # Keep preflight usage out of document processing metrics; pacing state remains intact.
    memory.llm.stats = RequestStats()
    memory.embedding_model.stats = RequestStats()
    return {"status": "passed", "duration_seconds": perf_counter() - started,
            "request_metrics": metrics}


def _summary(provider: Mem0Provider, report: dict) -> None:
    report["documents"] = provider.document_records
    report["submitted_count"] = len(provider.document_records)
    report["processed_count"] = sum(row["status"] == "processed" for row in provider.document_records)
    report["failed_count"] = sum(row["status"] == "failed" for row in provider.document_records)
    report["not_submitted_count"] = report["planned_count"] - report["submitted_count"]
    report["document_contribution_count"] = sum(row.get("retained_memory_contribution", False)
                                                 for row in provider.document_records)
    report["native_no_change_document_count"] = sum(row["status"] == "processed" and
                                                    not row.get("events") for row in provider.document_records)
    event_counts = Counter(event["event"] for row in provider.document_records
                           for event in row.get("events", []))
    report["native_events"] = {kind: event_counts[kind] for kind in ("ADD", "UPDATE", "DELETE")}
    report["native_events"].update({kind: count for kind, count in event_counts.items()
                                    if kind not in report["native_events"]})
    report["native_processing_seconds"] = sum(row.get("native_processing_seconds", 0.0)
                                               for row in provider.document_records)
    if report.get("prior_request_metrics"):
        report["recovery_memory_processing_wall_seconds"] = provider.processing_seconds
    report["memory_processing_wall_seconds"] = (report.get("prior_memory_processing_wall_seconds", 0.0) +
                                                provider.processing_seconds)
    current_stats = provider.last_stats or (_stat_snapshot(provider.memory) if provider.memory else None)
    if report.get("prior_request_metrics") and current_stats:
        report["recovery_request_metrics"] = current_stats
        report["request_metrics"] = {
            kind: {key: (report["prior_request_metrics"][kind][key] + current_stats[kind][key]
                         if report["prior_request_metrics"][kind][key] is not None and
                         current_stats[kind][key] is not None else None)
                   for key in current_stats[kind]}
            for kind in ("llm", "embedding")
        }
    else:
        report["request_metrics"] = current_stats


def _audit_resume(existing: dict, selected, provider: Mem0Provider, failed_doc) -> dict:
    """Require exact checkpoint, Qdrant and history agreement before retrying one failed add."""
    processed = existing.get("processed_count")
    records = existing.get("documents", [])
    if (existing.get("status") != "partial" or type(processed) is not int or
            not 0 < processed < len(selected) or len(records) != processed + 1 or
            [r["document_id"] for r in records[:processed]] !=
            [item.entry.source_id for item in selected[:processed]] or
            any(r.get("status") != "processed" for r in records[:processed]) or
            records[-1].get("status") != "failed" or
            records[-1].get("document_id") != failed_doc.document_id):
        raise ValueError("partial checkpoint does not identify a safe resume boundary")
    events = [event for row in records[:processed] for event in row.get("events", [])]
    if any(event.get("event") != "ADD" or not event.get("stored_source_confirmed") for event in events):
        raise ValueError("partial run includes events that need a separate recovery audit")
    expected_ids = {event["memory_id"] for event in events}
    client = provider.memory.vector_store.client
    offset = None
    points = []
    while True:
        page, offset = client.scroll(provider.collection, limit=100, offset=offset, with_payload=True)
        points.extend(page)
        if offset is None:
            break
    actual_ids = {str(point.id) for point in points}
    source_ids = {point.payload.get("source_id") for point in points}
    processed_ids = {r["document_id"] for r in records[:processed]}
    if (actual_ids != expected_ids or not source_ids <= processed_ids or
            any(point.payload.get("evaluation_run_id") != provider.config.evaluation_run_id or
                point.payload.get("user_id") != provider.config.namespace for point in points)):
        raise ValueError("partial Qdrant state differs from the checkpoint")
    with sqlite3.connect(provider.history_path) as connection:
        history_ids = {row[0] for row in connection.execute("SELECT memory_id FROM history")}
        failed_messages = connection.execute("SELECT count(*) FROM messages WHERE content=?",
                                             (failed_doc.content,)).fetchone()[0]
    if history_ids != expected_ids or failed_messages:
        raise ValueError("partial Mem0 history contains an unconfirmed or failed document write")
    return {"processed_prefix_count": processed, "retained_memory_count": len(points),
            "failed_document_id": failed_doc.document_id, "failed_document_vector_count": 0,
            "failed_document_message_count": 0, "checkpoint_qdrant_history_agree": True}


def _verify_persistence(provider: Mem0Provider, report: dict) -> dict:
    memory = provider.memory
    assert memory is not None
    client = memory.vector_store.client
    info = client.get_collection(provider.collection)
    vectors = info.config.params.vectors
    size = vectors.size if hasattr(vectors, "size") else vectors[""].size
    if size != provider.settings.dimensions:
        raise ValueError("Qdrant embedding dimensions differ from Mem0 configuration")
    points = []
    offset = None
    while True:
        page, offset = client.scroll(provider.collection, limit=100, offset=offset,
                                     with_payload=True, with_vectors=True)
        points.extend(page)
        if offset is None:
            break
    if not points:
        raise ValueError("Mem0 collection contains no retained memories")
    from src.providers.mem0_provider import _dense_vector
    if any(not _dense_vector(point) or len(_dense_vector(point)) != size or
           point.payload.get("user_id") != provider.config.namespace or
           point.payload.get("evaluation_run_id") != provider.config.evaluation_run_id
           for point in points):
        raise ValueError("Mem0 vector or evaluation scope validation failed")
    submitted_ids = {row["document_id"] for row in report["documents"] if row["status"] == "processed"}
    retained_sources = {point.payload.get("source_id") for point in points if point.payload.get("source_id")}
    if not retained_sources <= submitted_ids:
        raise ValueError("Mem0 retained memory references an unprocessed source")
    # Native Mem0 search is a separate verification request, outside ingestion timing.
    sample = points[0]
    query = sample.payload.get("data", "")
    if not query:
        raise ValueError("Mem0 memory payload lacks text")
    before_stats = _stat_snapshot(memory)
    started = perf_counter()
    found = memory.search(query, filters={"user_id": provider.config.namespace},
                          limit=max(5, provider.settings.retrieval_top_k))
    search_seconds = perf_counter() - started
    found_ids = [str(item.get("id")) for item in found.get("results", [])]
    if str(sample.id) not in found_ids:
        raise ValueError("A retained Mem0 memory was not found by native search")
    after_stats = _stat_snapshot(memory)
    verification_stats = {}
    for kind in ("llm", "embedding"):
        verification_stats[kind] = {
            key: (after_stats[kind][key] - (before_stats[kind][key] or 0)
                  if after_stats[kind][key] is not None else None)
            for key in after_stats[kind]
        }
    return {"collection": provider.collection, "embedding_dimensions": size,
            "retained_memory_count": len(points), "vector_count": client.count(provider.collection, exact=True).count,
            "retained_source_ids": sorted(retained_sources),
            "retained_source_count": len(retained_sources),
            "processed_without_retained_memory": sorted(submitted_ids - retained_sources),
            "native_search_seconds": search_seconds,
            "native_search_result_count": len(found_ids),
            "native_search_matched_sample": True,
            "verification_request_metrics": verification_stats,
            "graph_inspection": "unsupported"}


async def run(args) -> int:
    settings = load_settings()
    dataset = load_dataset(ROOT / "datasets")
    selected = _ordered_sources(dataset, args.pilot)
    mode = "pilot" if args.pilot else "full"
    dataset_id = f"novacart-{mode}"
    register_mem0_provider()
    config = ProviderConfig(provider_name="mem0", evaluation_run_id=args.run_id,
                            dataset_id=dataset_id, namespace="novacart-project")
    provider = provider_registry.get_provider("mem0", config)
    report_path = ROOT / "results" / f"mem0-{args.run_id}.json"
    recovery_path = ROOT / "results" / f"mem0-recovery-{args.run_id}.json"
    verify_path = ROOT / "results" / f"mem0-verification-{args.run_id}.json"
    storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
    manager = ArtifactManager(storage)
    report = {"provider": "mem0", "run_id": args.run_id, "dataset_id": dataset_id,
              "collection": collection_for(settings, args.run_id), "namespace": config.namespace,
              "planned_count": len(selected), "ingestion_order": [item.entry.source_id for item in selected],
              "source_order_reference": "cognee-full-20261217-f3bfc712",
              "processing_strategy": "one complete source document per native Mem0 add with inference enabled, in timestamp and source ID order",
              "started_at": datetime.now(timezone.utc).isoformat(),
              "configuration": {"mem0_version": "2.2.1", "llm_model": settings.llm_model,
                                "llm_region": settings.llm_region,
                                "embedding_model": settings.embedding_model,
                                "embedding_region": settings.embedding_region,
                                "embedding_dimensions": settings.dimensions,
                                "llm_pacing_seconds": settings.llm_pacing_seconds,
                                "embedding_pacing_seconds": settings.embedding_pacing_seconds,
                                "max_sdk_attempts": settings.total_attempts},
              "status": "not_started", "documents": [], "errors": []}
    try:
        if args.verify_only and args.resume:
            raise ValueError("verify-only and resume cannot be combined")
        if args.verify_only:
            completed_path = recovery_path if recovery_path.is_file() else report_path
            if not completed_path.is_file():
                raise ValueError("existing Mem0 ingestion report is missing")
            existing = json.loads(completed_path.read_text(encoding="utf-8"))
            if (existing.get("status") != "searchable" or existing.get("dataset_id") != dataset_id or
                    existing.get("ingestion_order") != report["ingestion_order"]):
                raise ValueError("existing Mem0 run report is incomplete or has a different dataset")
            await provider.initialize(existing=True)
            report = {"provider": "mem0", "run_id": args.run_id,
                      "dataset_id": dataset_id, "documents": existing["documents"],
                      "status": "verified", "verified_at": datetime.now(timezone.utc).isoformat(),
                      "cross_process_restart": True}
            report["persistence"] = await asyncio.to_thread(_verify_persistence, provider, report)
            _write_json(verify_path, report)
            uploaded = manager.store_artifact("mem0", args.run_id, "verification-report.json",
                                              verify_path.read_bytes(), content_type="application/json")
            if uploaded.status != UploadStatus.UPLOADED:
                raise RuntimeError("SeaweedFS verification report upload failed")
            print(json.dumps({"run_id": args.run_id, "status": "verified",
                              "retained": report["persistence"]["retained_memory_count"],
                              "report": str(verify_path)}, indent=2))
            return 0

        if args.resume:
            if recovery_path.exists() or not report_path.is_file():
                raise ValueError("safe resume requires one original partial report and no recovery attempt")
            previous = json.loads(report_path.read_text(encoding="utf-8"))
            if (previous.get("run_id") != args.run_id or previous.get("dataset_id") != dataset_id or
                    previous.get("ingestion_order") != report["ingestion_order"]):
                raise ValueError("partial report scope or source order differs from this run")
            failed_index = previous.get("processed_count")
            if type(failed_index) is not int or not 0 <= failed_index < len(selected):
                raise ValueError("partial report has no safe resume index")
            resume_init_started = perf_counter()
            await provider.initialize(existing=True)
            resume_init_seconds = perf_counter() - resume_init_started
            failed_doc = manager.get_source_document(dataset, selected[failed_index].entry.source_id)
            audit = await asyncio.to_thread(_audit_resume, previous, selected, provider, failed_doc)
            original_copy = ROOT / "results" / f"mem0-original-partial-{args.run_id}.json"
            _write_json(original_copy, previous)
            report = {**previous, "status": "in_progress", "documents": previous["documents"][:failed_index],
                      "errors": [], "recovery": {"started_at": datetime.now(timezone.utc).isoformat(),
                                                  "audit": audit, "original_report": str(original_copy),
                                                  "prior_failure": {"document_id": failed_doc.document_id,
                                                                    "error": previous["documents"][-1]["error"]}},
                      "prior_request_metrics": previous["request_metrics"],
                      "prior_memory_processing_wall_seconds": previous.get("memory_processing_wall_seconds", 0.0),
                      "prior_end_to_end_seconds": previous.get("end_to_end_seconds", 0.0),
                      "recovery_initialization_seconds": resume_init_seconds}
            provider.document_records = list(report["documents"])
            provider._seen = {row["document_id"] for row in report["documents"]}
            selected_to_fetch = selected[failed_index:]
            target_path = recovery_path
            artifact_name = "recovery-report.json"
            _write_json(target_path, report)
        else:
            if report_path.exists() or manager.list_artifacts("mem0", args.run_id):
                raise ValueError("Mem0 run report or artifact already exists; duplicate ingestion refused")
            selected_to_fetch = selected
            target_path = report_path
            artifact_name = "ingestion-report.json"
            _write_json(target_path, report)
        if args.resume:
            phase_init_seconds = report["recovery_initialization_seconds"]
        else:
            init_started = perf_counter()
            await provider.initialize()
            phase_init_seconds = perf_counter() - init_started
            report["initialization_seconds"] = phase_init_seconds
        health = await provider.health_check()
        report["health"] = health.model_dump(mode="json")
        if health.status.value != "healthy":
            raise RuntimeError("Mem0 backend health check failed")
        report["credential_preflight"] = await asyncio.to_thread(_check_bedrock_credentials, provider)
        _write_json(target_path, report)
        docs = []
        retrieval_started = perf_counter()
        for item in selected_to_fetch:
            doc = manager.get_source_document(dataset, item.entry.source_id)
            if sha256(doc.content.encode("utf-8")).hexdigest() != item.entry.sha256:
                raise ValueError("SeaweedFS source content checksum mismatch")
            docs.append(doc)
        report["seaweedfs_retrieval_seconds"] = perf_counter() - retrieval_started
        report["retrieved_count"] = len(docs)
        _write_json(target_path, report)

        def checkpoint(current):
            _summary(current, report)
            report["status"] = "in_progress"
            _write_json(target_path, report)

        provider.progress_callback = checkpoint
        ingestion = await provider.ingest(docs)
        _summary(provider, report)
        report["ingestion"] = ingestion.model_dump(mode="json")
        report["status"] = ingestion.status.value
        report["end_to_end_seconds"] = (report.get("prior_end_to_end_seconds", 0.0) +
                                         phase_init_seconds +
                                         report["credential_preflight"]["duration_seconds"] +
                                         report["seaweedfs_retrieval_seconds"] + ingestion.duration_seconds)
        metrics = report["request_metrics"]
        llm_input = metrics["llm"]["input_tokens"]
        llm_output = metrics["llm"]["output_tokens"]
        embedding_input = metrics["embedding"]["input_tokens"]
        report["token_usage"] = {"input_tokens": llm_input + embedding_input
                                 if None not in (llm_input, embedding_input) else None,
                                 "output_tokens": llm_output,
                                 "total_tokens": llm_input + embedding_input + llm_output
                                 if None not in (llm_input, embedding_input, llm_output) else None}
        if ingestion.status == IngestionStatus.SEARCHABLE:
            report["persistence"] = await asyncio.to_thread(_verify_persistence, provider, report)
        _write_json(target_path, report)
        uploaded = manager.store_artifact("mem0", args.run_id, artifact_name,
                                          target_path.read_bytes(), content_type="application/json")
        if uploaded.status != UploadStatus.UPLOADED:
            raise RuntimeError("SeaweedFS ingestion report upload failed")
        print(json.dumps({"run_id": args.run_id, "status": report["status"],
                          "processed": report["processed_count"],
                          "retained": report.get("persistence", {}).get("retained_memory_count"),
                          "report": str(target_path)}, indent=2))
        return 0 if ingestion.status == IngestionStatus.SEARCHABLE else 1
    except Exception as error:
        if not args.verify_only:
            report["status"] = "verification_failed" if report["status"] == "searchable" else "failed"
        report.setdefault("errors", []).append(type(error).__name__)
        target = verify_path if args.verify_only else recovery_path if args.resume else report_path
        _write_json(target, report)
        if not args.verify_only:
            try:
                manager.store_artifact("mem0", args.run_id,
                                       "recovery-report.json" if args.resume else "ingestion-report.json",
                                       target.read_bytes(), content_type="application/json")
            except Exception:
                pass
        print(f"Mem0 {mode} run failed ({type(error).__name__}); report: {target}", file=sys.stderr)
        return 1
    finally:
        await provider.close()
        storage.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
