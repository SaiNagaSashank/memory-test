"""Mem0 2.2.1 ingestion adapter for one isolated NovaCart run."""

import asyncio
import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient

from src.storage import SeaweedFSClient, StorageConfig
from src.models.bedrock_client import BedrockError

from .base import MemoryProvider, ProviderError, ProviderStateError
from .mem0_config import Mem0Settings, ROOT, create_memory, load_settings
from .models import (HealthCheckResult, HealthStatus, IngestionResult, IngestionStatus,
                     MemoryDocument, MemoryInspection, ProviderCapabilities,
                     ProviderConfig, ResetResult, ResetStatus, SearchResponse,
                     SearchResult, SourceReference, TokenUsage)

RUN_ID = re.compile(r"mem0-(?:pilot|full)-[0-9]{8}-[a-f0-9]{8,32}\Z")


def collection_for(settings: Mem0Settings, run_id: str) -> str:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Mem0 run ID must identify a pilot or full evaluation run")
    return f"{settings.collection_prefix}-{uuid5(NAMESPACE_URL, 'mem0:' + run_id).hex}"


def _dense_vector(point):
    return point.vector.get("") if isinstance(point.vector, dict) else point.vector


def _stat_snapshot(memory) -> dict:
    return {"llm": vars(memory.llm.stats).copy(),
            "embedding": vars(memory.embedding_model.stats).copy()}


def _stats_delta(before: dict, after: dict) -> dict:
    return {kind: {key: (value - (before[kind][key] or 0) if isinstance(value, (int, float)) else None)
                   for key, value in values.items()}
            for kind, values in after.items()}


def _token_usage(delta: dict) -> TokenUsage:
    llm = delta["llm"]
    embedding = delta["embedding"]
    input_counts = [0 if llm["requests"] == 0 else llm["input_tokens"],
                    0 if embedding["requests"] == 0 else embedding["input_tokens"]]
    input_tokens = sum(input_counts) if all(value is not None for value in input_counts) else None
    output_tokens = 0 if llm["requests"] == 0 else llm["output_tokens"]
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens,
                      total_tokens=input_tokens + output_tokens
                      if input_tokens is not None and output_tokens is not None else None)


class Mem0Provider(MemoryProvider):
    """Sequential native Mem0 ingestion with evidence based provenance."""

    def __init__(self, config, settings: Mem0Settings | None = None):
        super().__init__(config)
        self.validate_config(config)
        self.settings = settings or load_settings()
        self.collection = collection_for(self.settings, config.evaluation_run_id)
        self.history_path = self.settings.history_directory / f"{self.collection}.sqlite"
        self.memory = None
        self._ready = False
        self._seen: set[str] = set()
        self.document_records: list[dict] = []
        self.memory_sources: dict[str, list[str]] = {}
        self.initialization_seconds: float | None = None
        self.processing_seconds: float = 0.0
        self.last_stats: dict | None = None
        self.progress_callback = None
        self.ingestion_report: dict | None = None
        self._provenance: dict[str, dict] = {}
        self._read_only = False
        self._operation_lock = asyncio.Lock()
        self.last_inspection_summary: dict | None = None
        self.last_search_metrics: dict | None = None

    @classmethod
    async def open_existing_run(cls, run_id: str, *, root: Path = ROOT) -> "Mem0Provider":
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("invalid Mem0 evaluation run ID")
        report_path = root / "results" / f"mem0-recovery-{run_id}.json"
        if not report_path.is_file():
            report_path = root / "results" / f"mem0-{run_id}.json"
        if not report_path.is_file():
            raise ProviderStateError("completed Mem0 run report is unavailable")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        dataset = "novacart-pilot" if "-pilot-" in run_id else "novacart-full"
        settings = load_settings()
        if (report.get("status") != "searchable" or report.get("run_id") != run_id or
                report.get("dataset_id") != dataset or report.get("namespace") != "novacart-project" or
                report.get("collection") != collection_for(settings, run_id) or
                report.get("processed_count") != report.get("planned_count") or
                not isinstance(report.get("documents"), list) or
                len(report["documents"]) != report["processed_count"]):
            raise ProviderStateError("Mem0 run report is incomplete or has a mismatched scope")
        provider = cls(ProviderConfig(provider_name="mem0", evaluation_run_id=run_id,
                                      dataset_id=dataset, namespace="novacart-project"), settings)
        provider.ingestion_report = report
        provider._read_only = True
        for doc in report["documents"]:
            for event in doc.get("events", []):
                if event.get("stored_source_confirmed") and event.get("event") in ("ADD", "UPDATE"):
                    provider._provenance[event["memory_id"]] = doc
        try:
            await provider.initialize(existing=True)
            await provider._validate_persistence()
            return provider
        except BaseException:
            await provider.close()
            raise

    async def _validate_persistence(self) -> None:
        assert self.memory is not None and self.ingestion_report is not None
        expected = self.ingestion_report["persistence"]
        client = self.memory.vector_store.client
        info = await asyncio.to_thread(client.get_collection, self.collection)
        count = await asyncio.to_thread(client.count, self.collection, exact=True)
        vectors = info.config.params.vectors
        dimensions = vectors.size if hasattr(vectors, "size") else vectors[""].size
        if (count.count != expected["vector_count"] or
                dimensions != expected["embedding_dimensions"] or
                count.count != expected["retained_memory_count"]):
            raise ProviderStateError("Mem0 persisted vector count or dimensions differ from completed report")

    @classmethod
    def validate_config(cls, config) -> None:
        if config.provider_name != "mem0":
            raise ValueError("provider identity must be mem0")
        if not RUN_ID.fullmatch(config.evaluation_run_id):
            raise ValueError("invalid Mem0 evaluation run ID")
        expected = "novacart-pilot" if "-pilot-" in config.evaluation_run_id else "novacart-full"
        if config.dataset_id != expected or config.namespace != "novacart-project":
            raise ValueError("Mem0 dataset or project namespace differs from approved scope")

    async def initialize(self, *, existing: bool = False) -> None:
        if self._ready:
            raise ProviderStateError("Mem0 provider is already initialized")
        started = perf_counter()
        qdrant = QdrantClient(host=self.settings.qdrant_host, port=self.settings.qdrant_port,
                              api_key=self.settings.qdrant_key, timeout=180)
        try:
            present = await asyncio.to_thread(qdrant.collection_exists, self.collection)
            if existing:
                if not present or not self.history_path.is_file():
                    raise ProviderStateError("completed Mem0 run storage is unavailable")
            elif present or self.history_path.exists():
                raise ProviderStateError("Mem0 run storage already exists; duplicate ingestion refused")
            self.memory = await asyncio.to_thread(create_memory, self.settings,
                                                   self.collection, self.history_path)
            self._ready = True
            self.initialization_seconds = perf_counter() - started
        except (ProviderStateError, asyncio.CancelledError):
            raise
        except Exception as error:
            raise ProviderError(f"Mem0 initialization failed ({type(error).__name__})") from None
        finally:
            qdrant.close()

    @staticmethod
    def _validate_documents(documents: Sequence[MemoryDocument]) -> list[MemoryDocument]:
        docs = list(documents)
        if not docs or any(not isinstance(doc, MemoryDocument) for doc in docs):
            raise ValueError("documents must be MemoryDocument instances")
        if len({doc.document_id for doc in docs}) != len(docs):
            raise ValueError("documents must be nonempty and have unique IDs")
        if any(not isinstance(doc, MemoryDocument) or not doc.original_timestamp or
               not doc.source_uri.startswith("s3://novacart-sources/") or
               not re.fullmatch(r"[a-f0-9]{64}", (doc.metadata or {}).get("sha256", "")) or
               sha256(doc.content.encode("utf-8")).hexdigest() != doc.metadata["sha256"]
               for doc in docs):
            raise ValueError("documents require approved source URI, timestamp and checksum")
        return sorted(docs, key=lambda doc: (doc.original_timestamp, doc.document_id))

    def _add_one(self, doc: MemoryDocument) -> dict:
        assert self.memory is not None
        started = perf_counter()
        native = self.memory.add(
            doc.content, user_id=self.config.namespace, infer=True,
            metadata={"source_id": doc.document_id, "source_uri": doc.source_uri,
                      "category": doc.category, "original_timestamp": doc.original_timestamp.isoformat(),
                      "sha256": doc.metadata["sha256"],
                      "evaluation_run_id": self.config.evaluation_run_id,
                      "dataset_id": self.config.dataset_id},
        )
        processing = perf_counter() - started
        events = native.get("results") if isinstance(native, dict) else None
        if not isinstance(events, list):
            raise ValueError("Mem0 returned an invalid add result")
        normalized = []
        searchable = None
        for event in events:
            if not isinstance(event, dict):
                raise ValueError("Mem0 returned an invalid memory event")
            kind = str(event.get("event", "UNKNOWN")).upper()
            memory_id = event.get("id")
            if kind in {"ADD", "UPDATE", "DELETE"} and not memory_id:
                raise ValueError("Mem0 memory event lacks an ID")
            evidence = False
            if kind in {"ADD", "UPDATE"}:
                stored = self.memory.get(memory_id)
                evidence = bool(stored and stored.get("metadata", {}).get("source_id") == doc.document_id)
                if not evidence:
                    raise ValueError("Mem0 event lacks matching stored source metadata")
                self.memory_sources.setdefault(memory_id, []).append(doc.document_id)
                if searchable is None:
                    point = self.memory.vector_store.client.retrieve(
                        self.collection, ids=[memory_id], with_vectors=True)
                    if point and len(_dense_vector(point[0])) == self.settings.dimensions:
                        matched = self.memory.vector_store.client.query_points(
                            self.collection, query=_dense_vector(point[0]), limit=5).points
                        if any(str(item.id) == memory_id for item in matched):
                            searchable = perf_counter() - started
            elif kind == "DELETE" and memory_id in self.memory_sources:
                self.memory_sources.pop(memory_id)
            normalized.append({"memory_id": memory_id, "event": kind,
                               "source_id": doc.document_id, "stored_source_confirmed": evidence})
        return {"document_id": doc.document_id, "category": doc.category,
                "original_timestamp": doc.original_timestamp.isoformat(), "source_uri": doc.source_uri,
                "sha256": doc.metadata["sha256"], "status": "processed",
                "native_processing_seconds": processing,
                "time_until_searchable_seconds": searchable,
                "events": normalized,
                "native_no_change": not normalized,
                "retained_memory_contribution": any(e["event"] in {"ADD", "UPDATE"} and
                                                    e["stored_source_confirmed"] for e in normalized)}

    async def ingest(self, documents: Sequence[MemoryDocument]) -> IngestionResult:
        if self._read_only:
            raise ProviderStateError("completed Mem0 runs are read-only")
        if not self._ready or self.memory is None:
            raise ProviderStateError("Mem0 provider is not initialized")
        docs = self._validate_documents(documents)
        if any(doc.document_id in self._seen for doc in docs):
            raise ValueError("document already submitted in this Mem0 run")
        started = perf_counter()
        processed = failed = 0
        for index, doc in enumerate(docs, 1):
            try:
                record = await asyncio.to_thread(self._add_one, doc)
                self.document_records.append(record)
                self._seen.add(doc.document_id)
                processed += 1
            except asyncio.CancelledError:
                raise
            except Exception as error:
                failed += 1
                self.document_records.append({"document_id": doc.document_id,
                                              "status": "failed", "error": type(error).__name__})
                if self.progress_callback:
                    self.progress_callback(self)
                break
            if self.progress_callback:
                self.progress_callback(self)
            stats = _stat_snapshot(self.memory)
            print(f"PROGRESS Mem0 {index}/{len(docs)} elapsed={perf_counter()-started:.1f}s "
                  f"llm_requests={stats['llm']['requests']} embedding_requests={stats['embedding']['requests']} "
                  f"errors={failed}", flush=True)
        self.processing_seconds += perf_counter() - started
        self.last_stats = _stat_snapshot(self.memory)
        status = (IngestionStatus.SEARCHABLE if processed == len(docs) and
                  all(r["time_until_searchable_seconds"] is not None or
                      not r["retained_memory_contribution"] for r in self.document_records[-processed:])
                  else IngestionStatus.PARTIAL if processed else IngestionStatus.FAILED)
        if failed == 0 and processed == len(docs) and status != IngestionStatus.SEARCHABLE:
            status = IngestionStatus.PROCESSING
        usage = self.last_stats
        llm_in, llm_out = usage["llm"]["input_tokens"], usage["llm"]["output_tokens"]
        emb_in = usage["embedding"]["input_tokens"]
        token_usage = TokenUsage(input_tokens=llm_in + emb_in if llm_in is not None and emb_in is not None else None,
                                 output_tokens=llm_out,
                                 total_tokens=llm_in + emb_in + llm_out if None not in (llm_in, emb_in, llm_out) else None)
        duration = perf_counter() - started
        return IngestionResult(provider_name="mem0", document_ids=[d.document_id for d in docs],
                               status=status, duration_seconds=duration,
                               processed_count=processed, failed_count=failed,
                               searchable_duration_seconds=duration if status == IngestionStatus.SEARCHABLE else None,
                               token_usage=token_usage,
                               errors=[r["error"] for r in self.document_records if r["status"] == "failed"] or None,
                               metadata={"collection": self.collection, "history_path": str(self.history_path),
                                         "native_processing_seconds": self.processing_seconds,
                                         "document_contribution_count": sum(r.get("retained_memory_contribution", False) for r in self.document_records)})

    async def search(self, query: str, top_k: int) -> SearchResponse:
        if not self._ready or self.memory is None:
            raise ProviderStateError("Mem0 provider is not initialized")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")
        if type(top_k) is not int or not 1 <= top_k <= self.settings.retrieval_max_top_k:
            raise ValueError(f"top_k must be an integer from 1 to {self.settings.retrieval_max_top_k}")
        async with self._operation_lock:
            before = _stat_snapshot(self.memory)
            started = perf_counter()
            try:
                native = await asyncio.to_thread(self.memory.search, query.strip(), top_k=top_k,
                                                  filters={"user_id": self.config.namespace},
                                                  threshold=0.1)
                rows = native.get("results") if isinstance(native, dict) else None
                if not isinstance(rows, list):
                    raise ValueError("invalid native Mem0 search response")
                results = []
                for row in rows:
                    if not isinstance(row, dict) or not row.get("id") or not isinstance(row.get("memory"), str):
                        raise ValueError("invalid native Mem0 search result")
                    metadata = row.get("metadata") or {}
                    if (metadata.get("evaluation_run_id") != self.config.evaluation_run_id or
                            metadata.get("dataset_id") != self.config.dataset_id or
                            row.get("user_id") != self.config.namespace):
                        raise ProviderStateError("Mem0 search returned a result outside the selected run")
                    doc = self._provenance.get(str(row["id"]))
                    refs = None
                    if (doc and metadata.get("source_id") == doc["document_id"] and
                            metadata.get("source_uri") == doc["source_uri"]):
                        refs = [SourceReference(document_id=doc["document_id"], source_uri=doc["source_uri"])]
                    timestamp = row.get("created_at")
                    results.append(SearchResult(memory_id=str(row["id"]), content=row["memory"],
                                                rank=len(results)+1, score=row.get("score"),
                                                source_references=refs, timestamp=timestamp,
                                                metadata={"native_metadata": metadata}))
                after = _stat_snapshot(self.memory)
                delta = _stats_delta(before, after)
                usage = _token_usage(delta)
                duration = perf_counter()-started
                metrics = {"evaluation_run_id": self.config.evaluation_run_id,
                           "strategy": "mem0_native_search", "requested_top_k": top_k,
                           "native_threshold": 0.1, "duration_seconds": duration,
                           "returned_count": len(results),
                           "initialization_seconds": self.initialization_seconds,
                           "retrieved_context_characters": sum(len(r.content) for r in results),
                           "retrieved_source_ids": sorted({ref.document_id for r in results
                                                           for ref in r.source_references or [] if ref.document_id}),
                           "requests": delta, "errors": []}
                self.last_search_metrics = metrics
                return SearchResponse(query=query.strip(), provider_name="mem0", results=results,
                                      duration_seconds=duration,
                                      token_usage=usage, native_metadata=metrics)
            except asyncio.CancelledError:
                raise
            except ProviderStateError:
                self.last_search_metrics = {"evaluation_run_id": self.config.evaluation_run_id,
                                            "strategy": "mem0_native_search", "requested_top_k": top_k,
                                            "duration_seconds": perf_counter()-started,
                                            "requests": _stats_delta(before, _stat_snapshot(self.memory)),
                                            "errors": ["ProviderStateError"]}
                raise
            except BedrockError as error:
                self.last_search_metrics = {"evaluation_run_id": self.config.evaluation_run_id,
                                            "strategy": "mem0_native_search", "requested_top_k": top_k,
                                            "duration_seconds": perf_counter()-started,
                                            "requests": _stats_delta(before, _stat_snapshot(self.memory)),
                                            "errors": [f"BedrockError:{error.code}"]}
                raise ProviderError(f"Mem0 search failed (BedrockError: {error.code})") from None
            except Exception as error:
                self.last_search_metrics = {"evaluation_run_id": self.config.evaluation_run_id,
                                            "strategy": "mem0_native_search", "requested_top_k": top_k,
                                            "duration_seconds": perf_counter()-started,
                                            "requests": _stats_delta(before, _stat_snapshot(self.memory)),
                                            "errors": [type(error).__name__]}
                raise ProviderError(f"Mem0 search failed ({type(error).__name__})") from None

    async def inspect(self) -> MemoryInspection:
        if not self._ready or self.memory is None:
            raise ProviderStateError("Mem0 provider is not initialized")
        if self.ingestion_report is None:
            raise ProviderStateError("inspection requires a completed run report")
        async with self._operation_lock:
            before = _stat_snapshot(self.memory)
            try:
                points = await asyncio.to_thread(self._scroll_all)
                history = await asyncio.to_thread(self._read_history)
                if _stat_snapshot(self.memory) != before:
                    raise ProviderStateError("inspection unexpectedly invoked a model")
                records = []
                sources = set()
                by_id = {}
                for event in history:
                    by_id.setdefault(event["memory_id"], []).append(event)
                for point in points:
                    payload = point.payload or {}
                    if (payload.get("evaluation_run_id") != self.config.evaluation_run_id or
                            payload.get("dataset_id") != self.config.dataset_id or
                            payload.get("user_id") != self.config.namespace):
                        raise ProviderStateError("persisted memory has a mismatched scope")
                    doc = self._provenance.get(str(point.id))
                    source = None
                    if doc and payload.get("source_id") == doc["document_id"] and payload.get("source_uri") == doc["source_uri"]:
                        source = {"document_id": doc["document_id"], "source_uri": doc["source_uri"]}
                        sources.add(doc["document_id"])
                    records.append({"record_type": "memory", "memory_id": str(point.id),
                                    "content": payload.get("data"), "source_reference": source,
                                    "created_at": payload.get("created_at"),
                                    "updated_at": payload.get("updated_at"),
                                    "original_timestamp": payload.get("original_timestamp"),
                                    "metadata": payload, "history": by_id.get(str(point.id), [])})
                expected = self.ingestion_report["persistence"]
                if len(points) != expected["retained_memory_count"]:
                    raise ProviderStateError("retained memory count differs from completed report")
                if len(sources) != expected["retained_source_count"]:
                    raise ProviderStateError("retained source coverage differs from completed report")
                summary = {"record_type": "summary", "run_id": self.config.evaluation_run_id,
                           "dataset_id": self.config.dataset_id, "collection": self.collection,
                           "retained_memory_count": len(points), "vector_count": len(points),
                           "embedding_dimensions": self.settings.dimensions,
                           "source_document_coverage": len(sources),
                           "processed_document_count": self.ingestion_report["processed_count"],
                           "sources_without_retained_memories": expected["processed_without_retained_memory"],
                           "history_event_count": len(history),
                           "history_event_distribution": {kind: sum(e["event"] == kind for e in history)
                                                          for kind in ("ADD", "UPDATE", "DELETE")},
                           "graph_inspection": "N/A (unsupported)"}
                self.last_inspection_summary = summary
                refs = [SourceReference(document_id=doc["document_id"], source_uri=doc["source_uri"])
                        for doc in self.ingestion_report["documents"] if doc["document_id"] in sources]
                return MemoryInspection(capabilities=ProviderCapabilities(memory_metadata=True,
                                                                          source_references=True),
                                        memory_metadata=[summary, *records], source_references=refs)
            except asyncio.CancelledError:
                raise
            except ProviderStateError:
                raise
            except Exception as error:
                raise ProviderError(f"Mem0 inspection failed ({type(error).__name__})") from None

    def _scroll_all(self):
        points, offset = [], None
        while True:
            page, offset = self.memory.vector_store.client.scroll(
                self.collection, limit=100, offset=offset, with_payload=True, with_vectors=False)
            points.extend(page)
            if offset is None:
                return points

    def _read_history(self):
        uri = self.history_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in connection.execute(
                "SELECT id, memory_id, old_memory, new_memory, event, created_at, updated_at, is_deleted, actor_id, role FROM history ORDER BY id")]
        finally:
            connection.close()

    async def _reset_scope(self, scope) -> ResetResult:
        return ResetResult(provider_name="mem0", scope=scope, status=ResetStatus.UNSUPPORTED,
                           details="Completed Mem0 runs are retained for evaluation")

    async def health_check(self) -> HealthCheckResult:
        started = perf_counter()
        try:
            qdrant = QdrantClient(host=self.settings.qdrant_host, port=self.settings.qdrant_port,
                                  api_key=self.settings.qdrant_key, timeout=15)
            try:
                await asyncio.to_thread(qdrant.get_collections)
            finally:
                qdrant.close()
            storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
            try:
                if not await asyncio.to_thread(storage.bucket_exists, storage.config.source_bucket):
                    raise RuntimeError("source bucket unavailable")
            finally:
                storage.close()
            return HealthCheckResult(provider_name="mem0", status=HealthStatus.HEALTHY,
                                     details="Qdrant and SeaweedFS available; Bedrock credentials configured",
                                     duration_seconds=perf_counter()-started)
        except Exception as error:
            return HealthCheckResult(provider_name="mem0", status=HealthStatus.UNAVAILABLE,
                                     details=f"backend check failed ({type(error).__name__})",
                                     duration_seconds=perf_counter()-started)

    async def close(self) -> None:
        if self.memory is not None:
            await asyncio.to_thread(self.memory.close)
            self.memory.vector_store.client.close()
            self.memory.llm.client.close()
            self.memory.embedding_model.client.close()
            self.memory = None
        self._ready = False
