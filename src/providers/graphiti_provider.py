"""Graphiti 0.32.1 native episode ingestion for isolated NovaCart runs."""

import asyncio
import re
from collections.abc import Sequence
from hashlib import sha256
from time import perf_counter

from graphiti_core.nodes import EpisodeType

from src.storage import SeaweedFSClient, StorageConfig

from .base import MemoryProvider, ProviderError, ProviderStateError
from .graphiti_config import ROOT, GraphitiSettings, create_graphiti, load_settings
from .models import (HealthCheckResult, HealthStatus, IngestionResult, IngestionStatus,
                     MemoryDocument, MemoryInspection, ProviderCapabilities, ResetResult,
                     ResetStatus, SearchResponse, TokenUsage)

RUN_ID = re.compile(r"graphiti-(?:pilot|full)-[0-9]{8}-[a-f0-9]{8,32}\Z")


def _metrics(graph) -> dict:
    return {"llm": vars(graph.llm_client.metrics).copy(),
            "embedding": vars(graph.embedder.metrics).copy()}


def _token_usage(stats: dict) -> TokenUsage:
    llm, embedding = stats["llm"], stats["embedding"]
    inputs = (llm["input_tokens"], embedding["input_tokens"])
    input_tokens = sum(inputs) if all(x is not None for x in inputs) else None
    output_tokens = llm["output_tokens"]
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens,
                      total_tokens=input_tokens + output_tokens
                      if input_tokens is not None and output_tokens is not None else None)


class GraphitiProvider(MemoryProvider):
    """One complete source document per native Graphiti episode, sequentially."""

    def __init__(self, config, settings: GraphitiSettings | None = None):
        super().__init__(config)
        self.validate_config(config)
        self.settings = settings or load_settings()
        self.graph = None
        self._ready = False
        self._seen: set[str] = set()
        self.document_records: list[dict] = []
        self.initialization_seconds: float | None = None
        self.processing_seconds = 0.0
        self.last_stats: dict | None = None
        self.progress_callback = None

    @classmethod
    def validate_config(cls, config) -> None:
        if config.provider_name != "graphiti" or not RUN_ID.fullmatch(config.evaluation_run_id):
            raise ValueError("invalid Graphiti provider or evaluation run ID")
        dataset = "novacart-pilot" if "-pilot-" in config.evaluation_run_id else "novacart-full"
        if config.dataset_id != dataset or config.namespace != config.evaluation_run_id:
            raise ValueError("Graphiti dataset and group must identify the same isolated run")

    async def _query(self, cypher: str, **params) -> list[dict]:
        rows, _, _ = await self.graph.driver.execute_query(cypher, params=params, routing_="r")
        return [row.data() for row in rows]

    async def initialize(self, *, existing: bool = False) -> None:
        if self._ready:
            raise ProviderStateError("Graphiti provider is already initialized")
        started = perf_counter()
        try:
            self.graph = create_graphiti(self.settings)
            await self.graph.driver.health_check()
            records = await self._query(
                "MATCH (n {group_id:$group}) RETURN count(n) AS count", group=self.config.namespace)
            count = records[0]["count"]
            if (existing and count == 0) or (not existing and count != 0):
                raise ProviderStateError("Graphiti run graph is missing or already exists")
            self._ready = True
            self.initialization_seconds = perf_counter() - started
        except ProviderStateError:
            raise
        except Exception as error:
            raise ProviderError(f"Graphiti initialization failed ({type(error).__name__})") from None

    @staticmethod
    def _validate_documents(documents: Sequence[MemoryDocument]) -> list[MemoryDocument]:
        docs = list(documents)
        if not docs or any(not isinstance(doc, MemoryDocument) for doc in docs):
            raise ValueError("Graphiti ingestion requires approved MemoryDocument instances")
        if len({doc.document_id for doc in docs}) != len(docs):
            raise ValueError("Graphiti documents must have unique IDs")
        for doc in docs:
            checksum = (doc.metadata or {}).get("sha256")
            if (not doc.original_timestamp or not doc.source_uri.startswith("s3://novacart-sources/")
                    or not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum)
                    or sha256(doc.content.encode("utf-8")).hexdigest() != checksum):
                raise ValueError("Graphiti document source, timestamp or checksum is invalid")
        return sorted(docs, key=lambda doc: (doc.original_timestamp, doc.document_id))

    async def ingest(self, documents: Sequence[MemoryDocument]) -> IngestionResult:
        if not self._ready or self.graph is None:
            raise ProviderStateError("Graphiti provider is not initialized")
        docs = self._validate_documents(documents)
        if any(doc.document_id in self._seen for doc in docs):
            raise ValueError("document already submitted in this Graphiti run")
        started = perf_counter()
        processed = failed = 0
        for index, doc in enumerate(docs, 1):
            found = await self._query(
                "MATCH (n:Episodic {group_id:$group, name:$name}) RETURN n.uuid AS uuid",
                group=self.config.namespace, name=doc.document_id)
            if found:
                raise ProviderStateError("Graphiti source episode already exists; duplicate refused")
            episode_started = perf_counter()
            try:
                result = await self.graph.add_episode(
                    name=doc.document_id, episode_body=doc.content,
                    source_description=f"NovaCart {doc.category} source {doc.document_id}; {doc.source_uri}",
                    reference_time=doc.original_timestamp, source=EpisodeType.text,
                    group_id=self.config.namespace)
                persisted = await self._query(
                    "MATCH (n:Episodic {uuid:$uuid, group_id:$group}) "
                    "RETURN n.uuid AS uuid, n.valid_at AS valid_at, n.name AS name",
                    uuid=result.episode.uuid, group=self.config.namespace)
                if len(persisted) != 1 or persisted[0]["name"] != doc.document_id:
                    raise ValueError("Graphiti episode persistence could not be confirmed")
                record = {"document_id": doc.document_id, "status": "processed",
                          "episode_id": result.episode.uuid, "episode_name": doc.document_id,
                          "category": doc.category, "source_uri": doc.source_uri,
                          "sha256": doc.metadata["sha256"],
                          "original_timestamp": doc.original_timestamp.isoformat(),
                          "persisted_reference_time": str(persisted[0]["valid_at"]),
                          "episode_processing_seconds": perf_counter() - episode_started,
                          "time_until_episode_persisted_seconds": perf_counter() - episode_started,
                          "returned_entity_count": len(result.nodes),
                          "returned_relationship_count": len(result.edges)}
                self.document_records.append(record)
                self._seen.add(doc.document_id)
                processed += 1
            except asyncio.CancelledError:
                raise
            except Exception as error:
                failed = 1
                self.document_records.append({"document_id": doc.document_id,
                                              "status": "failed", "error": type(error).__name__})
            if self.progress_callback:
                self.progress_callback(self)
            stats = _metrics(self.graph)
            print(f"PROGRESS Graphiti {index}/{len(docs)} source={doc.document_id} "
                  f"elapsed={perf_counter()-started:.1f}s llm_requests={stats['llm']['requests']} "
                  f"embedding_requests={stats['embedding']['requests']} "
                  f"retries={stats['llm']['retries']+stats['embedding']['retries']} "
                  f"errors={failed}", flush=True)
            if failed:
                break
        self.processing_seconds += perf_counter() - started
        self.last_stats = _metrics(self.graph)
        status = (IngestionStatus.SEARCHABLE if processed == len(docs) and not failed
                  else IngestionStatus.PARTIAL if processed else IngestionStatus.FAILED)
        duration = perf_counter() - started
        return IngestionResult(provider_name="graphiti", document_ids=[doc.document_id for doc in docs],
                               status=status, duration_seconds=duration,
                               processed_count=processed, failed_count=failed,
                               searchable_duration_seconds=duration
                               if status == IngestionStatus.SEARCHABLE else None,
                               token_usage=_token_usage(self.last_stats),
                               errors=[row["error"] for row in self.document_records if row["status"] == "failed"] or None,
                               metadata={"group_id": self.config.namespace,
                                         "native_episode_count": processed,
                                         "native_processing_seconds": self.processing_seconds})

    async def search(self, query: str, top_k: int) -> SearchResponse:
        raise ProviderError("Graphiti retrieval adapter is scheduled for Step 4.5.3")

    async def inspect(self) -> MemoryInspection:
        return MemoryInspection(capabilities=ProviderCapabilities())

    async def _reset_scope(self, scope) -> ResetResult:
        return ResetResult(provider_name="graphiti", scope=scope, status=ResetStatus.UNSUPPORTED,
                           details="completed evaluation graphs are retained")

    async def health_check(self) -> HealthCheckResult:
        started = perf_counter()
        try:
            if not self._ready or self.graph is None:
                raise ProviderStateError("Graphiti provider is not initialized")
            await self.graph.driver.health_check()
            storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
            try:
                exists = await asyncio.to_thread(storage.bucket_exists, storage.config.source_bucket)
            finally:
                storage.close()
            if not exists:
                raise RuntimeError("source bucket unavailable")
            return HealthCheckResult(provider_name="graphiti", status=HealthStatus.HEALTHY,
                                     details="dedicated Neo4j and SeaweedFS source bucket available",
                                     duration_seconds=perf_counter()-started)
        except Exception as error:
            return HealthCheckResult(provider_name="graphiti", status=HealthStatus.UNAVAILABLE,
                                     details=f"backend check failed ({type(error).__name__})",
                                     duration_seconds=perf_counter()-started)

    async def close(self) -> None:
        if self.graph is not None:
            await self.graph.close()
            self.graph.llm_client.client.close()
            self.graph.embedder.client.close()
            self.graph = None
        self._ready = False
