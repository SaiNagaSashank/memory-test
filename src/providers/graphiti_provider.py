"""Graphiti 0.32.1 native episode ingestion for isolated NovaCart runs."""

import asyncio
import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters

from graphiti_core.nodes import EpisodeType

from src.storage import SeaweedFSClient, StorageConfig

from .base import MemoryProvider, ProviderError, ProviderStateError
from .graphiti_config import ROOT, GraphitiSettings, create_graphiti, load_settings
from .models import (HealthCheckResult, HealthStatus, IngestionResult, IngestionStatus,
                     MemoryDocument, MemoryInspection, ProviderCapabilities, ResetResult,
                     ResetStatus, SearchResponse, SearchResult, SourceReference, TokenUsage,
                     GraphEntity, GraphRelationship)

RUN_ID = re.compile(r"graphiti-(?:pilot|full)-[0-9]{8}-[a-f0-9]{8,32}\Z")


def _date(value):
    if value is None:
        return None
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return parsed.astimezone(timezone.utc)


def _iso(value):
    return _date(value).isoformat() if value is not None else None


def _refs(ids, sources):
    return [SourceReference(document_id=sources[e]["document_id"], source_uri=sources[e]["source_uri"])
            for e in ids if e in sources]


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (datetime,)) or (hasattr(value, "iso_format") and hasattr(value, "to_native")):
        return _iso(value)
    return value


def _temporal_status(valid_at, invalid_at, reference=None):
    reference = reference or datetime.now(timezone.utc)
    start, end = _date(valid_at), _date(invalid_at)
    if start is None:
        return "unknown"
    return "current" if start <= reference and (end is None or reference < end) else "historical"


def _metrics(graph) -> dict:
    return {"llm": vars(graph.llm_client.metrics).copy(),
            "embedding": vars(graph.embedder.metrics).copy()}


def _token_usage(stats: dict) -> TokenUsage:
    llm, embedding = stats["llm"], stats["embedding"]
    inputs = (0 if llm["requests"] == 0 else llm["input_tokens"],
              0 if embedding["requests"] == 0 else embedding["input_tokens"])
    input_tokens = sum(inputs) if all(x is not None for x in inputs) else None
    output_tokens = 0 if llm["requests"] == 0 else llm["output_tokens"]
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
        self._read_only = False
        self._source_by_episode: dict[str, dict] = {}
        self._search_lock = asyncio.Lock()

    @classmethod
    def open_existing_run(cls, run_id: str, *, report_root: Path = ROOT,
                          settings: GraphitiSettings | None = None):
        from .models import ProviderConfig
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("invalid Graphiti run ID")
        dataset = "novacart-pilot" if "-pilot-" in run_id else "novacart-full"
        path = report_root / "results" / f"graphiti-{run_id}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        docs = report.get("documents")
        expected = 6 if dataset == "novacart-pilot" else 71
        if (report.get("provider") != "graphiti" or report.get("run_id") != run_id
                or report.get("namespace") != run_id or report.get("dataset_id") != dataset
                or report.get("status") != "searchable" or report.get("planned_count") != expected
                or report.get("processed_count") != expected or not isinstance(docs, list)
                or len(docs) != expected or any(d.get("status") != "processed" for d in docs)
                or [d.get("document_id") for d in docs] != report.get("ingestion_order")
                or len({d.get("episode_id") for d in docs}) != expected):
            raise ValueError("Graphiti run report is incomplete or invalid")
        provider = cls(ProviderConfig(provider_name="graphiti", evaluation_run_id=run_id,
                                      dataset_id=dataset, namespace=run_id), settings)
        provider._read_only = True
        provider._source_by_episode = {d["episode_id"]: d for d in docs}
        return provider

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
            if self._read_only:
                episodes = await self._query(
                    "MATCH (n:Episodic {group_id:$group}) RETURN n.uuid AS uuid, n.name AS name, "
                    "n.content AS content, n.source_description AS source_description, n.valid_at AS valid_at",
                    group=self.config.namespace)
                if {e["uuid"] for e in episodes} != set(self._source_by_episode):
                    raise ProviderStateError("persisted episodes differ from completed report")
                for episode in episodes:
                    source = self._source_by_episode[episode["uuid"]]
                    if (episode["name"] != source["document_id"] or
                            sha256((episode["content"] or "").encode()).hexdigest() != source["sha256"] or
                            source["source_uri"] not in (episode["source_description"] or "") or
                            _date(episode["valid_at"]) != _date(source["original_timestamp"])):
                        raise ProviderStateError("persisted episode provenance differs from report")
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
        if self._read_only:
            raise ProviderStateError("completed Graphiti runs are read only")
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

    async def search(self, query: str, top_k: int, *, strategy: str = "edge_hybrid_rrf",
                     as_of: datetime | None = None) -> SearchResponse:
        if not self._ready or self.graph is None:
            raise ProviderStateError("Graphiti provider is not initialized")
        if not query.strip() or not 1 <= top_k <= 100:
            raise ValueError("query must be nonblank and top_k must be between 1 and 100")
        if strategy not in {"edge_hybrid_rrf", "current_valid", "valid_at"}:
            raise ValueError("unsupported Graphiti retrieval strategy")
        if strategy == "valid_at" and (as_of is None or as_of.tzinfo is None):
            raise ValueError("valid_at requires a timezone-aware reference time")
        if strategy != "valid_at" and as_of is not None:
            raise ValueError("reference time is only supported with valid_at")
        reference = datetime.now(timezone.utc) if strategy == "current_valid" else as_of
        filters = SearchFilters()
        if reference is not None:
            filters = SearchFilters(
                valid_at=[[DateFilter(date=reference, comparison_operator=ComparisonOperator.less_than_equal)]],
                invalid_at=[[DateFilter(comparison_operator=ComparisonOperator.is_null)],
                            [DateFilter(date=reference, comparison_operator=ComparisonOperator.greater_than)]])
        async with self._search_lock:
            started = perf_counter()
            before = _metrics(self.graph)
            try:
                config = EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True)
                config.limit = top_k
                native = await self.graph.search_(query, config=config,
                                                  group_ids=[self.config.namespace], search_filter=filters)
                if any(edge.group_id != self.config.namespace for edge in native.edges):
                    raise ProviderError("Graphiti returned evidence outside selected group")
                results = []
                for rank, edge in enumerate(native.edges[:top_k], 1):
                    ids = list(edge.episodes or [])
                    refs = [SourceReference(document_id=self._source_by_episode[e]["document_id"],
                                            source_uri=self._source_by_episode[e]["source_uri"])
                            for e in ids if e in self._source_by_episode]
                    score = (native.edge_reranker_scores[rank-1]
                             if rank <= len(native.edge_reranker_scores) else None)
                    results.append(SearchResult(memory_id=edge.uuid, content=edge.fact or "",
                                                score=score, rank=rank, source_references=refs,
                                                timestamp=_date(edge.valid_at), metadata={
                                                    "name": edge.name, "source_node_id": edge.source_node_uuid,
                                                    "target_node_id": edge.target_node_uuid,
                                                    "source_episode_ids": ids,
                                                    "source_episodes": [{"episode_id": e,
                                                                         "document_id": self._source_by_episode[e]["document_id"],
                                                                         "source_uri": self._source_by_episode[e]["source_uri"],
                                                                         "original_timestamp": self._source_by_episode[e]["original_timestamp"]}
                                                                        for e in ids if e in self._source_by_episode],
                                                    "valid_at": _iso(edge.valid_at),
                                                    "invalid_at": _iso(edge.invalid_at),
                                                    "expired_at": _iso(edge.expired_at),
                                                    "created_at": _iso(edge.created_at)}))
                after = _metrics(self.graph)
                delta = {kind: {key: (after[kind][key] - before[kind][key]
                                      if isinstance(after[kind][key], (int, float))
                                      and isinstance(before[kind][key], (int, float)) else
                                      after[kind][key] if isinstance(after[kind][key], (int, float))
                                      and before[kind][key] is None else None)
                                for key in after[kind]} for kind in after}
                invalidated = sum(r.metadata["invalid_at"] is not None for r in results)
                current = sum(_temporal_status(r.metadata["valid_at"], r.metadata["invalid_at"]) == "current"
                              for r in results)
                return SearchResponse(query=query, provider_name="graphiti", results=results,
                                      duration_seconds=perf_counter()-started,
                                      token_usage=_token_usage(delta), native_metadata={
                                          "run_id": self.config.evaluation_run_id, "strategy": strategy,
                                          "temporal_filter": "native" if reference else "none",
                                          "reference_time": _iso(reference), "requested_count": top_k,
                                          "returned_count": len(results),
                                          "cold_initialization_seconds": self.initialization_seconds,
                                          "llm_requests": delta["llm"]["requests"],
                                          "embedding_requests": delta["embedding"]["requests"],
                                          "llm_throttles": delta["llm"]["throttles"],
                                          "embedding_throttles": delta["embedding"]["throttles"],
                                          "llm_retries": delta["llm"]["retries"],
                                          "embedding_retries": delta["embedding"]["retries"],
                                          "pacing_wait_seconds": sum(delta[k]["pacing_wait_seconds"] or 0 for k in delta),
                                          "retry_wait_seconds": sum(delta[k]["retry_wait_seconds"] or 0 for k in delta)
                                          if all(delta[k]["retry_wait_seconds"] is not None for k in delta) else None,
                                          "context_characters": sum(len(r.content) for r in results),
                                          "invalidated_result_count": invalidated,
                                          "current_result_count": current,
                                          "unknown_temporal_result_count": len(results)-current-sum(
                                              _temporal_status(r.metadata["valid_at"], r.metadata["invalid_at"]) == "historical"
                                              for r in results)})
            except (ValueError, ProviderError):
                raise
            except Exception as error:
                raise ProviderError(f"Graphiti retrieval failed ({type(error).__name__})") from None

    async def inspect(self) -> MemoryInspection:
        if not self._ready or self.graph is None:
            raise ProviderStateError("Graphiti provider is not initialized")
        group = self.config.namespace
        nodes = await self._query(
            "MATCH (n {group_id:$group}) RETURN n.uuid AS uuid, labels(n) AS labels, "
            "properties(n) AS props, size(coalesce(n.name_embedding,[])) AS dimensions",
            group=group)
        edges = await self._query(
            "MATCH (a {group_id:$group})-[e]->(b {group_id:$group}) "
            "RETURN a.uuid AS source, b.uuid AS target, type(e) AS kind, "
            "elementId(e) AS element_id, properties(e) AS props, "
            "size(coalesce(e.fact_embedding,[])) AS dimensions", group=group)
        cross = await self._query(
            "MATCH (a {group_id:$group})-[e]-(b) "
            "WHERE b.group_id IS NULL OR b.group_id <> $group RETURN count(e) AS count", group=group)
        if cross[0]["count"]:
            raise ProviderError("Graphiti graph has cross-group relationships")
        node_ids = {n["uuid"] for n in nodes}
        if any(e["source"] not in node_ids or e["target"] not in node_ids for e in edges):
            raise ProviderError("Graphiti graph contains dangling scoped edges")
        mentions = {}
        for edge in edges:
            if edge["kind"] == "MENTIONS":
                mentions.setdefault(edge["target"], set()).add(edge["source"])
        entities = []
        episodes = []
        for row in nodes:
            props = row["props"]
            episode = "Episodic" in row["labels"]
            ids = [row["uuid"]] if episode else sorted(mentions.get(row["uuid"], set()))
            source = self._source_by_episode.get(row["uuid"]) if episode else None
            if episode:
                episodes.append({"episode_id": row["uuid"], "document_id": source.get("document_id") if source else None,
                                 "source_uri": source.get("source_uri") if source else None,
                                 "original_timestamp": source.get("original_timestamp") if source else _iso(props.get("valid_at")),
                                 "category": source.get("category") if source else None,
                                 "sha256": source.get("sha256") if source else None,
                                 "source_description": props.get("source_description")})
            entities.append(GraphEntity(entity_id=row["uuid"], name=props.get("name"),
                                        labels=row["labels"], timestamp=_date(props.get("valid_at") if episode else props.get("created_at")),
                                        source_references=_refs(ids, self._source_by_episode),
                                        metadata={"kind": "episode" if episode else "entity",
                                                  "properties": {k: _jsonable(v) for k, v in props.items()
                                                                 if k not in {"content", "name_embedding", "embedding"}},
                                                  "source_episode_ids": ids, "vector_dimensions": row["dimensions"]}))
        relationships = []
        for row in edges:
            props = row["props"]
            semantic = row["kind"] == "RELATES_TO"
            ids = list(props.get("episodes") or []) if semantic else [row["source"]] if row["kind"] == "MENTIONS" else []
            relationships.append(GraphRelationship(
                relationship_id=props.get("uuid") or row["element_id"], source_entity_id=row["source"],
                target_entity_id=row["target"], relation_type=row["kind"],
                timestamp=_date(props.get("created_at")), source_references=_refs(ids, self._source_by_episode),
                metadata={"classification": "semantic" if semantic else "structural",
                          "name": props.get("name"), "fact": props.get("fact"),
                          "source_episode_ids": ids, "created_at": _iso(props.get("created_at")),
                          "valid_at": _iso(props.get("valid_at")), "invalid_at": _iso(props.get("invalid_at")),
                          "expired_at": _iso(props.get("expired_at")),
                          "temporal_status": _temporal_status(props.get("valid_at"), props.get("invalid_at")) if semantic else None,
                          "vector_dimensions": row["dimensions"]}))
        semantic_edges = [e for e in relationships if e.metadata["classification"] == "semantic"]
        structural_edges = [e for e in relationships if e.metadata["classification"] == "structural"]
        summary = {"episode_count": len(episodes),
                   "semantic_entity_count": sum("Entity" in n.labels for n in entities),
                   "semantic_relationship_count": len(semantic_edges),
                   "structural_relationship_count": len(structural_edges),
                   "structural_relationship_types": {kind: sum(e.relation_type == kind for e in structural_edges)
                                                     for kind in sorted({e.relation_type for e in structural_edges})},
                   "stored_vector_count": sum(n.metadata["vector_dimensions"] > 0 for n in entities)
                   + sum(e.metadata["vector_dimensions"] > 0 for e in semantic_edges),
                   "vector_dimensions": sorted({d for d in [*(n.metadata["vector_dimensions"] for n in entities),
                                                         *(e.metadata["vector_dimensions"] for e in semantic_edges)] if d}),
                   "source_provenance_coverage": sum(e["source_uri"] is not None for e in episodes),
                   "invalidated_relationship_count": sum(e.metadata["invalid_at"] is not None for e in semantic_edges),
                   "current_relationship_count": sum(e.metadata["temporal_status"] == "current" for e in semantic_edges),
                   "historical_relationship_count": sum(e.metadata["temporal_status"] == "historical" for e in semantic_edges)}
        return MemoryInspection(capabilities=ProviderCapabilities(graph_entities=True, graph_relationships=True,
                                  memory_metadata=True, source_references=True), entities=entities,
                                relationships=relationships, memory_metadata=[{"summary": summary}, *episodes],
                                source_references=_refs(self._source_by_episode, self._source_by_episode))

    def graph_export(self, inspection: MemoryInspection, *, entity: str | None = None,
                     relationship_type: str | None = None, temporal_status: str | None = None) -> dict:
        if temporal_status not in {None, "current", "historical", "unknown"}:
            raise ValueError("invalid temporal status")
        all_nodes = inspection.entities or []
        all_edges = inspection.relationships or []
        chosen = [e for e in all_edges if (relationship_type is None or e.relation_type == relationship_type)
                  and (temporal_status is None or e.metadata.get("temporal_status") == temporal_status)]
        if entity:
            matching = {n.entity_id for n in all_nodes if n.entity_id == entity or n.name == entity}
            chosen = [e for e in chosen if e.source_entity_id in matching or e.target_entity_id in matching]
        ids = {v for e in chosen for v in (e.source_entity_id, e.target_entity_id)}
        if not any((entity, relationship_type, temporal_status)):
            ids = {n.entity_id for n in all_nodes}
        nodes = [n.model_dump(mode="json") for n in all_nodes if n.entity_id in ids]
        edges = [e.model_dump(mode="json") for e in chosen]
        if any(e["source_entity_id"] not in ids or e["target_entity_id"] not in ids for e in edges):
            raise ProviderError("export contains an edge without a node")
        return {"run_id": self.config.evaluation_run_id, "group_id": self.config.namespace,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "summary": inspection.memory_metadata[0]["summary"],
                "displayed_counts": {"nodes": len(nodes), "edges": len(edges)},
                "filters": {"entity": entity, "relationship_type": relationship_type,
                            "temporal_status": temporal_status}, "nodes": nodes, "edges": edges}

    async def _reset_scope(self, scope) -> ResetResult:
        if not self._ready or self.graph is None:
            raise ProviderStateError("Graphiti provider is not initialized")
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
