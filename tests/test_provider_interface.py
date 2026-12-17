"""Step 4.1 contract tests with a local in-memory adapter."""

import asyncio
from collections.abc import Sequence
from datetime import datetime, timezone
from time import perf_counter

import pytest
from pydantic import ValidationError

from src.providers import (
    DuplicateProviderError,
    GraphEntity,
    GraphRelationship,
    HealthCheckResult,
    HealthStatus,
    IngestionResult,
    IngestionStatus,
    MemoryDocument,
    MemoryInspection,
    MemoryProvider,
    MemoryScope,
    ProviderCapabilities,
    ProviderConfig,
    ProviderError,
    ProviderRegistry,
    ProviderStateError,
    ResetResult,
    ResetStatus,
    ScopeIsolationError,
    SearchResponse,
    SearchResult,
    SourceReference,
    TokenUsage,
    UnknownProviderError,
    get_provider,
    provider_registry,
)


class InMemoryProvider(MemoryProvider):
    storage: dict[MemoryScope, dict[str, MemoryDocument]] = {}

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.connected = False

    @classmethod
    def validate_config(cls, config: ProviderConfig) -> None:
        if not isinstance(config.backend_config.get("supports_scoped_reset", True), bool):
            raise ValueError("supports_scoped_reset must be boolean")

    async def initialize(self) -> None:
        self.storage.setdefault(self.config.scope, {})
        self.connected = True

    def _documents(self) -> dict[str, MemoryDocument]:
        if not self.connected:
            raise ProviderStateError("provider is closed")
        return self.storage[self.config.scope]

    async def ingest(self, documents: Sequence[MemoryDocument]) -> IngestionResult:
        started = perf_counter()
        stored = self._documents()
        document_ids = [document.document_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("duplicate input document IDs")
        stored.update((document.document_id, document) for document in documents)
        searchable_after = perf_counter() - started
        return IngestionResult(
            provider_name=self.config.provider_name,
            document_ids=document_ids,
            status=IngestionStatus.SEARCHABLE,
            duration_seconds=searchable_after,
            searchable_duration_seconds=searchable_after,
            processed_count=len(documents),
            failed_count=0,
        )

    async def search(self, query: str, top_k: int) -> SearchResponse:
        if not query.strip() or type(top_k) is not int or top_k <= 0:
            raise ValueError("search requires a query and a positive integer top_k")
        started = perf_counter()
        matches = [doc for doc in self._documents().values() if query in doc.content][:top_k]
        return SearchResponse(
            query=query,
            provider_name=self.config.provider_name,
            duration_seconds=perf_counter() - started,
            results=[
                SearchResult(
                    content=doc.content,
                    rank=rank,
                    timestamp=doc.original_timestamp,
                    source_references=[
                        SourceReference(document_id=doc.document_id, source_uri=doc.source_uri)
                    ],
                )
                for rank, doc in enumerate(matches, start=1)
            ],
        )

    async def inspect(self) -> MemoryInspection:
        stored = self._documents()
        return MemoryInspection(
            capabilities=ProviderCapabilities(source_references=True),
            source_references=[SourceReference(document_id=key) for key in stored],
        )

    async def _reset_scope(self, scope: MemoryScope) -> ResetResult:
        stored = self._documents()
        if scope != self.config.scope:
            raise ScopeIsolationError("unexpected reset scope")
        if not self.config.backend_config.get("supports_scoped_reset", True):
            return ResetResult(provider_name=self.config.provider_name, scope=scope,
                               status=ResetStatus.UNSUPPORTED)
        count = len(stored)
        stored.clear()
        return ResetResult(provider_name=self.config.provider_name, scope=scope,
                           status=ResetStatus.COMPLETED, deleted_count=count)

    async def health_check(self) -> HealthCheckResult:
        status = HealthStatus.HEALTHY if self.connected else HealthStatus.UNAVAILABLE
        return HealthCheckResult(provider_name=self.config.provider_name, status=status)

    async def close(self) -> None:
        self.connected = False


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> ProviderRegistry:
    monkeypatch.setattr(InMemoryProvider, "storage", {})
    registry = ProviderRegistry()
    registry.register("mock", InMemoryProvider)
    return registry


def config(**overrides: object) -> ProviderConfig:
    data = dict(provider_name="mock", evaluation_run_id="run-1", dataset_id="dataset-1",
                namespace="memory")
    data.update(overrides)
    return ProviderConfig.model_validate(data)


def document(document_id: str = "doc-1", content: str = "Synthetic memory") -> MemoryDocument:
    return MemoryDocument(
        document_id=document_id, content=content, source_uri=f"corpus/{document_id}.txt",
        category="note", original_timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )


def test_document_and_reference_validation() -> None:
    assert MemoryDocument.model_validate_json(document().model_dump_json()) == document()
    assert document(content="  Synthetic memory\n").content == "  Synthetic memory\n"
    with pytest.raises(ValidationError):
        document(document_id=" ")
    with pytest.raises(ValidationError):
        document(content=" \n")
    with pytest.raises(ValidationError):
        MemoryDocument.model_validate({**document().model_dump(), "original_timestamp": "2025-01-01"})
    with pytest.raises(ValidationError):
        SourceReference()


def test_config_keeps_opaque_settings_out_of_serialization_and_repr() -> None:
    settings = {"nested": [{"value": "test-secret"}]}
    provider_config = config(llm_config=settings, embedding_config=settings, backend_config=settings)
    assert provider_config.backend_config == settings
    assert provider_config.model_dump() == {
        "provider_name": "mock", "evaluation_run_id": "run-1",
        "dataset_id": "dataset-1", "namespace": "memory",
    }
    assert "test-secret" not in provider_config.model_dump_json()
    assert "test-secret" not in repr(provider_config)
    with pytest.raises(ValidationError) as error:
        config(namespace="", llm_config=settings)
    assert "test-secret" not in str(error.value)
    with pytest.raises(ValidationError):
        provider_config.namespace = "new scope"


def test_abstract_provider_cannot_be_constructed_or_registered(registry: ProviderRegistry) -> None:
    with pytest.raises(TypeError, match="abstract"):
        MemoryProvider(config())
    with pytest.raises(TypeError, match="concrete"):
        registry.register("abstract", MemoryProvider)

    class SyncSearchProvider(InMemoryProvider):
        def search(self, query: str, top_k: int) -> SearchResponse:
            raise NotImplementedError

    with pytest.raises(TypeError, match="asynchronous"):
        registry.register("sync", SyncSearchProvider)


def test_provider_registration_and_config_validation(registry: ProviderRegistry) -> None:
    assert registry.list_providers() == ("mock",)
    provider = registry.get_provider("mock", config().model_dump())
    assert isinstance(provider, InMemoryProvider)
    assert provider.config.scope == config().scope
    assert not provider.connected
    with pytest.raises(ValueError, match="must match"):
        registry.get_provider("mock", config(provider_name="other"))
    with pytest.raises(ValueError, match="supports_scoped_reset"):
        registry.validate_config("mock", config(backend_config={"supports_scoped_reset": "maybe"}))
    with pytest.raises(ValidationError):
        registry.validate_config("mock", config().model_copy(update={"namespace": "  "}))


def test_unknown_provider_and_default_registry(registry: ProviderRegistry) -> None:
    with pytest.raises(UnknownProviderError):
        registry.get_provider("unknown", config())
    assert provider_registry.list_providers() == ()
    with pytest.raises(UnknownProviderError):
        get_provider("cognee", config(provider_name="cognee"))


def test_duplicate_registration_preserves_existing_class(registry: ProviderRegistry) -> None:
    class OtherProvider(InMemoryProvider):
        pass

    with pytest.raises(DuplicateProviderError):
        registry.register("mock", OtherProvider)
    assert type(registry.get_provider("mock", config())) is InMemoryProvider


def test_lifecycle_and_operational_errors(registry: ProviderRegistry) -> None:
    async def scenario() -> None:
        provider = registry.get_provider("mock", config())
        assert (await provider.health_check()).status == HealthStatus.UNAVAILABLE
        with pytest.raises(ProviderError, match="closed"):
            await provider.search("memory", top_k=1)
        await provider.initialize()
        try:
            assert (await provider.health_check()).status == HealthStatus.HEALTHY
            with pytest.raises(ValueError):
                await provider.search("memory", top_k=0)
        finally:
            await provider.close()
        await provider.close()
        with pytest.raises(ProviderStateError):
            await provider.inspect()

    asyncio.run(scenario())


def test_ingestion_and_search_return_measured_evidence(registry: ProviderRegistry) -> None:
    async def scenario() -> None:
        provider = registry.get_provider("mock", config())
        await provider.initialize()
        try:
            first = document()
            ingestion = await provider.ingest([first, document("doc-2")])
            assert ingestion.status == IngestionStatus.SEARCHABLE
            assert ingestion.document_ids == ["doc-1", "doc-2"]
            assert (ingestion.processed_count, ingestion.failed_count) == (2, 0)
            assert 0 <= ingestion.searchable_duration_seconds <= ingestion.duration_seconds
            assert ingestion.token_usage is None
            response = await provider.search("memory", top_k=1)
            assert (response.provider_name, response.query) == ("mock", "memory")
            assert response.duration_seconds >= 0
            item, = response.results
            assert (item.content, item.rank, item.timestamp) == (first.content, 1, first.original_timestamp)
            assert item.source_references == [SourceReference(document_id="doc-1", source_uri=first.source_uri)]
            assert item.score is None and item.memory_id is None
            inspection = await provider.inspect()
            assert inspection.entities is None and inspection.relationships is None
            assert inspection.source_references == [SourceReference(document_id="doc-1"),
                                                    SourceReference(document_id="doc-2")]
        finally:
            await provider.close()

    asyncio.run(scenario())


def test_accepted_ingestion_has_no_searchable_latency() -> None:
    fields = dict(provider_name="mock", document_ids=["doc-1"], status="accepted", duration_seconds=0.1)
    queued = IngestionResult.model_validate(fields)
    assert queued.status == IngestionStatus.ACCEPTED
    assert queued.searchable_duration_seconds is None and queued.processed_count is None
    with pytest.raises(ValidationError):
        IngestionResult.model_validate({**fields, "searchable_duration_seconds": 0.01})
    with pytest.raises(ValidationError):
        IngestionResult.model_validate({**fields, "processed_count": 2})
    with pytest.raises(ValidationError):
        IngestionResult.model_validate({**fields, "duration_seconds": float("nan")})
    with pytest.raises(ValidationError):
        IngestionResult.model_validate({**fields, "duration_seconds": True})


def test_search_preserves_native_scores_and_separates_evidence() -> None:
    result = SearchResult(content="evidence", rank=1, score=-3.5)
    response = SearchResponse(query=" memory ", provider_name="mock", results=[result],
                              duration_seconds=0.1, native_metadata={"metric": "distance"})
    assert response.query == " memory "
    assert response.results[0].score == -3.5
    with pytest.raises(ValidationError):
        SearchResult(content="evidence", rank=0)
    with pytest.raises(ValidationError):
        SearchResponse.model_validate({**response.model_dump(), "answer": "generated"})


def test_graph_inspection_distinguishes_unsupported_empty_and_populated() -> None:
    unsupported = MemoryInspection(capabilities=ProviderCapabilities())
    assert unsupported.entities is None and unsupported.relationships is None
    graph_support = ProviderCapabilities(graph_entities=True, graph_relationships=True)
    empty = MemoryInspection(capabilities=graph_support, entities=[], relationships=[])
    assert empty.entities == [] and empty.relationships == []
    populated = MemoryInspection(
        capabilities=graph_support,
        entities=[GraphEntity(entity_id="person"), GraphEntity(entity_id="team")],
        relationships=[GraphRelationship(source_entity_id="person", target_entity_id="team",
                                         relation_type="member_of")],
    )
    assert MemoryInspection.model_validate_json(populated.model_dump_json()) == populated
    with pytest.raises(ValidationError):
        MemoryInspection(capabilities=ProviderCapabilities(), entities=[])


def test_token_usage_distinguishes_zero_from_unknown() -> None:
    usage = TokenUsage(input_tokens=5, output_tokens=0)
    assert usage.model_dump() == {"input_tokens": 5, "output_tokens": 0, "total_tokens": None}
    assert TokenUsage(total_tokens=10).input_tokens is None
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=-1)


@pytest.mark.parametrize("scope_override", [
    {"namespace": "other"}, {"evaluation_run_id": "other"}, {"dataset_id": "other"},
])
def test_reset_isolated_by_all_scope_fields(
    registry: ProviderRegistry, scope_override: dict[str, str]
) -> None:
    async def scenario() -> None:
        first = registry.get_provider("mock", config())
        second = registry.get_provider("mock", config(**scope_override))
        try:
            await first.initialize()
            await second.initialize()
            await first.ingest([document(content="first memory")])
            await second.ingest([document(content="second memory")])
            assert [item.content for item in (await first.search("memory", 10)).results] == ["first memory"]
            reset = await first.reset()
            assert reset.status == ResetStatus.COMPLETED and reset.deleted_count == 1
            assert reset.scope == first.config.scope
            assert (await first.search("memory", 10)).results == []
            assert [item.content for item in (await second.search("memory", 10)).results] == ["second memory"]
        finally:
            await first.close()
            await second.close()

    asyncio.run(scenario())


def test_unsupported_reset_preserves_memory(registry: ProviderRegistry) -> None:
    async def scenario() -> None:
        provider = registry.get_provider("mock", config(backend_config={"supports_scoped_reset": False}))
        await provider.initialize()
        try:
            await provider.ingest([document()])
            reset = await provider.reset()
            assert reset.status == ResetStatus.UNSUPPORTED and reset.deleted_count is None
            assert len((await provider.search("memory", 1)).results) == 1
        finally:
            await provider.close()

    asyncio.run(scenario())


def test_reset_rejects_mismatched_receipt_and_override(registry: ProviderRegistry) -> None:
    class WrongScopeProvider(InMemoryProvider):
        async def _reset_scope(self, scope: MemoryScope) -> ResetResult:
            return ResetResult(provider_name=self.config.provider_name,
                               scope=scope.model_copy(update={"namespace": "wrong"}),
                               status=ResetStatus.COMPLETED)

    class OverridesReset(InMemoryProvider):
        async def reset(self) -> ResetResult:
            raise NotImplementedError

    registry.register("wrong", WrongScopeProvider)
    with pytest.raises(ScopeIsolationError, match="does not match"):
        asyncio.run(registry.get_provider("wrong", config(provider_name="wrong")).reset())
    with pytest.raises(TypeError, match="inherit reset"):
        registry.register("override", OverridesReset)
