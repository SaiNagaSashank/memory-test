import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.providers.base import ProviderError, ProviderStateError
from src.providers.graphiti_config import load_settings
from src.providers.graphiti_provider import GraphitiProvider
from src.providers.models import MemoryDocument, ProviderConfig
from src.providers.registry import ProviderRegistry


def make_provider():
    settings = load_settings(env_path=Path("missing.env"), setup_path=Path("missing.setup"), environ={
        "AWS_BEARER_TOKEN_BEDROCK": "llm-test", "BEDROCK_EMBEDDING_API_KEY": "embed-test",
        "GRAPHITI_NEO4J_URI": "bolt://127.0.0.1:7688", "GRAPHITI_NEO4J_USER": "neo4j",
        "GRAPHITI_NEO4J_PASSWORD": "graph-test"})
    run_id = "graphiti-pilot-20261217-a1b2c3d4"
    return GraphitiProvider(ProviderConfig(provider_name="graphiti", evaluation_run_id=run_id,
                                           dataset_id="novacart-pilot", namespace=run_id), settings)


def doc(identifier: str, day: int):
    content = f"Approved document {identifier}"
    return MemoryDocument(document_id=identifier, content=content,
                          source_uri=f"s3://novacart-sources/architecture/{identifier}.md",
                          category="architecture", original_timestamp=datetime(2026, 1, day, tzinfo=timezone.utc),
                          metadata={"sha256": sha256(content.encode()).hexdigest()})


def test_registration_and_scope_validation():
    provider = make_provider()
    registry = ProviderRegistry()
    registry.register("graphiti", GraphitiProvider)
    assert isinstance(registry.get_provider("graphiti", provider.config), GraphitiProvider)
    with pytest.raises(ValueError, match="dataset and group"):
        GraphitiProvider(ProviderConfig(provider_name="graphiti",
                                       evaluation_run_id=provider.config.evaluation_run_id,
                                       dataset_id="novacart-full", namespace="novacart-project"), provider.settings)


def test_document_order_and_provenance_validation():
    provider = make_provider()
    ordered = provider._validate_documents([doc("ARCH-02", 2), doc("ARCH-01", 1)])
    assert [item.document_id for item in ordered] == ["ARCH-01", "ARCH-02"]
    with pytest.raises(ValueError, match="unique"):
        provider._validate_documents([doc("ARCH-01", 1), doc("ARCH-01", 1)])
    bad = doc("ARCH-03", 3).model_copy(update={"source_uri": "file:///private/answers"})
    with pytest.raises(ValueError, match="source"):
        provider._validate_documents([bad])


def test_unsupported_operations():
    provider = make_provider()
    with pytest.raises(ProviderStateError):
        asyncio.run(provider.ingest([doc("ARCH-01", 1)]))
    with pytest.raises(ProviderStateError):
        asyncio.run(provider.search("query", 5))
    provider._ready = True
    provider.graph = object()
    with pytest.raises(ValueError, match="unsupported Graphiti retrieval strategy"):
        asyncio.run(provider.search("query", 5, strategy="unsupported"))
    assert asyncio.run(provider.reset()).status == "unsupported"


def test_initialize_rejects_existing_graph(monkeypatch):
    provider = make_provider()
    class Driver:
        async def health_check(self): pass
        async def execute_query(self, *args, **kwargs):
            return [SimpleNamespace(data=lambda: {"count": 1})], None, None
    class Graph:
        driver = Driver()
    monkeypatch.setattr("src.providers.graphiti_provider.create_graphiti", lambda settings: Graph())
    with pytest.raises(ProviderStateError, match="already exists"):
        asyncio.run(provider.initialize())


def test_native_ingestion_and_failure_checkpoint():
    provider = make_provider()
    provider._ready = True
    captured = []
    class Graph:
        llm_client = SimpleNamespace(metrics=SimpleNamespace(requests=2, input_tokens=10,
            output_tokens=4, retries=0, throttles=None, pacing_wait_seconds=0.0,
            retry_wait_seconds=None, elapsed_seconds=0.5, validation_failures=0,
            last_validation_error=None))
        embedder = SimpleNamespace(metrics=SimpleNamespace(requests=3, input_tokens=6,
            output_tokens=None, retries=0, throttles=None, pacing_wait_seconds=0.0,
            retry_wait_seconds=None, elapsed_seconds=0.4, validation_failures=0,
            last_validation_error=None))
        async def add_episode(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(episode=SimpleNamespace(uuid="native-episode-id"), nodes=[object()], edges=[object()])
    provider.graph = Graph()
    async def query(cypher, **params):
        return [] if "RETURN n.uuid AS uuid" in cypher and "n.name AS name" not in cypher else [
            {"name": "ARCH-01", "valid_at": "2026-01-01"}]
    provider._query = query
    result = asyncio.run(provider.ingest([doc("ARCH-01", 1)]))
    assert result.status == "searchable" and result.processed_count == 1
    assert result.token_usage.total_tokens == 20
    assert captured[0]["episode_body"] == "Approved document ARCH-01"
    assert captured[0]["reference_time"] == doc("ARCH-01", 1).original_timestamp
    assert captured[0]["group_id"] == provider.config.namespace
    assert provider.document_records[0]["source_uri"].startswith("s3://novacart-sources/")
    with pytest.raises(ValueError, match="already submitted"):
        asyncio.run(provider.ingest([doc("ARCH-01", 1)]))


def test_partial_run_is_not_automatically_resumed():
    provider = make_provider()
    provider._ready = True
    provider.graph = SimpleNamespace(llm_client=SimpleNamespace(metrics=SimpleNamespace(requests=0)),
                                     embedder=SimpleNamespace(metrics=SimpleNamespace(requests=0)))
    provider._seen.add("ARCH-01")
    with pytest.raises(ValueError, match="already submitted"):
        asyncio.run(provider.ingest([doc("ARCH-01", 1)]))
