import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.providers.mem0_bedrock import RequestStats
from src.providers.mem0_config import load_settings
from src.providers.mem0_provider import Mem0Provider, collection_for
from src.providers.base import ProviderStateError
from src.providers.models import IngestionStatus, MemoryDocument, ProviderConfig


def make_provider():
    settings = load_settings(env_path=Path("missing.env"), environ={
        "AWS_BEARER_TOKEN_BEDROCK": "test-llm-token",
        "BEDROCK_EMBEDDING_API_KEY": "test-embedding-token",
        "QDRANT_URL": "http://127.0.0.1:16333"})
    config = ProviderConfig(provider_name="mem0", evaluation_run_id="mem0-pilot-20261217-a1b2c3d4",
                            dataset_id="novacart-pilot", namespace="novacart-project")
    return Mem0Provider(config, settings)


def doc(identifier: str, day: int) -> MemoryDocument:
    content = f"Source {identifier} content"
    return MemoryDocument(document_id=identifier, content=content,
                          source_uri=f"s3://novacart-sources/architecture/{identifier}.md",
                          category="architecture", original_timestamp=datetime(2026, 1, day, tzinfo=timezone.utc),
                          metadata={"sha256": sha256(content.encode()).hexdigest()})


class FakeMemory:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.calls = []
        self.saved = {}
        self.llm = SimpleNamespace(stats=RequestStats())
        self.embedding_model = SimpleNamespace(stats=RequestStats())
        self.vector_store = SimpleNamespace(client=self)

    def add(self, content, *, user_id, infer, metadata):
        assert infer is True and user_id == "novacart-project"
        source = metadata["source_id"]
        self.calls.append(source)
        if source == self.fail_on:
            raise RuntimeError("test failure with hidden-detail")
        memory_id = f"memory-{source}"
        self.saved[memory_id] = metadata
        self.llm.stats.requests += 1
        self.llm.stats.input_tokens = (self.llm.stats.input_tokens or 0) + 20
        self.llm.stats.output_tokens = (self.llm.stats.output_tokens or 0) + 5
        return {"results": [{"id": memory_id, "event": "ADD", "memory": content}]}

    def get(self, memory_id):
        return {"metadata": self.saved[memory_id]}

    def retrieve(self, collection, ids, with_vectors):
        return [SimpleNamespace(id=ids[0], vector=[0.1] * 1024)]

    def query_points(self, collection, query, limit):
        return SimpleNamespace(points=[SimpleNamespace(id=f"memory-{self.calls[-1]}")])


def test_collection_isolation_and_credential_protection():
    provider = make_provider()
    assert provider.collection == collection_for(provider.settings, provider.config.evaluation_run_id)
    assert provider.collection.startswith("mem0-eval-")
    assert "test-llm-token" not in repr(provider.settings)
    with pytest.raises(ValueError):
        collection_for(provider.settings, "cognee-full-20261217-a1b2c3d4")


def test_chronological_ingestion_and_provenance():
    provider = make_provider()
    provider.memory = FakeMemory()
    provider._ready = True
    result = asyncio.run(provider.ingest([doc("ARCH-02", 2), doc("ARCH-01", 1)]))
    assert result.status == IngestionStatus.SEARCHABLE
    assert provider.memory.calls == ["ARCH-01", "ARCH-02"]
    assert [row["document_id"] for row in provider.document_records] == provider.memory.calls
    assert provider.memory_sources == {"memory-ARCH-01": ["ARCH-01"],
                                       "memory-ARCH-02": ["ARCH-02"]}
    assert all(row["retained_memory_contribution"] for row in provider.document_records)
    assert result.token_usage.input_tokens is None  # fake embedder has no usage data
    assert result.token_usage.output_tokens == 10
    assert result.duration_seconds >= result.searchable_duration_seconds
    with pytest.raises(ValueError, match="already submitted"):
        asyncio.run(provider.ingest([doc("ARCH-01", 1)]))


def test_partial_failure_preserves_evidence_without_secret():
    provider = make_provider()
    provider.memory = FakeMemory(fail_on="ARCH-02")
    provider._ready = True
    result = asyncio.run(provider.ingest([doc("ARCH-01", 1), doc("ARCH-02", 2), doc("ARCH-03", 3)]))
    assert result.status == IngestionStatus.PARTIAL
    assert result.processed_count == 1 and result.failed_count == 1
    assert provider.memory.calls == ["ARCH-01", "ARCH-02"]
    assert provider.document_records[-1] == {"document_id": "ARCH-02", "status": "failed", "error": "RuntimeError"}
    assert "hidden-detail" not in repr(result)


def test_rejects_missing_source_provenance():
    provider = make_provider()
    with pytest.raises(ValueError, match="approved source"):
        provider._validate_documents([MemoryDocument(document_id="ARCH-01", content="x",
            source_uri="file:///private/answers", category="architecture",
            original_timestamp=datetime.now(timezone.utc), metadata={"sha256": "a" * 64})])


def test_existing_collection_cannot_be_reingested(monkeypatch):
    provider = make_provider()
    class ExistingQdrant:
        def __init__(self, **kwargs):
            pass
        def collection_exists(self, name):
            return True
        def close(self):
            pass
    monkeypatch.setattr("src.providers.mem0_provider.QdrantClient", ExistingQdrant)
    with pytest.raises(ProviderStateError, match="duplicate ingestion"):
        asyncio.run(provider.initialize())
    assert provider.memory is None
