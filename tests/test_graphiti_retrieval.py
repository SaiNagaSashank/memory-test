import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.providers.base import ProviderError, ProviderStateError
from src.providers.graphiti_provider import GraphitiProvider, _temporal_status
from src.providers.models import ProviderConfig


RUN = "graphiti-pilot-20261217-a1b2c3d4"


def provider():
    p = GraphitiProvider(ProviderConfig(provider_name="graphiti", evaluation_run_id=RUN,
                                        dataset_id="novacart-pilot", namespace=RUN), settings=object())
    p._ready = True
    p._source_by_episode = {"ep1": {"document_id": "ARCH-01", "source_uri": "s3://novacart-sources/architecture/arch-01.md",
                                   "original_timestamp": "2026-01-01T00:00:00+00:00"}}
    return p


def metrics():
    return SimpleNamespace(requests=0, input_tokens=None, output_tokens=None, retries=0,
                           throttles=None, pacing_wait_seconds=0.0, retry_wait_seconds=None,
                           elapsed_seconds=0.0, validation_failures=0, last_validation_error=None)


def test_native_ranking_provenance_and_temporal_filters():
    p = provider()
    observed = []
    class Graph:
        llm_client = SimpleNamespace(metrics=metrics())
        embedder = SimpleNamespace(metrics=metrics())
        async def search_(self, query, config, group_ids, search_filter):
            observed.append((config.limit, group_ids, search_filter))
            self.embedder.metrics.requests += 1
            self.embedder.metrics.input_tokens = 7
            edge = SimpleNamespace(uuid="edge1", group_id=RUN, fact="Inventory uses Redis lock",
                                   name="USES", source_node_uuid="n1", target_node_uuid="n2",
                                   episodes=["ep1"], valid_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                                   invalid_at=None, expired_at=None,
                                   created_at=datetime(2026, 1, 2, tzinfo=timezone.utc))
            return SimpleNamespace(edges=[edge], edge_reranker_scores=[0.75])
    p.graph = Graph()
    result = asyncio.run(p.search("Redis lock", 3))
    assert result.results[0].memory_id == "edge1"
    assert result.results[0].score == 0.75 and result.results[0].rank == 1
    assert result.results[0].source_references[0].document_id == "ARCH-01"
    assert result.results[0].metadata["source_episode_ids"] == ["ep1"]
    assert result.results[0].metadata["source_episodes"][0]["original_timestamp"] == "2026-01-01T00:00:00+00:00"
    assert result.native_metadata["embedding_requests"] == 1
    assert result.token_usage.input_tokens == 7 and result.token_usage.total_tokens == 7
    assert observed[0][0:2] == (3, [RUN])
    now = asyncio.run(p.search("Redis lock", 2, strategy="current_valid"))
    assert now.native_metadata["temporal_filter"] == "native"
    assert observed[-1][2].valid_at and observed[-1][2].invalid_at
    historical = asyncio.run(p.search("Redis lock", 2, strategy="valid_at",
                                      as_of=datetime(2026, 1, 3, tzinfo=timezone.utc)))
    assert historical.native_metadata["strategy"] == "valid_at"


def test_empty_errors_and_boundaries():
    p = provider()
    class Graph:
        llm_client = SimpleNamespace(metrics=metrics())
        embedder = SimpleNamespace(metrics=metrics())
        async def search_(self, *args, **kwargs):
            return SimpleNamespace(edges=[], edge_reranker_scores=[])
    p.graph = Graph()
    assert asyncio.run(p.search("unknown", 5)).results == []
    with pytest.raises(ValueError):
        asyncio.run(p.search(" ", 5))
    with pytest.raises(ValueError):
        asyncio.run(p.search("x", 0))
    with pytest.raises(ValueError):
        asyncio.run(p.search("x", 5, strategy="valid_at"))
    assert _temporal_status("2026-01-01T00:00:00+00:00", "2026-01-03T00:00:00+00:00",
                            datetime(2026, 1, 3, tzinfo=timezone.utc)) == "historical"
    assert _temporal_status("2026-01-01T00:00:00+00:00", None,
                            datetime(2026, 1, 1, tzinfo=timezone.utc)) == "current"


def test_scope_rejection_and_completed_report_validation(tmp_path):
    p = provider()
    class Graph:
        llm_client = SimpleNamespace(metrics=metrics())
        embedder = SimpleNamespace(metrics=metrics())
        async def search_(self, *args, **kwargs):
            return SimpleNamespace(edges=[SimpleNamespace(group_id="other")], edge_reranker_scores=[])
    p.graph = Graph()
    with pytest.raises(ProviderError, match="outside selected group"):
        asyncio.run(p.search("test", 1))
    path = tmp_path / "results" / f"graphiti-{RUN}.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"provider": "graphiti", "run_id": RUN, "status": "partial"}))
    with pytest.raises(ValueError, match="incomplete"):
        GraphitiProvider.open_existing_run(RUN, report_root=tmp_path, settings=object())


@pytest.mark.skipif(os.getenv("RUN_GRAPHITI_INTEGRATION") != "1",
                    reason="set RUN_GRAPHITI_INTEGRATION=1 for completed-run live check")
def test_live_completed_run_retrieval_is_read_only():
    async def exercise():
        p = GraphitiProvider.open_existing_run("graphiti-full-20261217-a709d53e")
        try:
            await p.initialize(existing=True)
            before = await p._query("MATCH (n {group_id:$group}) RETURN count(n) AS count",
                                    group=p.config.namespace)
            result = await p.search("What is the inventory replay queue named?", 5)
            inspection = await p.inspect()
            after = await p._query("MATCH (n {group_id:$group}) RETURN count(n) AS count",
                                   group=p.config.namespace)
            assert before == after == [{"count": 180}]
            assert result.results and result.results[0].source_references
            assert result.native_metadata["llm_requests"] == 0
            assert inspection.memory_metadata[0]["summary"]["episode_count"] == 71
        finally:
            await p.close()
    asyncio.run(exercise())
