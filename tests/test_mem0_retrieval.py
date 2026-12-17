import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.providers.base import ProviderError, ProviderStateError
from src.providers.mem0_provider import Mem0Provider, _stats_delta, _token_usage
from tests.test_mem0_provider import make_provider


RUN = "mem0-full-20261217-1a9496a8"


class FakeSearchMemory:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []
        fields = dict(requests=0, input_tokens=None, output_tokens=None, retries=0,
                      throttles=None, pacing_wait_seconds=0.0, retry_wait_seconds=None,
                      elapsed_seconds=0.0)
        self.llm = SimpleNamespace(stats=SimpleNamespace(**fields))
        self.embedding_model = SimpleNamespace(stats=SimpleNamespace(**fields))

    def search(self, query, *, top_k, filters, threshold):
        self.calls.append((query, top_k, filters))
        assert threshold == 0.1
        self.embedding_model.stats.requests += 1
        self.embedding_model.stats.input_tokens = 11
        return {"results": self.rows[:top_k]}


def test_native_normalization_and_metrics():
    provider = make_provider()
    provider._ready = True
    provider._provenance = {"m1": {"document_id": "ARCH-01", "source_uri": "s3://novacart-sources/a"}}
    provider.memory = FakeSearchMemory([
        {"id": "m1", "memory": "First fact", "score": 0.77,
         "created_at": "2026-12-17T00:00:00+00:00", "user_id": "novacart-project",
         "metadata": {"source_id": "ARCH-01", "source_uri": "s3://novacart-sources/a",
                      "evaluation_run_id": provider.config.evaluation_run_id,
                      "dataset_id": provider.config.dataset_id}},
        {"id": "m2", "memory": "Second fact", "score": 0.42, "user_id": "novacart-project",
         "metadata": {"evaluation_run_id": provider.config.evaluation_run_id,
                      "dataset_id": provider.config.dataset_id}},
    ])
    response = asyncio.run(provider.search("  first fact  ", 2))
    assert provider.memory.calls == [("first fact", 2, {"user_id": "novacart-project"})]
    assert [(r.memory_id, r.rank, r.score) for r in response.results] == [
        ("m1", 1, 0.77), ("m2", 2, 0.42)]
    assert response.results[0].source_references[0].document_id == "ARCH-01"
    assert response.results[0].timestamp.isoformat() == "2026-12-17T00:00:00+00:00"
    assert response.results[1].source_references is None
    assert response.results[1].timestamp is None
    assert response.token_usage.input_tokens == 11
    assert response.token_usage.total_tokens == 11
    assert response.native_metadata["requests"]["embedding"]["requests"] == 1
    assert response.native_metadata["requests"]["llm"]["requests"] == 0
    assert response.native_metadata["strategy"] == "mem0_native_search"
    assert response.native_metadata["retrieved_context_characters"] == 21


def test_empty_invalid_and_failure():
    provider = make_provider()
    provider._ready = True
    provider.memory = FakeSearchMemory([])
    assert asyncio.run(provider.search("unmatched", 1)).results == []
    for query, k in [("", 1), ("valid", 0), ("valid", 21), ("valid", True)]:
        with pytest.raises(ValueError):
            asyncio.run(provider.search(query, k))
    provider.memory.search = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("secret detail"))
    with pytest.raises(ProviderError, match="RuntimeError") as error:
        asyncio.run(provider.search("test", 1))
    assert "secret detail" not in str(error.value)
    assert provider.last_search_metrics["errors"] == ["RuntimeError"]


def test_incomplete_report_rejected(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / f"mem0-{RUN}.json").write_text(json.dumps({"run_id": RUN, "status": "partial"}))
    with pytest.raises(ProviderStateError, match="incomplete"):
        asyncio.run(Mem0Provider.open_existing_run(RUN, root=tmp_path))


def test_scope_mismatch_and_missing_provenance():
    provider = make_provider()
    provider._ready = True
    provider.memory = FakeSearchMemory([{"id": "m1", "memory": "Wrong run", "score": .5,
                                        "user_id": "novacart-project",
                                        "metadata": {"evaluation_run_id": "another-run",
                                                     "dataset_id": provider.config.dataset_id}}])
    with pytest.raises(ProviderStateError, match="outside the selected run"):
        asyncio.run(provider.search("test", 1))


def test_delta_from_unknown_baseline():
    before = {"llm": {"requests": 0, "input_tokens": None, "output_tokens": None},
              "embedding": {"requests": 1, "input_tokens": None, "output_tokens": None}}
    after = {"llm": {"requests": 0, "input_tokens": None, "output_tokens": None},
             "embedding": {"requests": 2, "input_tokens": 14, "output_tokens": None}}
    delta = _stats_delta(before, after)
    assert delta["embedding"]["input_tokens"] == 14
    assert _token_usage(delta).total_tokens == 14


@pytest.mark.skipif(os.environ.get("RUN_MEM0_INTEGRATION") != "1", reason="live Mem0 integration disabled")
def test_live_retrieval_preserves_collection():
    async def check():
        provider = await Mem0Provider.open_existing_run(RUN)
        try:
            before = len(provider._scroll_all())
            response = await provider.search("What is the inventory replay queue named?", 5)
            assert response.results and len(response.results) <= 5
            assert response.native_metadata["requests"]["embedding"]["requests"] == 1
            assert len(provider._scroll_all()) == before == 93
        finally:
            await provider.close()
    asyncio.run(check())
