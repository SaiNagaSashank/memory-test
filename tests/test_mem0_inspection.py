import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.inspect_mem0 import build_memory_export
from src.providers.base import ProviderStateError
from src.providers.mem0_provider import Mem0Provider
from tests.test_mem0_provider import make_provider


RUN = "mem0-full-20261217-1a9496a8"


def test_inspection_export_and_unsupported_graph():
    provider = make_provider()
    provider._ready = True
    provider.ingestion_report = {"processed_count": 1, "persistence": {
        "retained_memory_count": 1, "retained_source_count": 1,
        "processed_without_retained_memory": []},
        "documents": [{"document_id": "ARCH-01", "source_uri": "s3://novacart-sources/a"}]}
    provider._provenance = {"m1": provider.ingestion_report["documents"][0]}
    provider.memory = SimpleNamespace(
        llm=SimpleNamespace(stats=SimpleNamespace(requests=0)),
        embedding_model=SimpleNamespace(stats=SimpleNamespace(requests=0)))
    provider._scroll_all = lambda: [SimpleNamespace(id="m1", payload={
        "evaluation_run_id": provider.config.evaluation_run_id, "dataset_id": provider.config.dataset_id,
        "user_id": "novacart-project", "data": "Fact", "source_id": "ARCH-01",
        "source_uri": "s3://novacart-sources/a", "created_at": "2026-12-17T00:00:00+00:00"})]
    provider._read_history = lambda: [{"memory_id": "m1", "event": "ADD", "old_memory": None,
                                       "new_memory": "Fact"}]
    inspection = asyncio.run(provider.inspect())
    export = build_memory_export(inspection)
    assert export["summary"]["retained_memory_count"] == 1
    assert export["summary"]["history_event_distribution"] == {"ADD": 1, "UPDATE": 0, "DELETE": 0}
    assert export["memories"][0]["history"][0]["new_memory"] == "Fact"
    assert export["memories"][0]["source_reference"]["document_id"] == "ARCH-01"
    assert export["capabilities"]["graph_entities"] is False
    assert json.loads(json.dumps(export))["memories"][0]["content"] == "Fact"


def test_reset_is_unsupported_and_read_only_ingest_rejected():
    provider = make_provider()
    provider._read_only = True
    with pytest.raises(ProviderStateError, match="read-only"):
        asyncio.run(provider.ingest([]))
    result = asyncio.run(provider.reset())
    assert result.status == "unsupported"


@pytest.mark.skipif(os.environ.get("RUN_MEM0_INTEGRATION") != "1", reason="live Mem0 integration disabled")
def test_live_inspection_and_pilot_isolation():
    async def check():
        provider = await Mem0Provider.open_existing_run(RUN)
        try:
            inspection = await provider.inspect()
            summary = inspection.memory_metadata[0]
            assert summary["retained_memory_count"] == summary["vector_count"] == 93
            assert summary["source_document_coverage"] == 61
            assert summary["history_event_distribution"] == {"ADD": 93, "UPDATE": 0, "DELETE": 0}
            assert len(inspection.source_references) == 61
        finally:
            await provider.close()
        pilot = await Mem0Provider.open_existing_run("mem0-pilot-20261217-fb025fb2")
        try:
            assert pilot.collection != provider.collection
            assert (await pilot.inspect()).memory_metadata[0]["retained_memory_count"] == 30
        finally:
            await pilot.close()
    asyncio.run(check())
