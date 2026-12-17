import asyncio
from datetime import datetime, timezone

import pytest

from src.providers.base import ProviderError, ProviderStateError
from src.providers.graphiti_provider import GraphitiProvider
from src.providers.models import ProviderConfig


RUN = "graphiti-pilot-20261217-a1b2c3d4"


def test_inspection_export_and_reset_are_read_only():
    p = GraphitiProvider(ProviderConfig(provider_name="graphiti", evaluation_run_id=RUN,
                                        dataset_id="novacart-pilot", namespace=RUN), settings=object())
    p._ready = True
    p.graph = object()
    p._read_only = True
    p._source_by_episode = {"ep": {"document_id": "ARCH-01", "source_uri": "s3://novacart-sources/architecture/arch-01.md",
                                    "original_timestamp": "2026-01-01T00:00:00+00:00", "category": "architecture", "sha256": "x"}}
    async def query(cypher, **kwargs):
        if "RETURN count(e) AS count" in cypher:
            return [{"count": 0}]
        if "labels(n)" in cypher:
            return [{"uuid": "ep", "labels": ["Episodic"], "props": {"name": "ARCH-01", "valid_at": datetime(2026, 1, 1, tzinfo=timezone.utc)}, "dimensions": 0},
                    {"uuid": "en", "labels": ["Entity"], "props": {"name": "Inventory", "created_at": datetime(2026, 1, 2, tzinfo=timezone.utc)}, "dimensions": 1024}]
        return [{"source": "ep", "target": "en", "kind": "MENTIONS", "element_id": "r1", "props": {"uuid": "r1"}, "dimensions": 0}]
    p._query = query
    inspection = asyncio.run(p.inspect())
    summary = inspection.memory_metadata[0]["summary"]
    assert summary["episode_count"] == 1 and summary["semantic_entity_count"] == 1
    assert summary["semantic_relationship_count"] == 0 and summary["structural_relationship_count"] == 1
    assert inspection.entities[1].source_references[0].document_id == "ARCH-01"
    exported = p.graph_export(inspection)
    assert exported["displayed_counts"] == {"nodes": 2, "edges": 1}
    assert {n["entity_id"] for n in exported["nodes"]} == {"ep", "en"}
    assert p.graph_export(inspection, entity="Inventory")["displayed_counts"] == {"nodes": 2, "edges": 1}
    assert asyncio.run(p.reset()).status == "unsupported"
    with pytest.raises(ProviderStateError, match="read only"):
        asyncio.run(p.ingest([]))


def test_cross_group_relationship_rejected():
    p = GraphitiProvider(ProviderConfig(provider_name="graphiti", evaluation_run_id=RUN,
                                        dataset_id="novacart-pilot", namespace=RUN), settings=object())
    p._ready = True
    p.graph = object()
    async def query(cypher, **kwargs):
        return [{"count": 1}] if "RETURN count(e) AS count" in cypher else []
    p._query = query
    with pytest.raises(ProviderError, match="cross-group"):
        asyncio.run(p.inspect())
