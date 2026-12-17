import asyncio
import json
import os
from pathlib import Path

import pytest

from scripts.ingest_graphiti import selected_sources
from src.storage import load_dataset


ROOT = Path(__file__).resolve().parents[1]


def test_source_selection_matches_completed_cognee_order():
    dataset = load_dataset(ROOT / "datasets")
    pilot = selected_sources(dataset, True)
    full = selected_sources(dataset, False)
    cognee = json.loads((ROOT / "results/cognee-cognee-full-20261217-f3bfc712.json").read_text())
    assert len(pilot) == 6 and len(full) == 71
    assert [x.entry.source_id for x in full] == cognee["ingestion_order"]
    assert [x.entry.source_id for x in pilot] == cognee["ingestion_order"][:6]


@pytest.mark.skipif(os.environ.get("RUN_GRAPHITI_INTEGRATION") != "1",
                    reason="completed live Graphiti run required")
def test_completed_pilot_and_full_reports():
    reports = [json.loads(path.read_text()) for path in (ROOT / "results").glob("graphiti-graphiti-*.json")]
    for mode, count in (("pilot", 6), ("full", 71)):
        candidates = [r for r in reports if f"-{mode}-" in r["run_id"] and r["status"] == "searchable"]
        assert candidates, f"missing completed {mode} Graphiti ingestion"
        report = candidates[-1]
        assert report["processed_count"] == report["persistence"]["episode_count"] == count
        assert report["persistence"]["semantic_entity_count"] > 0
        assert report["persistence"]["semantic_relationship_count"] > 0
        assert report["persistence"]["source_provenance_coverage"] == count
        assert report["native_search"]["result_count"] > 0
