import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ingest_mem0 import _audit_resume, _ordered_sources, _summary, _verify_persistence
from src.providers.mem0_provider import Mem0Provider
from src.storage import load_dataset

ROOT = Path(__file__).parents[1]


def test_approved_source_order_and_counts():
    dataset = load_dataset(ROOT / "datasets")
    pilot = _ordered_sources(dataset, True)
    full = _ordered_sources(dataset, False)
    assert len(pilot) == 6 and len(full) == 71
    assert [item.entry.source_id for item in pilot] == [f"ARCH-{i:02d}" for i in range(1, 7)]
    assert [item.entry.source_id for item in full] == json.loads(
        (ROOT / "results/cognee-cognee-full-20261217-f3bfc712.json").read_text())["ingestion_order"]


def test_persistence_rejects_wrong_vector_size():
    client = SimpleNamespace(get_collection=lambda name: SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=512)))))
    provider = SimpleNamespace(memory=SimpleNamespace(vector_store=SimpleNamespace(client=client)),
                               collection="mem0-eval-test", settings=SimpleNamespace(dimensions=1024))
    with pytest.raises(ValueError, match="dimensions"):
        _verify_persistence(provider, {"documents": []})


def test_resume_requires_checkpoint_qdrant_and_history_agreement(tmp_path):
    history = tmp_path / "history.sqlite"
    with sqlite3.connect(history) as connection:
        connection.execute("CREATE TABLE history (memory_id TEXT)")
        connection.execute("INSERT INTO history VALUES ('memory-1')")
        connection.execute("CREATE TABLE messages (content TEXT)")
    point = SimpleNamespace(id="memory-1", payload={"source_id": "ARCH-01",
        "evaluation_run_id": "mem0-full-20261217-a1b2c3d4", "user_id": "novacart-project"})
    client = SimpleNamespace(scroll=lambda *args, **kwargs: ([point], None))
    provider = SimpleNamespace(memory=SimpleNamespace(vector_store=SimpleNamespace(client=client)),
        collection="mem0-eval-test", history_path=history,
        config=SimpleNamespace(evaluation_run_id="mem0-full-20261217-a1b2c3d4",
                               namespace="novacart-project"))
    selected = [SimpleNamespace(entry=SimpleNamespace(source_id=name)) for name in ("ARCH-01", "ARCH-02")]
    prior = {"status": "partial", "processed_count": 1, "documents": [
        {"document_id": "ARCH-01", "status": "processed", "events": [
            {"event": "ADD", "memory_id": "memory-1", "stored_source_confirmed": True}]},
        {"document_id": "ARCH-02", "status": "failed"}]}
    failed = SimpleNamespace(document_id="ARCH-02", content="failed source text")
    assert _audit_resume(prior, selected, provider, failed)["checkpoint_qdrant_history_agree"]
    with sqlite3.connect(history) as connection:
        connection.execute("INSERT INTO messages VALUES (?)", (failed.content,))
    with pytest.raises(ValueError, match="failed document write"):
        _audit_resume(prior, selected, provider, failed)


def test_native_event_counts_do_not_invent_retained_memory():
    provider = SimpleNamespace(document_records=[
        {"document_id": "ARCH-01", "status": "processed", "events": [
            {"event": "ADD", "memory_id": "a"}, {"event": "UPDATE", "memory_id": "a"}],
            "retained_memory_contribution": True, "native_processing_seconds": 1.0},
        {"document_id": "DIST-01", "status": "processed", "events": [],
            "retained_memory_contribution": False, "native_processing_seconds": 1.0}],
        processing_seconds=2.1, last_stats={"llm": {"requests": 2}, "embedding": {"requests": 3}},
        memory=None)
    report = {"planned_count": 2}
    _summary(provider, report)
    assert report["native_events"] == {"ADD": 1, "UPDATE": 1, "DELETE": 0}
    assert report["native_no_change_document_count"] == 1
    assert report["document_contribution_count"] == 1


@pytest.mark.parametrize("mode,variable", [("pilot", "MEM0_PILOT_RUN_ID"),
                                           ("full", "MEM0_FULL_RUN_ID")])
def test_live_existing_run(mode, variable):
    if os.getenv("RUN_MEM0_INTEGRATION") != "1" or not os.getenv(variable):
        pytest.skip("live existing-run verification requires RUN_MEM0_INTEGRATION=1 and run ID")
    result = subprocess.run([sys.executable, "scripts/ingest_mem0.py", f"--{mode}",
                             "--run-id", os.environ[variable], "--verify-only"],
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"existing {mode} run verification failed ({result.returncode})"
    assert json.loads(result.stdout)["status"] == "verified"
