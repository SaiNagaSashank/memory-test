"""Finalize a completed Cognee pipeline after an earlier reporting failure."""
import argparse
import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.providers.cognee_config import load_cognee_config
from src.providers.cognee_provider import CogneeProvider
from src.providers.models import ProviderConfig
from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig


async def finalize(run_id: str) -> Path:
    original_path = ROOT / "results" / f"cognee-{run_id}.json"
    recovery_path = ROOT / "results" / f"cognee-recovery-{run_id}.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
    if (original["status"] != "failed" or recovery["status"] != "failed"
            or original["ingestion_order"] != recovery["ingestion_order"]
            or recovery["dataset_id"] != "novacart-full" or recovery["document_count"] != 71):
        raise ValueError("finalization requires the matching failed full-run reports")

    database = ROOT / ".cache" / "cognee-runs" / run_id / f"cognee-compat-{run_id}"
    with sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True) as connection:
        for pipeline in ("indexing_pipeline", "cognify_pipeline"):
            row = connection.execute(
                "SELECT status FROM pipeline_runs WHERE pipeline_name=? "
                "ORDER BY created_at DESC LIMIT 1", (pipeline,)
            ).fetchone()
            if row is None or row[0] != "DATASET_PROCESSING_COMPLETED":
                raise RuntimeError(f"{pipeline} is not complete")
        usage_rows = connection.execute(
            "SELECT tokens_in,tokens_out,embedding_tokens FROM pipeline_runs "
            "WHERE status='DATASET_PROCESSING_COMPLETED'"
        ).fetchall()

    config = ProviderConfig(provider_name="cognee", evaluation_run_id=run_id,
                            dataset_id="novacart-full", namespace="cognee",
                            backend_config={"backend_access_control": False})
    provider = CogneeProvider(config, load_cognee_config(ROOT))
    await provider.initialize(resume=True)
    started = perf_counter()
    vector_count, graph_documents = await provider._verify_persistence(
        f"novacart-full-{run_id}", 71
    )
    verification_seconds = perf_counter() - started
    await provider.close()

    final = dict(recovery)
    final["status"] = "searchable"
    final["finalized_at"] = datetime.now(timezone.utc).isoformat()
    final["recovery_note"] = (
        "Cognee indexing and cognify completed on the final retry. Its original CLI "
        "result was failed only because the persistence checker raised TypeError."
    )
    final["initial_attempt_seconds"] = original["ingestion"]["duration_seconds"]
    final["final_attempt_seconds"] = recovery["ingestion"]["duration_seconds"]
    final["persistence_verification_seconds"] = verification_seconds
    metrics = recovery["request_metrics"]
    final["token_usage"] = {
        "source": "observed LiteLLM response usage on final attempt",
        "llm_input_tokens": metrics.get("llm_input_tokens", 0),
        "llm_output_tokens": metrics.get("llm_output_tokens", 0),
        "embedding_input_tokens": metrics.get("embedding_input_tokens", 0),
        "completed_pipeline_usage": {
            "llm_input_tokens": sum(row[0] or 0 for row in usage_rows),
            "llm_output_tokens": sum(row[1] or 0 for row in usage_rows),
            "embedding_input_tokens": sum(row[2] or 0 for row in usage_rows),
        },
    }
    final["ingestion"] = {
        **recovery["ingestion"], "status": "searchable", "processed_count": 71,
        "failed_count": 0, "errors": [],
        "searchable_duration_seconds": recovery["ingestion"]["duration_seconds"] + verification_seconds,
        "metadata": {"dataset": f"novacart-full-{run_id}", "resumed": True,
                     "vector_count": vector_count, "graph_document_count": graph_documents,
                     "persistence_verification_seconds": verification_seconds},
    }
    output = ROOT / "results" / f"cognee-final-{run_id}.json"
    raw = json.dumps(final, indent=2).encode("utf-8")
    output.write_bytes(raw)
    storage = SeaweedFSClient(StorageConfig.from_env(ROOT))
    try:
        manager = ArtifactManager(storage)
        manager.store_artifact("cognee", run_id, "final-ingestion-report.json", raw,
                               content_type="application/json")
        if manager.get_artifact("cognee", run_id, "final-ingestion-report.json") != raw:
            raise RuntimeError("final ingestion report SeaweedFS roundtrip failed")
    finally:
        storage.close()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(asyncio.run(finalize(args.run_id)))
