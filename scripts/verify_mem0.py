"""Run the isolated Mem0 2.2.1 backend compatibility probe."""

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient

from src.providers.mem0_config import create_memory, load_settings
from src.storage import SeaweedFSClient, StorageConfig


def main() -> int:
    settings = load_settings()
    os.environ["MEM0_TELEMETRY"] = "False"
    seaweed = SeaweedFSClient(StorageConfig.from_env(ROOT))
    if not seaweed.bucket_exists("evaluation-artifacts"):
        raise RuntimeError("Existing SeaweedFS artifact bucket is unavailable")
    qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port,
                          api_key=settings.qdrant_key, timeout=180)
    before = {item.name for item in qdrant.get_collections().collections}
    collection = f"{settings.collection_prefix}-{uuid.uuid4().hex}"
    if collection in before:
        raise RuntimeError("Temporary collection collision")
    namespace = f"{settings.namespace_prefix}-{uuid.uuid4().hex}"
    history = settings.history_directory / f"{collection}.sqlite"
    memory = None
    report = {"collection": collection, "namespace": namespace,
              "seaweedfs_artifact_bucket": "available"}
    try:
        memory = create_memory(settings, collection, history)
        assert memory.llm.region == "us-east-1"
        assert memory.embedding_model.region == "ap-south-1"
        started = time.perf_counter()
        added = memory.add("A developer prefers Python for backend services. The staging service uses Redis.",
                           user_id=namespace, metadata={"source_id": "synthetic-mem0-probe-1"})
        report["ingestion_seconds"] = time.perf_counter() - started
        ids = [row["id"] for row in added.get("results", []) if row.get("event") == "ADD"]
        if not ids:
            raise AssertionError(f"Mem0 did not extract and add a memory: events={[r.get('event') for r in added.get('results', [])]}")
        cache_memory = next((row for row in added["results"]
                             if row.get("event") == "ADD" and "Redis" in row.get("memory", "")), None)
        assert cache_memory is not None, "Mem0 did not extract the synthetic cache fact"
        report["extracted_memories"] = [row.get("memory") for row in added["results"] if row.get("event") == "ADD"]
        info = qdrant.get_collection(collection)
        dense = info.config.params.vectors
        size = dense.size if hasattr(dense, "size") else dense[""].size
        assert size == 1024, f"Qdrant vector size {size}"
        points, _ = qdrant.scroll(collection, limit=100, with_payload=True, with_vectors=True)
        def dense_vector(point):
            return point.vector.get("") if isinstance(point.vector, dict) else point.vector
        assert points and all(dense_vector(p) is not None and len(dense_vector(p)) == 1024 for p in points), \
            f"Invalid vector shape: points={len(points)}, types={[type(p.vector).__name__ for p in points]}"
        assert all(p.payload.get("user_id") == namespace for p in points)
        assert any(p.payload.get("source_id") == "synthetic-mem0-probe-1" for p in points)
        started = time.perf_counter()
        found = memory.search("Which language does the developer prefer?", filters={"user_id": namespace}, limit=settings.retrieval_top_k)
        report["retrieval_seconds"] = time.perf_counter() - started
        assert found.get("results"), "Native search returned no memories"
        assert any(row.get("id") in ids for row in found["results"])
        report["retrieved_memories"] = [row.get("memory") for row in found["results"]]
        memory.update(cache_memory["id"], text="The staging service uses PostgreSQL.",
                      metadata={"source_id": "synthetic-mem0-probe-2"})
        updated = memory.get(cache_memory["id"])
        assert "PostgreSQL" in updated["memory"]
        assert updated["metadata"].get("source_id") == "synthetic-mem0-probe-2"
        report["updated_memory"] = updated["memory"]
        code = ("import os,sys; os.environ['MEM0_TELEMETRY']='False'; "
                "from src.providers.mem0_config import load_settings,create_memory; "
                "m=create_memory(load_settings(),sys.argv[1],__import__('pathlib').Path(sys.argv[2])); "
                "assert 'PostgreSQL' in m.get(sys.argv[3])['memory']; print('persisted')")
        child = subprocess.run([sys.executable, "-c", code, collection, str(history), cache_memory["id"]],
                               cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert child.returncode == 0, f"Restart persistence check failed ({child.returncode})"
        report.update({"status": "PASS", "vector_count": qdrant.count(collection, exact=True).count,
                       "stored_memory_count": len(points), "llm": vars(memory.llm.stats),
                       "embedding": vars(memory.embedding_model.stats), "restart_persistence": True,
                       "graph": "N/A", "source_metadata": True})
        print(json.dumps(report, indent=2))
        return 0
    finally:
        if memory is not None:
            memory.close()
            memory.vector_store.client.close()
            memory.llm.client.close()
            memory.embedding_model.client.close()
        if collection not in before and qdrant.collection_exists(collection):
            qdrant.delete_collection(collection)
            # Mem0 may create a companion entity collection during native add.
            entity = collection + "_entities"
            if entity not in before and qdrant.collection_exists(entity):
                qdrant.delete_collection(entity)
        qdrant.close()
        for suffix in ("", "-wal", "-shm"):
            (Path(str(history) + suffix)).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
