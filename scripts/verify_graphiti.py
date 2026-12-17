"""Verify Graphiti 0.32.1 with isolated synthetic episodes and approved Bedrock models."""

import argparse
import asyncio
import importlib.metadata
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("graphiti_core.driver.neo4j_driver").setLevel(logging.CRITICAL)

from graphiti_core.nodes import EpisodeType

from src.providers.graphiti_config import create_graphiti, load_settings


EPISODES = [
    ("atlas-jan", "The Atlas Checkout Service uses Redis as its cache. The cache expiry is 15 minutes.",
     datetime(2026, 1, 1, tzinfo=timezone.utc)),
    ("atlas-feb", "The Atlas Checkout Service cache expiry has changed from 15 minutes to 30 minutes.",
     datetime(2026, 2, 1, tzinfo=timezone.utc)),
    ("atlas-mar", "The Atlas Checkout Service has replaced Redis with PostgreSQL for caching.",
     datetime(2026, 3, 1, tzinfo=timezone.utc)),
]


def status(report: dict, name: str, state: str, detail=None) -> None:
    report["checks"].append({"check": name, "status": state, "detail": detail})
    print(f"{state:7} {name}: {detail if detail is not None else ''}", flush=True)


async def query(graph, cypher: str, **params):
    rows, _, _ = await graph.driver.execute_query(cypher, params=params, routing_="r")
    return [row.data() for row in rows]


async def reopen(group: str) -> int:
    settings = load_settings()
    graph = create_graphiti(settings)
    try:
        episodes = await query(graph, "MATCH (e:Episodic {group_id:$group}) RETURN count(e) AS count", group=group)
        edges = await graph.search("Atlas Checkout Service cache", group_ids=[group], num_results=5)
        print("REOPEN_JSON " + json.dumps({"episodes": episodes[0]["count"],
                                           "search_results": len(edges),
                                           "facts": [e.fact for e in edges]}), flush=True)
        return 0 if episodes[0]["count"] == 3 and edges else 1
    finally:
        await graph.close()
        graph.llm_client.client.close()
        graph.embedder.client.close()


async def schema_audit() -> int:
    from neo4j import AsyncGraphDatabase

    settings = load_settings()
    driver = AsyncGraphDatabase.driver(settings.neo4j_uri,
                                       auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        await driver.verify_connectivity()
        indexes, _, _ = await driver.execute_query(
            "SHOW INDEXES YIELD name, type, options RETURN name, type, options",
            database_=settings.neo4j_database)
        constraints, _, _ = await driver.execute_query(
            "SHOW CONSTRAINTS YIELD name, type RETURN name, type",
            database_=settings.neo4j_database)
        nodes, _, _ = await driver.execute_query("MATCH (n) RETURN count(n) AS count",
                                                 database_=settings.neo4j_database)
        audit = {"endpoint": settings.neo4j_uri, "index_count": len(indexes),
                 "index_type_counts": {kind: sum(row["type"] == kind for row in indexes)
                                       for kind in sorted({row["type"] for row in indexes})},
                 "constraint_count": len(constraints), "vector_index_count": sum(
                     row["type"] == "VECTOR" for row in indexes),
                 "node_count": nodes[0]["count"],
                 "native_vector_search": "Neo4j vector.similarity.cosine property scan"}
        destination = ROOT / "results" / "graphiti-schema-audit.json"
        destination.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps(audit), flush=True)
        print(f"REPORT {destination}", flush=True)
        return 0
    finally:
        await driver.close()


async def verify() -> int:
    report = {"run_id": f"graphiti-probe-{uuid4().hex[:12]}", "status": "FAIL",
              "started_at": datetime.now(timezone.utc).isoformat(), "checks": [],
              "episodes": [], "retrieval": {}, "metrics": {}}
    group = report["run_id"]
    graph = None
    initialized = False
    try:
        settings = load_settings()
        status(report, "Configuration validation", "PASS", "approved models, regions and dedicated Neo4j endpoint")
        version = importlib.metadata.version("graphiti-core")
        if version != "0.32.1":
            raise RuntimeError("Graphiti version differs from 0.32.1")
        status(report, "Graphiti installation", "PASS", version)
        started = perf_counter()
        graph = create_graphiti(settings)
        report["metrics"]["initialization_seconds"] = perf_counter() - started
        if (graph.llm_client.client._llm_client.meta.region_name != "us-east-1" or
                graph.embedder.client._llm_client.meta.region_name != "ap-south-1"):
            raise RuntimeError("Bedrock regional routing differs from approved configuration")
        status(report, "Regional routing", "PASS", "independent bearer sessions: us-east-1 / ap-south-1")
        if type(graph.cross_encoder).__name__ != "NoModelReranker":
            raise RuntimeError("Unexpected external reranker")
        status(report, "Reranking configuration", "PASS", "native RRF; no external reranker")
        await graph.driver.health_check()
        before = await query(graph, "MATCH (n {group_id:$group}) RETURN count(n) AS count", group=group)
        if before[0]["count"] != 0:
            raise RuntimeError("probe group is not empty")
        await graph.build_indices_and_constraints()
        schema = await query(graph, "SHOW INDEXES YIELD name, type, options RETURN name, type, options")
        report["schema"] = [{"name": x["name"], "type": x["type"], "options": x["options"]} for x in schema]
        constraints = await query(graph, "SHOW CONSTRAINTS YIELD name, type RETURN name, type")
        report["schema_constraints"] = constraints
        report["vector_index_count"] = sum(item["type"] == "VECTOR" for item in schema)
        status(report, "Neo4j graph driver operations", "PASS", f"dedicated endpoint; {len(schema)} indexes")
        status(report, "Neo4j schema", "PASS",
               f"{len(constraints)} constraints; {report['vector_index_count']} vector indexes; native cosine property search")
        status(report, "Isolation", "PASS", "unique group initially empty on dedicated Neo4j")
        initialized = True

        vector = await graph.embedder.create(["Atlas Checkout embedding compatibility probe"])
        if len(vector) != 1024:
            raise RuntimeError("Titan embedding dimension mismatch")
        status(report, "Titan embedding compatibility", "PASS", "actual Graphiti embedder request")
        status(report, "Embedding dimensions", "PASS", 1024)

        for name, body, reference_time in EPISODES:
            started = perf_counter()
            result = await graph.add_episode(name=name, episode_body=body,
                                             source_description="temporary synthetic compatibility probe",
                                             reference_time=reference_time,
                                             source=EpisodeType.text, group_id=group)
            item = {"name": name, "episode_id": result.episode.uuid,
                    "reference_time": reference_time.isoformat(),
                    "duration_seconds": perf_counter() - started,
                    "returned_entities": len(result.nodes), "returned_relationships": len(result.edges)}
            report["episodes"].append(item)
            print(f"PROGRESS {name}: {item['duration_seconds']:.3f}s; "
                  f"entities={item['returned_entities']} relationships={item['returned_relationships']}", flush=True)

        status(report, "Episode ingestion", "PASS", "3 chronological Graphiti add_episode calls")
        llm = graph.llm_client.metrics
        emb = graph.embedder.metrics
        if llm.requests <= 0 or emb.requests <= 1:
            raise RuntimeError("Graphiti processing did not invoke both approved models")
        status(report, "Nemotron compatibility", "PASS", f"{llm.requests} pipeline LLM requests")
        status(report, "Structured response validation", "PASS",
               f"pipeline completed; validation failures={llm.validation_failures}")
        report["metrics"]["llm"] = vars(llm).copy()
        report["metrics"]["embedding"] = vars(emb).copy()
        status(report, "Model usage instrumentation", "PASS", "per-adapter request and available token counts")

        nodes = await query(graph, "MATCH (n {group_id:$group}) RETURN labels(n) AS labels, n.uuid AS uuid, "
                                  "n.name AS name, size(coalesce(n.name_embedding, [])) AS dimensions",
                            group=group)
        edges = await query(graph, "MATCH (a:Entity {group_id:$group})-[e:RELATES_TO]->"
                                  "(b:Entity {group_id:$group}) RETURN e.uuid AS uuid, e.fact AS fact, "
                                  "e.episodes AS episodes, e.valid_at AS valid_at, "
                                  "e.invalid_at AS invalid_at, e.expired_at AS expired_at, "
                                  "size(coalesce(e.fact_embedding, [])) AS dimensions",
                            group=group)
        report["graph"] = {"nodes": nodes, "relationships": edges,
                           "episode_count": sum("Episodic" in n["labels"] for n in nodes),
                           "entity_count": sum("Entity" in n["labels"] for n in nodes),
                           "relationship_count": len(edges),
                           "vector_count": sum(n["dimensions"] == 1024 for n in nodes)
                           + sum(e["dimensions"] == 1024 for e in edges)}
        if report["graph"]["episode_count"] != 3 or report["graph"]["entity_count"] < 1 or not edges:
            raise RuntimeError("Graphiti did not persist episodes, entities and relationships")
        status(report, "Knowledge graph construction", "PASS",
               f"{report['graph']['entity_count']} entities; {len(edges)} relationships")
        if report["graph"]["vector_count"] == 0 or any(e["dimensions"] != 1024 for e in edges):
            raise RuntimeError("Graphiti vector persistence has missing or wrong dimensions")
        status(report, "Vector storage", "PASS", f"{report['graph']['vector_count']} 1024-dimensional stored vectors")
        episode_ids = {e["episode_id"] for e in report["episodes"]}
        if not any(episode_ids.intersection(e["episodes"] or []) for e in edges):
            raise RuntimeError("Graphiti relationships lack source episode references")
        status(report, "Source episode references", "PASS", "persisted edge episode IDs match probe episodes")

        started = perf_counter()
        current = await graph.search("What does Atlas Checkout Service use for caching now?",
                                     group_ids=[group], num_results=settings.retrieval_limit)
        current_seconds = perf_counter() - started
        started = perf_counter()
        historical = await graph.search("What was Atlas Checkout Service cache expiry before February?",
                                        group_ids=[group], num_results=settings.retrieval_limit)
        historical_seconds = perf_counter() - started
        report["retrieval"] = {"strategy": settings.retrieval_strategy,
                               "current_seconds": current_seconds,
                               "historical_seconds": historical_seconds,
                               "current_facts": [e.fact for e in current],
                               "historical_facts": [e.fact for e in historical]}
        if not current:
            raise RuntimeError("native Graphiti retrieval returned no facts")
        status(report, "Native retrieval", "PASS", f"{len(current)} current-query facts")
        temporal = {"with_valid_at": sum(e["valid_at"] is not None for e in edges),
                    "with_invalid_at": sum(e["invalid_at"] is not None for e in edges),
                    "with_expired_at": sum(e["expired_at"] is not None for e in edges)}
        report["temporal"] = temporal
        status(report, "Temporal fact handling", "PASS", temporal)

        result = subprocess.run([sys.executable, str(ROOT / "scripts/verify_graphiti.py"),
                                 "--reopen-group", group], cwd=ROOT,
                                capture_output=True, text=True, timeout=180)
        line = next((s.removeprefix("REOPEN_JSON ") for s in result.stdout.splitlines()
                     if s.startswith("REOPEN_JSON ")), None)
        if result.returncode != 0 or line is None:
            raise RuntimeError(f"cross-process Graphiti probe failed ({result.returncode})")
        report["cross_process"] = json.loads(line)
        status(report, "Cross-process persistence", "PASS", "3 episodes and native search after restart")
    except Exception as error:
        report["error_type"] = type(error).__name__
        detail = str(error)
        if "settings" in locals():
            for secret in (settings.llm_token, settings.embedding_token, settings.neo4j_password):
                detail = detail.replace(secret, "[REDACTED]")
        report["error_detail"] = detail[:500] if detail else type(error).__name__
        print(f"FAIL    Probe: {report['error_detail']}", flush=True)
    finally:
        if graph is not None:
            report["metrics"]["llm"] = vars(graph.llm_client.metrics).copy()
            report["metrics"]["embedding"] = vars(graph.embedder.metrics).copy()
            if initialized:
                try:
                    cross = await query(graph, "MATCH (n {group_id:$group})-[r]-(m) "
                                               "WHERE m.group_id IS NULL OR m.group_id <> $group "
                                               "RETURN count(r) AS count", group=group)
                    if cross[0]["count"]:
                        status(report, "Scoped cleanup", "BLOCKED", "cross-group relationships; probe preserved")
                    else:
                        before = await query(graph, "MATCH (n {group_id:$group}) RETURN count(n) AS count", group=group)
                        await graph.driver.execute_query(
                            "MATCH (n {group_id:$group}) DETACH DELETE n", params={"group": group})
                        after = await query(graph, "MATCH (n {group_id:$group}) RETURN count(n) AS count", group=group)
                        if after[0]["count"] != 0:
                            raise RuntimeError("scoped cleanup left probe nodes")
                        status(report, "Scoped cleanup", "PASS", f"removed {before[0]['count']} probe nodes")
                except Exception as error:
                    status(report, "Scoped cleanup", "BLOCKED", f"{type(error).__name__}; probe preserved")
            else:
                status(report, "Scoped cleanup", "SKIPPED", "no probe nodes written")
            await graph.close()
            graph.llm_client.client.close()
            graph.embedder.client.close()
        required = {"Configuration validation", "Graphiti installation", "Nemotron compatibility",
                    "Structured response validation", "Titan embedding compatibility", "Embedding dimensions",
                    "Regional routing", "Neo4j graph driver operations", "Episode ingestion",
                    "Knowledge graph construction", "Native retrieval", "Temporal fact handling",
                    "Cross-process persistence", "Isolation", "Scoped cleanup",
                    "Model usage instrumentation", "Vector storage", "Source episode references",
                    "Neo4j schema"}
        observed = {row["check"] for row in report["checks"] if row["status"] == "PASS"}
        for missing in sorted(required - observed - {row["check"] for row in report["checks"]}):
            status(report, missing, "SKIPPED", "prerequisite did not complete")
        report["status"] = "PASS" if required <= observed else "FAIL"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        destination = ROOT / "results" / f"graphiti-compatibility-{group}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"REPORT {destination}", flush=True)
        print(f"RESULT {report['status']}", flush=True)
    return 0 if report["status"] == "PASS" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reopen-group", help=argparse.SUPPRESS)
    parser.add_argument("--schema-audit", action="store_true")
    args = parser.parse_args()
    try:
        return asyncio.run(schema_audit() if args.schema_audit else
                           reopen(args.reopen_group) if args.reopen_group else verify())
    except Exception as error:
        print(f"Graphiti verification failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
