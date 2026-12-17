"""Exercise Cognee 1.6.14 against the approved local backends and synthetic text."""

import asyncio
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, distribution, version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.models import BedrockClient, BedrockError
from src.providers.cognee_config import CogneeConfig, load_cognee_config
from src.providers.bedrock_routing import apply_bounded_retry_policy

SAMPLE = "Service Alpha depends on Service Beta. Service Beta uses Redis for caching."
INSTRUCTIONS = "Extract named entities and directional relationships from this sentence."
REQUIRED_CHECKS = (
    "Cognee installation", "Configuration validation", "Bedrock authentication",
    "Cognee LLM invocation", "Structured output validation", "Cognee embedding invocation",
    "Embedding dimensions", "LanceDB installation compatibility", "Cognee vector engine operations",
    "Cognee Neo4j graph engine operations", "Cognee SQLite and internal storage",
    "Minimal knowledge-processing pipeline", "LanceDB vector persistence", "Pipeline Neo4j storage",
    "Basic retrieval", "Scoped cleanup",
)


class Relationship(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    target: str
    relation: str


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[str]
    relationships: list[Relationship]


def validate_extraction(value: Extraction) -> None:
    """Check semantic evidence as well as the Pydantic schema."""
    names = {name.casefold().strip() for name in value.entities}
    if not {"service alpha", "service beta", "redis"} <= names:
        raise ProbeError("extraction omitted one or more named entities")
    links = {(edge.source.casefold().strip(), edge.target.casefold().strip(),
              edge.relation.casefold().replace("_", " ")) for edge in value.relationships}
    if not any(source == "service alpha" and target == "service beta" and "depend" in relation
               for source, target, relation in links):
        raise ProbeError("extraction omitted the Alpha-to-Beta dependency")
    if not any(source == "service beta" and target == "redis"
               and any(term in relation for term in ("use", "cach")) for source, target, relation in links):
        raise ProbeError("extraction omitted the Beta-to-Redis caching relationship")


class ProbeError(RuntimeError):
    """A safe diagnostic produced by the compatibility probe."""


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    evidence: str | dict


class Report:
    def __init__(self) -> None:
        self.checks: dict[str, Check] = {}

    def record(self, name: str, status: str, evidence: str | dict) -> None:
        self.checks[name] = Check(name, status, evidence)
        print(f"{status:7} {name}: {evidence}", flush=True)

    def failure(self, name: str, error: Exception) -> None:
        safe = str(error) if isinstance(error, (BedrockError, ProbeError)) else type(error).__name__
        self.record(name, "FAIL", safe)

    def finish(self, target: Path) -> int:
        for name in REQUIRED_CHECKS:
            if name not in self.checks:
                self.record(name, "BLOCKED", "prerequisite check did not complete")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps([asdict(check) for check in self.checks.values()], indent=2), encoding="utf-8")
        return int(any(self.checks[name].status != "PASS" for name in REQUIRED_CHECKS))


async def _direct_bedrock(config: CogneeConfig, report: Report) -> None:
    try:
        import litellm
        started = perf_counter()
        generation = await litellm.acompletion(
            model=f"bedrock/{config.llm_model}", api_key=config.llm_bearer_token.get_secret_value(),
            aws_region_name=config.llm_region, num_retries=0,
            messages=[{"role": "user", "content": "Reply with the word OK."}],
            max_tokens=32, timeout=config.read_timeout,
        )
        usage = getattr(generation, "usage", None)
        if not generation.choices or not generation.choices[0].message.content:
            raise ProbeError("Nemotron returned an empty response")
        report.record("Bedrock authentication", "PASS", {
                "region": config.llm_region, "auth": "AWS_BEARER_TOKEN_BEDROCK", "model": config.llm_model,
                "elapsed_seconds": round(perf_counter() - started, 3),
                "usage": {key: getattr(usage, key, None) for key in ("prompt_tokens", "completion_tokens", "total_tokens")} if usage else None,
            })
        try:
            started = perf_counter()
            structured = await litellm.acompletion(
                model=f"bedrock/{config.llm_model}", api_key=config.llm_bearer_token.get_secret_value(),
                aws_region_name=config.llm_region, num_retries=0,
                messages=[{"role": "user", "content": f"{INSTRUCTIONS}\n{SAMPLE}"}],
                response_format=Extraction, max_tokens=config.max_tokens, timeout=config.read_timeout,
            )
            value = Extraction.model_validate_json(structured.choices[0].message.content)
            validate_extraction(value)
            report.record("Direct Bedrock structured output", "PASS", {
                "region": config.llm_region, "model": config.llm_model,
                "elapsed_seconds": round(perf_counter() - started, 3), "graph": value.model_dump(),
                "usage": getattr(structured, "usage", None).model_dump() if getattr(structured, "usage", None) else None,
            })
        except Exception as error:
            report.failure("Direct Bedrock structured output", error)
        try:
            started = perf_counter()
            embeddings = []
            for text in (SAMPLE, "Redis is a cache."):
                embeddings.append(await litellm.aembedding(
                    model=f"bedrock/{config.embedding_model}", api_key=config.embedding_api_key.get_secret_value(),
                    aws_region_name=config.embedding_region, num_retries=0,
                    input=[text], dimensions=config.embedding_dimensions,
                ))
            widths = [len(response.data[0].embedding) for response in embeddings]
            if widths != [config.embedding_dimensions, config.embedding_dimensions]:
                raise ProbeError("Titan returned an unexpected embedding width")
            report.record("Direct Bedrock embedding batch", "PASS", {
                "region": config.embedding_region, "model": config.embedding_model, "dimensions": widths,
                "request_count": len(embeddings), "elapsed_seconds": round(perf_counter() - started, 3),
                "usage": [response.usage.model_dump() if getattr(response, "usage", None) else None
                          for response in embeddings],
            })
        except Exception as error:
            report.failure("Direct Bedrock embedding batch", error)
    except Exception as error:
        report.failure("Bedrock authentication", error)


async def _check_cognee_models(config: CogneeConfig, report: Report) -> Extraction | None:
    from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import get_embedding_engine
    from cognee.infrastructure.llm.LLMGateway import LLMGateway
    from cognee.infrastructure.llm.structured_output_framework.litellm_native.get_native_client import get_native_client

    extraction = None
    try:
        client = get_native_client()
        apply_bounded_retry_policy(client.acreate_structured_output, config._embedding_route.stats,
                                   name="llm_retries")
        if client.model != f"bedrock/{config.llm_model}":
            raise ProbeError("Cognee resolved an unexpected LLM")
        if (client.api_key != config.llm_bearer_token.get_secret_value()
                or client.llm_args.get("aws_region_name") != config.llm_region):
            raise ProbeError("Cognee LLM credential or region is not explicitly configured")
        text = await asyncio.wait_for(
            LLMGateway.acreate_structured_output("Reply with the word OK.", "Answer briefly.", str,
                                                timeout=config.read_timeout, num_retries=0),
            timeout=config.read_timeout + config.connect_timeout,
        )
        if not isinstance(text, str) or not text.strip():
            raise ProbeError("Cognee LLM did not return text")
        report.record("Cognee LLM invocation", "PASS", {
            "model": client.model, "region": client.llm_args["aws_region_name"],
            "auth": "AWS_BEARER_TOKEN_BEDROCK", "framework": "litellm_native",
            "retries": config._embedding_route.stats["llm_retries"],
            "retry_wait_seconds": round(config._embedding_route.stats["llm_retries_waiting_seconds"], 3),
        })
        try:
            started = perf_counter()
            extraction = await asyncio.wait_for(
                LLMGateway.acreate_structured_output(SAMPLE, INSTRUCTIONS, Extraction,
                                                    timeout=config.read_timeout, num_retries=0),
                timeout=(config.read_timeout + config.connect_timeout) * config.total_attempts,
            )
            validate_extraction(extraction)
            raw_usage = getattr(getattr(extraction, "_raw_response", None), "usage", None)
            report.record("Structured output validation", "PASS", {
                "graph": extraction.model_dump(), "elapsed_seconds": round(perf_counter() - started, 3),
                "usage": {key: getattr(raw_usage, key, None) for key in
                          ("prompt_tokens", "completion_tokens", "total_tokens")} if raw_usage else None,
            })
        except Exception as error:
            extraction = None
            report.failure("Structured output validation", error)
    except Exception as error:
        report.failure("Cognee LLM invocation", error)

    try:
        embedding_stage = "resolve_engine"
        engine = get_embedding_engine()
        embedding_stage = "set_retry_policy"
        apply_bounded_retry_policy(engine._embed_request, config._embedding_route.stats)
        embedding_stage = "validate_engine_credentials"
        if engine.model != f"bedrock/{config.embedding_model}" or engine.mock:
            raise ProbeError("Cognee resolved an unexpected or mocked embedding engine")
        if (engine.api_key != config.embedding_api_key.get_secret_value()
                or engine.api_key == config.llm_bearer_token.get_secret_value()):
            raise ProbeError("Cognee embedding engine did not receive its dedicated credential")
        embedding_stage = "invoke_engine"
        result = await asyncio.wait_for(engine.embed_text([SAMPLE]), timeout=config.read_timeout + config.connect_timeout)
        if config._embedding_route.last_region != config.embedding_region:
            raise ProbeError("Cognee Titan request did not use the configured embedding region")
        if len(result) != 1:
            raise ProbeError("Cognee embedding engine did not return exactly one vector")
        try:
            tokens = result.tokens
        except (AttributeError, ValueError):
            tokens = None
        report.record("Cognee embedding invocation", "PASS", {
            "model": engine.model, "region": config._embedding_route.last_region,
            "auth": "BEDROCK_EMBEDDING_API_KEY", "cognee_input_tokens": tokens,
            "request_count": config._embedding_route.stats["requests"],
            "throttled": config._embedding_route.stats["throttled"],
            "retries": config._embedding_route.stats["retries"],
            "waiting_seconds": round(config._embedding_route.stats["waiting_seconds"], 3),
            "retry_wait_seconds": round(config._embedding_route.stats["retries_waiting_seconds"], 3),
            "llm_throttled": config._embedding_route.stats["llm_retries_throttled"],
            "llm_retries": config._embedding_route.stats["llm_retries"],
            "llm_retry_wait_seconds": round(config._embedding_route.stats["llm_retries_waiting_seconds"], 3),
            "latency_seconds": round(config._embedding_route.elapsed_seconds, 3),
        })
        dimensions = len(result[0])
        report.record("Embedding dimensions", "PASS" if dimensions == config.embedding_dimensions else "FAIL",
                      {"observed": dimensions, "configured": config.embedding_dimensions})
    except Exception as error:
        report.failure("Cognee embedding invocation", ProbeError(
            f"{embedding_stage}: {type(error).__name__}"
        ))
    return extraction


def _check_lancedb_compatibility(report: Report) -> None:
    try:
        adapter_file = distribution("cognee").locate_file(
            "cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py"
        )
        factory_file = distribution("cognee").locate_file(
            "cognee/infrastructure/databases/vector/create_vector_engine.py"
        )
        if version("cognee") != "1.6.14" or not Path(adapter_file).is_file() or not Path(factory_file).is_file():
            raise ProbeError("installed Cognee does not match the approved native vector engine")
        factory_source = Path(factory_file).read_text(encoding="utf-8")
        adapter_source = Path(adapter_file).read_text(encoding="utf-8")
        if 'vector_db_provider.lower() == "lancedb"' not in factory_source or not all(
            method in adapter_source for method in ("async def search(", "async def create_data_points(")
        ):
            raise ProbeError("installed Cognee LanceDB adapter is missing required vector operations")
        report.record("LanceDB installation compatibility", "PASS", {
            "lancedb_version": version("lancedb"), "cognee_version": version("cognee"),
            "integration": "Cognee native LanceDBAdapter",
        })
    except Exception as error:
        report.failure("LanceDB installation compatibility", error)


def _jsonable(value) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(value, default=str, ensure_ascii=False).casefold()


async def _check_lancedb_pipeline(config: CogneeConfig, state: Path, run_id: str, report: Report) -> bool:
    import cognee
    from cognee.infrastructure.databases.graph.config import get_graph_context_config
    from cognee.infrastructure.databases.graph.get_graph_engine import create_graph_engine
    from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import get_embedding_engine
    from cognee.infrastructure.databases.vector.get_vector_engine import get_vector_engine_async
    from cognee.modules.search.types import SearchType
    from cognee.modules.users.methods.get_default_user import get_default_user

    dataset_name = f"{config.dataset_prefix}-{run_id[:20]}"
    vector_path = (state / config.vector_storage_directory).resolve()
    graph = None
    vector = None
    dataset_attempted = False
    cleaned = False
    try:
        get_embedding_engine()
        vector = await get_vector_engine_async()
        actual_vector = vector._engine()
        actual_path = actual_vector.url
        if os.name == "nt" and actual_path.startswith("\\\\?\\"):
            actual_path = actual_path[4:]
        if (actual_vector.__class__.__name__ != "LanceDBAdapter" or actual_vector.name != "LanceDB"
                or Path(actual_path).resolve() != vector_path):
            raise ProbeError(
                "Cognee resolved an unexpected vector engine or storage path "
                f"({actual_vector.__class__.__name__}, {actual_vector.name}, {actual_path})"
            )
        report.record("Cognee vector engine operations", "PASS", {
            "engine": actual_vector.__class__.__name__, "path": str(vector_path),
            "handler": "lancedb", "subprocess": False,
        })

        dataset_attempted = True
        added = await asyncio.wait_for(cognee.add(SAMPLE, dataset_name=dataset_name),
                                       config.read_timeout * config.total_attempts)
        user = await get_default_user()
        from cognee.modules.data.methods import get_authorized_existing_datasets
        datasets = await get_authorized_existing_datasets([dataset_name], "read", user, strict=True)
        dataset_id = str(datasets[0].id)
        await asyncio.wait_for(cognee.cognify(datasets=dataset_name, extractor="llm"),
                                config.read_timeout * config.total_attempts * 4)
        report.record("Minimal knowledge-processing pipeline", "PASS", {
            "dataset": dataset_name, "input": "synthetic sample", "cognify": "completed",
            "documents_added": len(added) if isinstance(added, (list, tuple)) else 1,
        })

        collections = await vector.get_collection_names()
        rows_by_collection = {}
        for collection_name in collections:
            ids = await vector.get_data_point_ids(collection_name)
            if ids:
                rows_by_collection[collection_name] = ids
        if not rows_by_collection:
            raise ProbeError("Cognee completed cognify without storing LanceDB vectors")
        dimensions = await vector.get_stored_vector_size()
        if dimensions != config.embedding_dimensions:
            raise ProbeError(f"LanceDB stored vector width {dimensions} does not match 1024")
        vector_hits = []
        for collection_name in rows_by_collection:
            hits = await vector.search(collection_name, query_text=SAMPLE, limit=10, include_payload=True)
            vector_hits.extend(hits)
        if not vector_hits:
            raise ProbeError("LanceDB vector search returned no stored points")
        payload_text = _jsonable([hit.payload for hit in vector_hits])
        if "service alpha" not in payload_text or "service beta" not in payload_text:
            raise ProbeError("LanceDB vector payload did not preserve the synthetic source text")
        report.record("LanceDB vector persistence", "PASS", {
            "collections_with_rows": {name: len(ids) for name, ids in rows_by_collection.items()},
            "stored_dimensions": dimensions, "retrieved_vector_hits": len(vector_hits),
            "source_metadata_available": "source" in payload_text or "document" in payload_text,
        })

        graph_config = get_graph_context_config()
        if (graph_config["graph_database_provider"] != "neo4j"
                or graph_config["graph_database_url"] != config.neo4j_uri):
            raise ProbeError("Cognee did not resolve the configured Neo4j graph engine")
        graph = create_graph_engine(**graph_config)
        if graph.__class__.__name__ != "Neo4jAdapter":
            raise ProbeError("Cognee resolved an unexpected graph engine")
        graph_nodes = await graph.query(
            "MATCH (n) WHERE $dataset_id IN coalesce(n.source_dataset_ids, []) "
            "RETURN n.id AS id, n.name AS name",
            {"dataset_id": dataset_id},
        )
        graph_edges = await graph.query(
            "MATCH (a)-[r]->(b) WHERE $dataset_id IN coalesce(r.source_dataset_ids, []) "
            "RETURN a.name AS source, type(r) AS relation, b.name AS target",
            {"dataset_id": dataset_id},
        )
        names = {str(row.get("name", "")).casefold() for row in graph_nodes}
        edges = [(str(row.get("source", "")).casefold(), str(row.get("target", "")).casefold(),
                  str(row.get("relation", "")).casefold()) for row in graph_edges]
        if not {"service alpha", "service beta", "redis"} <= names:
            raise ProbeError("Neo4j does not contain all source-scoped pipeline entities")
        if not any("service alpha" in source and "service beta" in target for source, target, _ in edges):
            raise ProbeError("Neo4j does not contain the source-scoped Alpha-to-Beta relationship")
        if not any("service beta" in source and "redis" in target for source, target, _ in edges):
            raise ProbeError("Neo4j does not contain the source-scoped Beta-to-Redis relationship")
        report.record("Pipeline Neo4j storage", "PASS", {
            "engine": graph.__class__.__name__, "dataset_id": dataset_id,
            "entities": sorted(names), "relationships": len(edges),
        })

        retrieved = await asyncio.wait_for(
            cognee.search("Which service uses Redis for caching?", query_type=SearchType.CHUNKS,
                          datasets=dataset_name, top_k=5),
            config.read_timeout * config.total_attempts,
        )
        retrieved_text = _jsonable(retrieved)
        if "service beta" not in retrieved_text or "redis" not in retrieved_text:
            raise ProbeError("Cognee retrieval did not return evidence for the Redis caching statement")
        report.record("Basic retrieval", "PASS", {
            "query_type": "CHUNKS", "dataset_id": dataset_id, "results": len(retrieved),
            "evidence": "retrieved text contains Service Beta and Redis",
        })

        return True
    except Exception as error:
        if "Minimal knowledge-processing pipeline" not in report.checks:
            report.failure("Minimal knowledge-processing pipeline", error)
        elif "LanceDB vector persistence" not in report.checks:
            report.failure("LanceDB vector persistence", error)
        elif "Pipeline Neo4j storage" not in report.checks:
            report.failure("Pipeline Neo4j storage", error)
        else:
            report.failure("Basic retrieval", error)
        return False
    finally:
        if graph is not None:
            await graph.close()
        if dataset_attempted:
            try:
                if "dataset_id" not in locals():
                    user = await get_default_user()
                    from cognee.modules.data.methods import get_authorized_existing_datasets
                    datasets = await get_authorized_existing_datasets(
                        [dataset_name], "read", user, strict=False
                    )
                    if datasets:
                        dataset_id = str(datasets[0].id)
                if "dataset_id" in locals():
                    await asyncio.wait_for(
                        cognee.forget(dataset=dataset_name), config.read_timeout
                    )
                if vector is not None:
                    for collection_name, point_ids in locals().get("rows_by_collection", {}).items():
                        if point_ids:
                            await vector.delete_data_points(collection_name, point_ids)
                    await vector.close()
                    vector = None
                    import shutil
                    shutil.rmtree(vector_path, ignore_errors=False)
                    if vector_path.exists():
                        raise ProbeError("temporary LanceDB probe directory remains")
                verify_graph = create_graph_engine(**get_graph_context_config())
                remaining_nodes = await verify_graph.query(
                    "MATCH (n) WHERE $dataset_id IN coalesce(n.source_dataset_ids, []) RETURN n.id AS id",
                    {"dataset_id": dataset_id},
                ) if "dataset_id" in locals() else []
                remaining_edges = await verify_graph.query(
                    "MATCH ()-[r]->() WHERE $dataset_id IN coalesce(r.source_dataset_ids, []) "
                    "RETURN type(r) AS relation",
                    {"dataset_id": dataset_id},
                ) if "dataset_id" in locals() else []
                await verify_graph.close()
                if remaining_nodes or remaining_edges:
                    raise ProbeError("Neo4j still contains graph data after deleting the probe dataset")
                cleaned = True
                report.record("Scoped cleanup", "PASS", "probe dataset removed from Neo4j, LanceDB, SQLite, and local files")
            except Exception as error:
                report.failure("Scoped cleanup", error)
        if vector is not None:
            try:
                await vector.close()
            except Exception as error:
                report.failure("Scoped cleanup", error)


async def _check_relational(state: Path, report: Report) -> None:
    from cognee.base_config import get_base_config
    from cognee.infrastructure.databases.relational.get_relational_engine import get_relational_engine
    from cognee.infrastructure.files.storage import get_file_storage
    from cognee.infrastructure.files.storage.LocalFileStorage import LocalFileStorage
    from sqlalchemy import text

    try:
        settings = get_base_config()
        roots = [Path(settings.data_root_directory), Path(settings.system_root_directory)]
        if any(not root.resolve().is_relative_to(state) for root in roots):
            raise ProbeError("Cognee local storage escaped the probe directory")
        database = get_relational_engine().engine
        try:
            if database.dialect.name != "sqlite" or not Path(database.url.database).resolve().is_relative_to(state):
                raise ProbeError("Cognee relational database is not isolated SQLite")
            async with database.connect() as connection:
                if (await connection.execute(text("SELECT 1"))).scalar_one() != 1:
                    raise ProbeError("unexpected relational probe result")
        finally:
            await database.dispose()
        storage = get_file_storage(str(roots[0]))
        if not isinstance(storage.storage, LocalFileStorage):
            raise ProbeError("Cognee selected an unexpected internal file store")
        await storage.store("probe.txt", SAMPLE)
        async with storage.open("probe.txt") as source:
            if source.read() != SAMPLE:
                raise ProbeError("local storage did not round-trip the synthetic input")
        report.record("Cognee SQLite and internal storage", "PASS", "isolated SQLite query and local file roundtrip")
    except Exception as error:
        report.failure("Cognee SQLite and internal storage", error)


async def _check_graph(config: CogneeConfig, run_id: str, report: Report,
                       extraction: Extraction | None) -> bool:
    from cognee.infrastructure.databases.graph.config import get_graph_context_config
    from cognee.infrastructure.databases.graph.get_graph_engine import create_graph_engine
    from cognee.infrastructure.databases.graph.neo4j_driver.adapter import Neo4jAdapter
    from cognee.infrastructure.engine import DataPoint

    class ProbeNode(DataPoint):
        name: str
        compatibility_run: str

    owned_ids: list[str] = []
    graph = None
    cleaned = False
    params = {"run": run_id, "ids": owned_ids}
    try:
        graph_config = get_graph_context_config()
        if (graph_config["graph_database_url"] != config.neo4j_uri or graph_config["graph_database_name"] != "neo4j"
                or graph_config["graph_database_provider"] != "neo4j"):
            raise ProbeError("Cognee resolved an unexpected graph endpoint or database")
        # The higher-level handle also initializes a shared schema constraint.
        # This data-only probe exercises the configured factory without that side effect.
        graph = create_graph_engine(**graph_config)
        if not isinstance(graph, Neo4jAdapter):
            raise ProbeError("Cognee resolved an unexpected graph engine")
        label = "COGNEE_COMPAT_DEPENDS_ON"
        scope = {"compatibility_run": run_id}
        if extraction is None:
            names = ("Service Alpha", "Service Beta")
        else:
            by_name = {name.casefold().strip(): name for name in extraction.entities}
            names = (by_name["service alpha"], by_name["service beta"])
        left, right = (ProbeNode(id=uuid4(), name=name, **scope) for name in names)
        for node in (left, right):
            node_id = str(node.id)
            if await asyncio.wait_for(graph.has_node(node_id), config.read_timeout):
                raise ProbeError("temporary graph ID is already in use")
            owned_ids.append(node_id)
            await asyncio.wait_for(graph.add_node(node), config.read_timeout)
        await asyncio.wait_for(graph.add_edges([(str(left.id), str(right.id), label, scope)]), config.read_timeout)
        recovered = await asyncio.wait_for(graph.get_nodes(owned_ids), config.read_timeout)
        successors = await asyncio.wait_for(graph.get_successors(str(left.id), label), config.read_timeout)
        edges = await asyncio.wait_for(graph.get_edges(str(left.id)), config.read_timeout)
        expected_edge = (str(left.id), str(right.id), {"relationship_name": label})
        if {node["name"] for node in recovered} != set(names) or not any(
            node["id"] == str(right.id) for node in successors
        ) or expected_edge not in edges:
            raise ProbeError("Neo4j did not return the scoped nodes and relationship")
        report.record("Cognee Neo4j graph engine operations", "PASS", {
            "engine": graph.__class__.__name__, "nodes": list(names), "relationship": label,
            "input": "Cognee extraction" if extraction is not None else "synthetic probe",
        })
    except Exception as error:
        if getattr(error, "code", "") == "Neo.ClientError.Procedure.ProcedureNotFound":
            report.record("Cognee Neo4j graph engine operations", "BLOCKED",
                          "A required APOC procedure is missing on the dedicated Cognee Neo4j instance")
        else:
            report.failure("Cognee Neo4j graph engine operations", error)
    finally:
        if graph is not None:
            try:
                if owned_ids:
                    await asyncio.wait_for(graph.query(
                        "MATCH (n {compatibility_run: $run}) WHERE n.id IN $ids DETACH DELETE n", params,
                    ), config.read_timeout)
                    leftovers = await asyncio.wait_for(graph.query(
                        "MATCH (n) WHERE n.id IN $ids RETURN n.id AS id", {"ids": owned_ids},
                    ), config.read_timeout)
                    if leftovers:
                        raise ProbeError("temporary graph nodes remain")
                cleaned = True
            except Exception as error:
                report.failure("Scoped cleanup", error)
                print(f"Cleanup run ID: {run_id}, created node IDs: {owned_ids}", flush=True)
            finally:
                await graph.close()
    return cleaned


async def _run(config: CogneeConfig, state: Path, run_id: str, report: Report) -> bool:
    config.prepare_process(
        state, run_id, vector_storage_path=state / config.vector_storage_directory
    )
    try:
        import cognee
        if cognee.__version__ != config.cognee_version:
            raise ProbeError("imported Cognee version does not match configuration")
        report.record("Cognee installation", "PASS", cognee.__version__)
    except Exception as error:
        report.failure("Cognee installation", error)
        return False
    _check_lancedb_compatibility(report)
    await _direct_bedrock(config, report)
    extraction = await _check_cognee_models(config, report)
    await _check_relational(state, report)
    graph_cleaned = await _check_graph(config, run_id, report, extraction)
    pipeline_cleaned = await _check_lancedb_pipeline(config, state, run_id, report)
    return graph_cleaned and pipeline_cleaned


def main() -> int:
    report = Report()
    try:
        config = load_cognee_config(ROOT)
        report.record("Configuration validation", "PASS", config.model_dump())
        if version("cognee") != config.cognee_version:
            raise ProbeError("installed Cognee version does not match configuration")
        cache = ROOT / ".cache"
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="cognee-compat-", dir=cache) as directory:
            cleaned = asyncio.run(_run(config, Path(directory).resolve(), uuid4().hex, report))
        if cleaned and "Scoped cleanup" not in report.checks:
            report.record("Scoped cleanup", "PASS", "Neo4j probe IDs absent and temporary local state removed")
    except (OSError, ValueError, ValidationError, PackageNotFoundError, ProbeError) as error:
        if "Configuration validation" not in report.checks:
            report.failure("Configuration validation", error)
        elif "Cognee installation" not in report.checks:
            report.failure("Cognee installation", error)
        else:
            report.failure("Scoped cleanup", error)
    except Exception as error:
        report.failure("Verifier execution", error)
    return report.finish(ROOT / "results/cognee-compatibility.json")


if __name__ == "__main__":
    sys.exit(main())
