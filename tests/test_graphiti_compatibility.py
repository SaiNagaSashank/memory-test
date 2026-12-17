import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from src.models.bedrock_client import BedrockError, bearer_session
from src.providers.graphiti_bedrock import (BedrockGraphitiEmbedder, BedrockGraphitiLLM,
                                             NoModelReranker)
from src.providers.graphiti_config import create_graphiti, load_settings
from src.providers.graphiti_config import ROOT
from tests.test_graphiti_config import settings


class Answer(BaseModel):
    entity: str


def make_llm(result):
    adapter = object.__new__(BedrockGraphitiLLM)
    LLMClient.__init__(adapter, LLMConfig(model="nvidia.nemotron-super-3-120b",
                                          small_model="nvidia.nemotron-super-3-120b",
                                          max_tokens=2048))
    adapter._pace_init(0)
    adapter.client = SimpleNamespace(generate=lambda prompt, system=None: result)
    return adapter


def test_independent_regional_authentication():
    a = bearer_session("us-east-1", "llm-token")
    b = bearer_session("ap-south-1", "embedding-token")
    assert a._session.get_auth_token(signing_name="bedrock").token == "llm-token"
    assert b._session.get_auth_token(signing_name="bedrock").token == "embedding-token"
    assert a.client("bedrock-runtime").meta.region_name == "us-east-1"
    assert b.client("bedrock-runtime").meta.region_name == "ap-south-1"


def test_async_structured_response_and_usage():
    generated = SimpleNamespace(text='{"entity":"Atlas Checkout Service"}',
                                usage=SimpleNamespace(input_tokens=18, output_tokens=7), sdk_retries=1)
    adapter = make_llm(generated)
    answer = asyncio.run(adapter.generate_response(
        [Message(role="system", content="Extract an entity"),
         Message(role="user", content="Atlas Checkout Service uses Redis")],
        response_model=Answer))
    assert answer == {"entity": "Atlas Checkout Service"}
    assert adapter.metrics.requests == 1 and adapter.metrics.input_tokens == 18
    assert adapter.metrics.output_tokens == 7 and adapter.metrics.retries == 1


def test_structured_validation_retries_and_rejects_invalid():
    adapter = make_llm(SimpleNamespace(text="invalid", usage=None, sdk_retries=0))
    with pytest.raises(ValueError, match="structured response validation failed"):
        asyncio.run(adapter.generate_response([Message(role="user", content="test")], response_model=Answer))
    assert adapter.metrics.requests == 3 and adapter.metrics.validation_failures == 3


def test_embedding_input_shape_and_dimensions():
    adapter = object.__new__(BedrockGraphitiEmbedder)
    adapter._pace_init(0)
    adapter.dimensions = 1024
    adapter.client = SimpleNamespace(embed=lambda text: SimpleNamespace(
        vector=[0.1] * 1024, usage=SimpleNamespace(input_tokens=3, output_tokens=None),
        sdk_retries=0))
    assert len(asyncio.run(adapter.create(["test"]))) == 1024
    assert len(asyncio.run(adapter.create_batch(["one", "two"]))) == 2
    assert adapter.metrics.requests == 3 and adapter.metrics.input_tokens == 9
    with pytest.raises(TypeError):
        asyncio.run(adapter.create(["one", "two"]))
    adapter.client = SimpleNamespace(embed=lambda text: SimpleNamespace(
        vector=[0.1] * 3, usage=None, sdk_retries=0))
    with pytest.raises(ValueError, match="dimensions"):
        asyncio.run(adapter.create("bad"))


def test_bedrock_error_records_retry_without_exposing_secret():
    adapter = make_llm(None)
    def fail(*args, **kwargs):
        raise BedrockError("Converse", "ThrottlingException", 1)
    adapter.client = SimpleNamespace(generate=fail)
    with pytest.raises(BedrockError):
        asyncio.run(adapter.generate_response([Message(role="user", content="test")], response_model=Answer))
    assert adapter.metrics.requests == 1 and adapter.metrics.retries == 1
    assert adapter.metrics.throttles == 1


def test_factory_supplies_every_external_client(monkeypatch):
    captured = {}
    monkeypatch.setattr("graphiti_core.Graphiti", lambda **kwargs: captured.update(kwargs) or captured)
    monkeypatch.setattr("graphiti_core.driver.neo4j_driver.Neo4jDriver", lambda *args, **kwargs: object())
    monkeypatch.setattr("src.providers.graphiti_bedrock.BedrockGraphitiLLM", lambda x: "llm")
    monkeypatch.setattr("src.providers.graphiti_bedrock.BedrockGraphitiEmbedder", lambda x: "embedding")
    result = create_graphiti(settings())
    assert result["llm_client"] == "llm" and result["embedder"] == "embedding"
    assert isinstance(result["cross_encoder"], NoModelReranker)
    assert result["max_coroutines"] == 1
    with pytest.raises(RuntimeError, match="not configured"):
        asyncio.run(result["cross_encoder"].rank("query", ["passage"]))


@pytest.mark.skipif(os.environ.get("RUN_GRAPHITI_INTEGRATION") != "1",
                    reason="live Graphiti compatibility audit disabled")
def test_live_probe_report_and_scoped_cleanup():
    from neo4j import GraphDatabase

    reports = [json.loads(path.read_text(encoding="utf-8")) for path in
               (ROOT / "results").glob("graphiti-compatibility-graphiti-probe-*.json")]
    complete = [item for item in reports if item.get("status") == "PASS"]
    assert complete, "run scripts/verify_graphiti.py first"
    report = max(complete, key=lambda item: item["finished_at"])
    assert len(report["episodes"]) == 3
    assert report["graph"]["episode_count"] == 3
    assert report["graph"]["entity_count"] >= 1
    assert report["graph"]["relationship_count"] >= 1
    assert report["graph"]["vector_count"] >= 1
    assert report["metrics"]["llm"]["requests"] >= 1
    assert report["metrics"]["embedding"]["requests"] >= 1
    assert any(edge["invalid_at"] for edge in report["graph"]["relationships"])
    assert report["cross_process"]["episodes"] == 3
    config = load_settings()
    with GraphDatabase.driver(config.neo4j_uri,
                              auth=(config.neo4j_user, config.neo4j_password),
                              connection_timeout=5) as driver:
        rows = driver.execute_query("MATCH (n {group_id:$group}) RETURN count(n) AS count",
                                    group=report["run_id"], database_=config.neo4j_database).records
        assert rows[0]["count"] == 0


@pytest.mark.skipif(os.environ.get("RUN_GRAPHITI_INTEGRATION") != "1",
                    reason="live Graphiti schema audit disabled")
def test_live_schema_audit():
    audit = json.loads((ROOT / "results/graphiti-schema-audit.json").read_text())
    assert audit["endpoint"].endswith(":7688")
    assert audit["index_count"] >= 1
    assert audit["node_count"] == 0
    assert audit["vector_index_count"] == 0
