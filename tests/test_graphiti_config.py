from pathlib import Path

import pytest
import yaml

from src.providers.graphiti_config import ROOT, load_settings


def env():
    return {"AWS_BEARER_TOKEN_BEDROCK": "llm-test-token",
            "BEDROCK_EMBEDDING_API_KEY": "embedding-test-token",
            "GRAPHITI_NEO4J_URI": "bolt://127.0.0.1:7688",
            "GRAPHITI_NEO4J_USER": "neo4j",
            "GRAPHITI_NEO4J_PASSWORD": "graph-test-password"}


def settings(**changes):
    values = env()
    values.update(changes)
    return load_settings(env_path=Path("missing.env"), setup_path=Path("missing.setup"), environ=values)


def test_configuration_and_credential_protection():
    config = settings()
    assert config.llm_model == "nvidia.nemotron-super-3-120b"
    assert config.embedding_model == "amazon.titan-embed-text-v2:0"
    assert config.llm_region == "us-east-1" and config.embedding_region == "ap-south-1"
    assert config.dimensions == 1024 and config.max_coroutines == 1
    assert "test-token" not in repr(config) and "graph-test-password" not in repr(config)
    assert "test-token" not in (ROOT / "configs/graphiti.yaml").read_text()


@pytest.mark.parametrize("changes", [
    {"AWS_BEARER_TOKEN_BEDROCK": ""}, {"BEDROCK_EMBEDDING_API_KEY": ""},
    {"GRAPHITI_NEO4J_PASSWORD": ""},
    {"GRAPHITI_NEO4J_URI": "bolt://127.0.0.1:7689"},
    {"GRAPHITI_NEO4J_URI": "bolt://127.0.0.1:7687"},
    {"GRAPHITI_NEO4J_URI": "bolt://user:password@127.0.0.1:7688"},
])
def test_rejects_missing_credentials_or_wrong_graph(changes):
    with pytest.raises(ValueError):
        settings(**changes)


@pytest.mark.parametrize("change", [
    {"embedding_dimensions": 1536}, {"llm_model": "openai"},
    {"max_coroutines": 8}, {"retrieval_strategy": "cross_encoder"},
])
def test_rejects_unapproved_config(tmp_path, change):
    raw = yaml.safe_load((ROOT / "configs/graphiti.yaml").read_text())
    raw.update(change)
    path = tmp_path / "graphiti.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load_settings(config_path=path, env_path=Path("missing.env"),
                      setup_path=Path("missing.setup"), environ=env())
