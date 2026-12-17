"""Config validation independent of Cognee and live services."""

import os
from pathlib import Path
import sys
from types import ModuleType

from pydantic import ValidationError
import pytest

from src.providers.cognee_config import load_cognee_config

CONFIG = Path(__file__).resolve().parents[1] / "configs/cognee.yaml"
ENV = {
    "AWS_REGION": "us-east-1",
    "AWS_BEARER_TOKEN_BEDROCK": "test-sensitive-token",
    "BEDROCK_EMBEDDING_REGION": "ap-south-1",
    "BEDROCK_EMBEDDING_API_KEY": "test-sensitive-embedding-token",
    "QDRANT_URL": "http://127.0.0.1:16333",
    "QDRANT_API_KEY": "test-sensitive-vector",
    "NEO4J_URI": "bolt://127.0.0.1:7687",
    "NEO4J_PASSWORD": "test-sensitive-graph",
}


def test_config_reads_env_and_excludes_secrets(tmp_path):
    (tmp_path / ".env.setup").write_text("AWS_REGION=us-west-1\nNEO4J_USER=local_user\n", encoding="utf-8")
    (tmp_path / ".env").write_text("AWS_REGION=us-east-1\n", encoding="utf-8")
    config = load_cognee_config(tmp_path, CONFIG, environment=ENV)
    assert config.llm_region == "us-east-1" and config.embedding_region == "ap-south-1"
    assert config.neo4j_user == "local_user"
    assert config.embedding_dimensions == 1024 and config.vector_backend == "lancedb"
    assert config.vector_storage_directory == ".cache/cognee-vectors"
    assert "test-sensitive" not in repr(config) and "test-sensitive" not in config.model_dump_json()
    with pytest.raises(ValidationError) as error:
        load_cognee_config(tmp_path, CONFIG, environment={**ENV, "NEO4J_URI": "bolt://test-sensitive@localhost:7688"})
    assert "test-sensitive" not in str(error.value)


@pytest.mark.parametrize("override", [
    {"NEO4J_URI": "bolt://127.0.0.1:7688"},
    {"AWS_BEARER_TOKEN_BEDROCK": ""},
    {"EMBEDDING_DIMENSIONS": "512"},
    {"BEDROCK_LLM_MODEL_ID": "other"},
    {"COGNEE_VECTOR_STORAGE_PATH": "../../outside"},
])
def test_invalid_model_and_backend_settings_fail_closed(tmp_path, override):
    with pytest.raises(ValueError):
        load_cognee_config(tmp_path, CONFIG, environment={**ENV, **override})


def test_yaml_rejects_secret_and_backend_overrides(tmp_path):
    custom = tmp_path / "cognee.yaml"
    custom.write_text(CONFIG.read_text(encoding="utf-8") + "bearer_token: test-sensitive-yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="through the environment") as error:
        load_cognee_config(tmp_path, custom, environment=ENV)
    assert "test-sensitive" not in str(error.value)
    custom.write_text(CONFIG.read_text(encoding="utf-8").replace("lancedb", "qdrant"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_cognee_config(tmp_path, custom, environment=ENV)


def test_process_config_is_isolated_and_requires_preimport(tmp_path, monkeypatch):
    config = load_cognee_config(tmp_path, CONFIG, environment=ENV)
    current = os.environ.copy()
    monkeypatch.setattr(os, "environ", current)
    monkeypatch.delitem(sys.modules, "cognee", raising=False)
    config.prepare_process(
        tmp_path, "unit-run", vector_storage_path=tmp_path / config.vector_storage_directory
    )
    assert Path(current["COGNEE_ENV_FILE"]).read_bytes() == b""
    assert Path(current["SYSTEM_ROOT_DIRECTORY"]).parent == tmp_path
    assert Path(current["DATA_ROOT_DIRECTORY"]).parent == tmp_path
    assert current["DB_PROVIDER"] == "sqlite"
    assert current["VECTOR_DB_PROVIDER"] == "lancedb"
    assert current["VECTOR_DATASET_DATABASE_HANDLER"] == "lancedb"
    assert current["VECTOR_DB_SUBPROCESS_ENABLED"] == "false"
    assert Path(current["VECTOR_DB_URL"]) == tmp_path / ".cache/cognee-vectors"
    assert current["ENABLE_BACKEND_ACCESS_CONTROL"] == "false"
    assert current["GRAPH_DATABASE_URL"].endswith(":7687")
    assert current["LLM_API_KEY"] == ENV["AWS_BEARER_TOKEN_BEDROCK"]
    assert current["EMBEDDING_API_KEY"] == ENV["BEDROCK_EMBEDDING_API_KEY"]
    assert current["AWS_REGION"] == "us-east-1"
    assert current["EMBEDDING_AWS_REGION"] == "ap-south-1"
    assert "AWS_BEARER_TOKEN_BEDROCK" not in current
    monkeypatch.setitem(sys.modules, "cognee", ModuleType("cognee"))
    with pytest.raises(RuntimeError, match="fresh process"):
        config.prepare_process(tmp_path, "second-run")


def test_process_config_uses_persistent_configured_vector_path(tmp_path, monkeypatch):
    config = load_cognee_config(tmp_path, CONFIG, environment=ENV)
    current = os.environ.copy()
    monkeypatch.setattr(os, "environ", current)
    monkeypatch.delitem(sys.modules, "cognee", raising=False)
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    config.prepare_process(state, "persistent-run")
    assert Path(current["VECTOR_DB_URL"]) == (tmp_path / config.vector_storage_directory).resolve()


def test_dedicated_full_graph_endpoint_is_allowed(tmp_path):
    config = load_cognee_config(tmp_path, CONFIG, environment={**ENV, "NEO4J_URI": "bolt://127.0.0.1:7689"})
    assert config.neo4j_uri == "bolt://127.0.0.1:7689"
