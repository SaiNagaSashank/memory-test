from pathlib import Path

import pytest

from src.providers.mem0_config import load_settings, create_memory


def env():
    return {"AWS_BEARER_TOKEN_BEDROCK": "llm-test-secret",
            "BEDROCK_EMBEDDING_API_KEY": "embedding-test-secret",
            "QDRANT_URL": "http://127.0.0.1:16333"}


def test_regions_credentials_and_dimensions():
    settings = load_settings(environ=env(), env_path=Path("missing.env"))
    assert (settings.llm_region, settings.embedding_region) == ("us-east-1", "ap-south-1")
    assert settings.llm_token != settings.embedding_token
    assert settings.dimensions == 1024
    assert "secret" not in repr(settings)


def test_missing_credentials():
    with pytest.raises(ValueError, match="credentials"):
        load_settings(environ={}, env_path=Path("missing.env"))


def test_rejects_nonisolated_collection(tmp_path):
    settings = load_settings(environ=env(), env_path=Path("missing.env"))
    with pytest.raises(ValueError, match="isolated"):
        create_memory(settings, "mem0", tmp_path / "history.sqlite")


def test_rejects_wrong_dimensions(tmp_path):
    config = (Path(__file__).parents[1] / "configs/mem0.yaml").read_text()
    file = tmp_path / "config.yaml"
    file.write_text(config.replace("embedding_dimensions: 1024", "embedding_dimensions: 512"))
    with pytest.raises(ValueError, match="approved"):
        load_settings(file, Path("missing.env"), env())
