"""Validated process configuration for the Cognee compatibility probe."""

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, field_validator
import yaml

from ..models.bedrock_client import NEMOTRON, TITAN


class CogneeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    _embedding_route: object | None = PrivateAttr(default=None)

    cognee_version: Literal["1.6.14"]
    llm_provider: Literal["bedrock"]
    llm_model: Literal["nvidia.nemotron-super-3-120b"]
    embedding_provider: Literal["bedrock"]
    embedding_model: Literal["amazon.titan-embed-text-v2:0"]
    embedding_dimensions: Literal[1024]
    vector_backend: Literal["lancedb"]
    vector_storage_directory: str = Field(min_length=1)
    graph_backend: Literal["neo4j"]
    relational_backend: Literal["sqlite"]
    internal_storage: Literal["local"]
    dataset_prefix: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,31}$")
    namespace_prefix: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,31}$")
    log_level: Literal["WARNING", "ERROR", "CRITICAL"]
    connect_timeout: float = Field(gt=0, allow_inf_nan=False)
    read_timeout: float = Field(gt=0, allow_inf_nan=False)
    total_attempts: int = Field(ge=1, le=3)
    max_tokens: int = Field(ge=1, le=4096)
    retrieval_default_strategy: Literal["chunks"] = "chunks"
    retrieval_max_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_max_context_chars: int = Field(default=12000, ge=256, le=100000)

    llm_region: Literal["us-east-1"]
    embedding_region: Literal["ap-south-1"]
    llm_bearer_token: SecretStr = Field(exclude=True, repr=False)
    embedding_api_key: SecretStr = Field(exclude=True, repr=False)
    neo4j_uri: str
    neo4j_user: str = Field(min_length=1)
    neo4j_password: SecretStr = Field(exclude=True, repr=False)

    @field_validator("llm_bearer_token", "embedding_api_key", "neo4j_password")
    @classmethod
    def check_secret(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        if not raw.strip() or raw.startswith("replace-with-"):
            raise ValueError("configure the required credential in the environment")
        return value

    @field_validator("vector_storage_directory")
    @classmethod
    def check_vector_storage_directory(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("use a project-relative LanceDB storage directory")
        return path.as_posix()

    @field_validator("neo4j_uri")
    @classmethod
    def check_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if (any(char.isspace() for char in value)
                or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username is not None or url.query or url.fragment
                or url.path or url.scheme != "bolt" or url.port not in (7687, 7689)):
            raise ValueError("use an approved dedicated local Cognee Bolt endpoint")
        return value

    def prepare_process(
        self, state_directory: Path, run_id: str, *, vector_storage_path: Path | None = None,
        resume: bool = False,
    ) -> None:
        """Apply settings once, before importing Cognee and creating its cached engines."""
        if "cognee" in sys.modules:
            raise RuntimeError("configure Cognee in a fresh process before importing it")
        state = state_directory.resolve()
        if vector_storage_path is None:
            vector_store = Path(self.vector_storage_directory).resolve()
        else:
            vector_store = vector_storage_path.resolve()
            if not vector_store.is_relative_to(state):
                raise ValueError("isolated LanceDB storage must remain under the temporary run directory")
        empty_env = state / ".env"
        if resume:
            if not empty_env.is_file():
                raise FileNotFoundError("Cognee run state is missing its environment marker")
        else:
            empty_env.touch(exist_ok=False)
        from .bedrock_routing import BedrockEmbeddingRoute
        route = BedrockEmbeddingRoute(self.embedding_region)
        route.install()
        self._embedding_route = route

        overrides = {
            "COGNEE_ENV_FILE": str(empty_env),
            "SYSTEM_ROOT_DIRECTORY": str(state / "system"),
            "DATA_ROOT_DIRECTORY": str(state / "data"),
            "DB_PROVIDER": self.relational_backend,
            "DB_PATH": str(state),
            "DB_NAME": f"{self.namespace_prefix}-{run_id}",
            "GRAPH_DATABASE_PROVIDER": self.graph_backend,
            "GRAPH_DATASET_DATABASE_HANDLER": "neo4j",
            "GRAPH_DATABASE_URL": self.neo4j_uri,
            "GRAPH_DATABASE_NAME": "neo4j",
            "GRAPH_DATABASE_USERNAME": self.neo4j_user,
            "GRAPH_DATABASE_PASSWORD": self.neo4j_password.get_secret_value(),
            "VECTOR_DB_PROVIDER": self.vector_backend,
            "VECTOR_DB_URL": str(vector_store),
            "VECTOR_DB_KEY": "",
            "VECTOR_DB_NAME": f"{self.namespace_prefix}-{run_id}",
            "VECTOR_DB_SUBPROCESS_ENABLED": "false",
            "VECTOR_DATASET_DATABASE_HANDLER": "lancedb",
            # The existing Neo4j instance is Community edition and cannot create
            # one database per dataset. This probe uses one unique dataset and
            # verifies/deletes only its provenance-scoped graph records.
            "ENABLE_BACKEND_ACCESS_CONTROL": "false",
            "LLM_PROVIDER": self.llm_provider,
            "LLM_MODEL": f"bedrock/{self.llm_model}",
            "LLM_API_KEY": self.llm_bearer_token.get_secret_value(),
            "LLM_ARGS": '{"aws_region_name":"us-east-1","num_retries":0}',
            "LLM_ENDPOINT": "",
            "LLM_MAX_COMPLETION_TOKENS": str(self.max_tokens),
            "LLM_CALL_CAPTURE_ENABLED": "false",
            "STRUCTURED_OUTPUT_FRAMEWORK": "litellm_native",
            "EMBEDDING_PROVIDER": self.embedding_provider,
            "EMBEDDING_MODEL": f"bedrock/{self.embedding_model}",
            "EMBEDDING_API_KEY": self.embedding_api_key.get_secret_value(),
            "EMBEDDING_ENDPOINT": "",
            "EMBEDDING_DIMENSIONS": str(self.embedding_dimensions),
            "AWS_REGION": self.llm_region,
            "AWS_DEFAULT_REGION": self.llm_region,
            "AWS_REGION_NAME": self.llm_region,
            "EMBEDDING_AWS_REGION": self.embedding_region,
            "EMBEDDING_MAX_CONCURRENT_REQUESTS": "1",
            "EMBEDDING_BATCH_SIZE": "1",
            "EMBEDDING_RETRY_ATTEMPTS": "5",
            "LLM_MAX_CONCURRENT_REQUESTS": "1",
            "LLM_RETRY_ATTEMPTS": "5",
            "LOG_LEVEL": self.log_level,
            "COGNEE_LOG_FILE": "false",
            "TELEMETRY_DISABLED": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        os.environ.update(overrides)
        for name in ("AWS_BEARER_TOKEN_BEDROCK", "FALLBACK_MODEL", "FALLBACK_API_KEY", "FALLBACK_ENDPOINT", "MOCK_LLM", "MOCK_EMBEDDING",
                     "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "AWS_BEDROCK_RUNTIME_ENDPOINT"):
            os.environ.pop(name, None)


def load_cognee_config(root: Path, path: Path | None = None,
                       *, environment: Mapping[str, str] | None = None) -> CogneeConfig:
    """Resolve scalar YAML settings and runtime environment values separately."""
    try:
        raw = yaml.safe_load((path or root / "configs/cognee.yaml").read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError("invalid Cognee YAML") from None
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise ValueError("Cognee YAML must contain a mapping of setting names")
    if raw.keys() & {
        "llm_region", "embedding_region", "llm_bearer_token", "embedding_api_key", "region", "bearer_token", "qdrant_url", "qdrant_key", "neo4j_uri", "neo4j_user", "neo4j_password",
    }:
        raise ValueError("configure connection settings and credentials through the environment")

    env = {**dotenv_values(root / ".env.setup"), **dotenv_values(root / ".env"),
           **(os.environ if environment is None else environment)}
    raw = {
        **raw,
        "llm_region": env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or "",
        "embedding_region": env.get("BEDROCK_EMBEDDING_REGION") or "",
        "llm_bearer_token": env.get("AWS_BEARER_TOKEN_BEDROCK") or "",
        "embedding_api_key": env.get("BEDROCK_EMBEDDING_API_KEY") or "",
        "vector_storage_directory": env.get("COGNEE_VECTOR_STORAGE_PATH") or raw.get(
            "vector_storage_directory", ".cache/cognee-vectors"
        ),
        "neo4j_uri": env.get("NEO4J_URI") or "",
        "neo4j_user": env.get("NEO4J_USER") or "neo4j",
        "neo4j_password": env.get("NEO4J_PASSWORD") or "",
    }
    if (env.get("BEDROCK_LLM_MODEL_ID", NEMOTRON) != NEMOTRON
            or env.get("BEDROCK_EMBEDDING_MODEL_ID", TITAN) != TITAN
            or env.get("EMBEDDING_DIMENSIONS", "1024") != "1024"):
        raise ValueError("configured Bedrock models or dimensions differ from the approved stack")
    return CogneeConfig.model_validate(raw)
