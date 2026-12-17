"""Validated Mem0 OSS configuration with isolated Bedrock bearer credentials."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values

from src.models.bedrock_client import NEMOTRON, TITAN

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, repr=False)
class Mem0Settings:
    llm_model: str
    llm_region: str
    llm_token: str
    embedding_model: str
    embedding_region: str
    embedding_token: str
    dimensions: int
    qdrant_host: str
    qdrant_port: int
    qdrant_key: str | None
    collection_prefix: str
    namespace_prefix: str
    history_directory: Path
    llm_pacing_seconds: float
    embedding_pacing_seconds: float
    total_attempts: int
    max_tokens: int
    retrieval_top_k: int
    retrieval_max_top_k: int

    def __repr__(self) -> str:
        return "Mem0Settings(credentials=[REDACTED])"


def load_settings(config_path: Path | None = None, env_path: Path | None = None,
                  environ: dict[str, str] | None = None) -> Mem0Settings:
    path = config_path or ROOT / "configs/mem0.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Mem0 config must be a mapping")
    env = {k: v for k, v in dotenv_values(env_path or ROOT / ".env").items() if v is not None}
    env.update(os.environ if environ is None else environ)
    llm_token = (env.get("AWS_BEARER_TOKEN_BEDROCK") or "").strip()
    embedding_token = (env.get("BEDROCK_EMBEDDING_API_KEY") or "").strip()
    if not llm_token or not embedding_token:
        raise ValueError("Both independent Bedrock bearer credentials are required")
    url = urlsplit(env.get("QDRANT_URL", "http://127.0.0.1:16333"))
    if url.scheme not in ("http", "https") or not url.hostname or not url.port:
        raise ValueError("QDRANT_URL must contain an HTTP(S) host and port")
    llm_model = env.get("BEDROCK_LLM_MODEL_ID") or raw["llm_model"]
    embedding_model = env.get("BEDROCK_EMBEDDING_MODEL_ID") or raw["embedding_model"]
    llm_region = env.get("AWS_REGION") or raw["llm_region"]
    embedding_region = env.get("BEDROCK_EMBEDDING_REGION") or raw["embedding_region"]
    if (raw.get("mem0_version") != "2.2.1" or llm_model != NEMOTRON or
            embedding_model != TITAN or llm_region != "us-east-1" or
            embedding_region != "ap-south-1" or raw.get("embedding_dimensions") != 1024):
        raise ValueError("Mem0 model, region, dimensions or version differs from approved configuration")
    for key in ("collection_prefix", "namespace_prefix"):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,50}", raw[key]):
            raise ValueError(f"Invalid {key}")
    for key in ("llm_pacing_seconds", "embedding_pacing_seconds"):
        if not 0 <= float(raw[key]) <= 60:
            raise ValueError(f"Invalid {key}")
    if (not 1 <= int(raw["total_attempts"]) <= 6 or
            not 1 <= int(raw["retrieval_top_k"]) <= int(raw["retrieval_max_top_k"]) <= 20):
        raise ValueError("Invalid retry or retrieval limit")
    history = (ROOT / raw["history_directory"]).resolve()
    if not history.is_relative_to(ROOT):
        raise ValueError("History directory must be inside workspace")
    return Mem0Settings(llm_model, llm_region, llm_token, embedding_model,
                        embedding_region, embedding_token, 1024, url.hostname,
                        url.port, env.get("QDRANT_API_KEY") or None,
                        raw["collection_prefix"], raw["namespace_prefix"], history,
                        float(raw["llm_pacing_seconds"]), float(raw["embedding_pacing_seconds"]),
                        int(raw["total_attempts"]), int(raw["max_tokens"]),
                        int(raw["retrieval_top_k"]), int(raw["retrieval_max_top_k"]))


def create_memory(settings: Mem0Settings, collection: str, history_path: Path):
    """Initialize native Mem0 memory and Qdrant with process-local adapters."""
    if not re.fullmatch(re.escape(settings.collection_prefix) + r"-[a-f0-9]{32}", collection):
        raise ValueError("Collection must be an isolated evaluation collection")
    os.environ["MEM0_TELEMETRY"] = "False"
    from mem0 import Memory
    from mem0.configs.llms.aws_bedrock import AWSBedrockConfig
    from mem0.utils.factory import EmbedderFactory, LlmFactory
    from qdrant_client import QdrantClient

    from src.providers.mem0_bedrock import Mem0BedrockEmbedding, Mem0BedrockLLM

    Mem0BedrockLLM.pacing_seconds = settings.llm_pacing_seconds
    Mem0BedrockEmbedding.pacing_seconds = settings.embedding_pacing_seconds
    Mem0BedrockLLM.total_attempts = settings.total_attempts
    Mem0BedrockEmbedding.total_attempts = settings.total_attempts
    LlmFactory.provider_to_class["aws_bedrock"] = (
        "src.providers.mem0_bedrock.Mem0BedrockLLM", AWSBedrockConfig)
    EmbedderFactory.provider_to_class["aws_bedrock"] = "src.providers.mem0_bedrock.Mem0BedrockEmbedding"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port,
                          api_key=settings.qdrant_key, timeout=180)
    return Memory.from_config({
        "llm": {"provider": "aws_bedrock", "config": {
            "model": settings.llm_model, "aws_region": settings.llm_region,
            "api_key": settings.llm_token, "max_tokens": settings.max_tokens,
        }},
        "embedder": {"provider": "aws_bedrock", "config": {
            "model": settings.embedding_model, "aws_region": settings.embedding_region,
            "api_key": settings.embedding_token, "embedding_dims": settings.dimensions,
        }},
        "vector_store": {"provider": "qdrant", "config": {
            "collection_name": collection, "embedding_model_dims": settings.dimensions,
            "host": settings.qdrant_host, "port": settings.qdrant_port,
            "path": None, "api_key": settings.qdrant_key, "client": qdrant,
        }},
        "history_db_path": str(history_path),
    })
