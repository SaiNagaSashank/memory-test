"""Validated configuration and factory for the dedicated Graphiti probe."""

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from dotenv import dotenv_values

from src.models.bedrock_client import NEMOTRON, TITAN

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, repr=False)
class GraphitiSettings:
    llm_model: str
    llm_region: str
    llm_token: str
    embedding_model: str
    embedding_region: str
    embedding_token: str
    dimensions: int
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str
    max_coroutines: int
    llm_pacing_seconds: float
    embedding_pacing_seconds: float
    total_attempts: int
    max_tokens: int
    retrieval_strategy: str
    retrieval_limit: int

    def __repr__(self) -> str:
        return "GraphitiSettings(credentials=[REDACTED])"


def load_settings(config_path: Path | None = None, env_path: Path | None = None,
                  setup_path: Path | None = None, environ: dict[str, str] | None = None) -> GraphitiSettings:
    raw = yaml.safe_load((config_path or ROOT / "configs/graphiti.yaml").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Graphiti config must be a mapping")
    env = {k: v for path in (env_path or ROOT / ".env", setup_path or ROOT / ".env.setup")
           for k, v in dotenv_values(path).items() if v is not None}
    env.update(os.environ if environ is None else environ)
    llm_token = (env.get("AWS_BEARER_TOKEN_BEDROCK") or "").strip()
    embedding_token = (env.get("BEDROCK_EMBEDDING_API_KEY") or "").strip()
    password = env.get("GRAPHITI_NEO4J_PASSWORD") or ""
    user = env.get("GRAPHITI_NEO4J_USER") or ""
    uri = env.get("GRAPHITI_NEO4J_URI") or raw.get("neo4j_uri")
    parsed = urlsplit(uri or "")
    if not llm_token or not embedding_token or not password or not user:
        raise ValueError("Graphiti model and Neo4j credentials are required")
    if (parsed.scheme not in {"bolt", "neo4j"} or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.port != 7688 or parsed.username or parsed.password or parsed.path):
        raise ValueError("Graphiti must use the dedicated local Neo4j endpoint on port 7688")
    if (raw.get("graphiti_version") != "0.32.1" or raw.get("llm_model") != NEMOTRON
            or raw.get("embedding_model") != TITAN or raw.get("llm_region") != "us-east-1"
            or raw.get("embedding_region") != "ap-south-1" or raw.get("embedding_dimensions") != 1024
            or raw.get("neo4j_database") != "neo4j"):
        raise ValueError("Graphiti version, model, region, dimensions or database differs from approved scope")
    if (raw.get("max_coroutines") != 1 or raw.get("episode_batch_size") != 1
            or raw.get("retrieval_strategy") != "edge_hybrid_rrf"
            or not 1 <= int(raw.get("retrieval_limit", 0)) <= 20
            or not 1 <= int(raw.get("total_attempts", 0)) <= 3
            or not 512 <= int(raw.get("max_tokens", 0)) <= 4096
            or any(not 0 <= float(raw.get(key, -1)) <= 60
                   for key in ("llm_pacing_seconds", "embedding_pacing_seconds"))):
        raise ValueError("Invalid Graphiti pacing, concurrency or retrieval configuration")
    return GraphitiSettings(NEMOTRON, "us-east-1", llm_token, TITAN, "ap-south-1",
                            embedding_token, 1024, uri, user, password, "neo4j", 1,
                            float(raw["llm_pacing_seconds"]), float(raw["embedding_pacing_seconds"]),
                            int(raw["total_attempts"]), int(raw["max_tokens"]),
                            "edge_hybrid_rrf", int(raw["retrieval_limit"]))


def create_graphiti(settings: GraphitiSettings):
    """Supply every model slot explicitly so Graphiti cannot create OpenAI clients."""
    os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
    from graphiti_core import Graphiti
    from graphiti_core.driver.neo4j_driver import Neo4jDriver

    from .graphiti_bedrock import BedrockGraphitiEmbedder, BedrockGraphitiLLM, NoModelReranker

    llm = BedrockGraphitiLLM(settings)
    embedder = BedrockGraphitiEmbedder(settings)
    driver = Neo4jDriver(settings.neo4j_uri, settings.neo4j_user,
                         settings.neo4j_password, database=settings.neo4j_database)
    return Graphiti(graph_driver=driver, llm_client=llm, embedder=embedder,
                    cross_encoder=NoModelReranker(), max_coroutines=settings.max_coroutines)
