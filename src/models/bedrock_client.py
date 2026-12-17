"""Bedrock Runtime text and Titan embeddings using Boto3 bearer authentication."""

import json
import math
import re
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import boto3
import botocore.session
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from botocore.tokens import FrozenAuthToken
from pydantic import BaseModel, ValidationError

from ..providers.models import TokenUsage

NEMOTRON = "nvidia.nemotron-super-3-120b"
TITAN = "amazon.titan-embed-text-v2:0"
T = TypeVar("T", bound=BaseModel)


class BedrockError(RuntimeError):
    """Model or transport failure with a sanitized diagnostic."""

    def __init__(self, operation: str, code: str, retries: int = 0):
        self.code = code
        self.retries = retries
        super().__init__(f"{operation}: {code} (SDK retries: {retries})")


@dataclass(frozen=True)
class Generation:
    text: str
    usage: TokenUsage | None
    sdk_retries: int


@dataclass(frozen=True)
class StructuredGeneration(Generic[T]):
    value: T
    generation: Generation
    mode: str
    malformed_responses: int


@dataclass(frozen=True)
class Embedding:
    vector: list[float]
    usage: TokenUsage | None
    sdk_retries: int


def _usage(raw: dict[str, Any], names: tuple[str, str, str]) -> TokenUsage | None:
    counts = [raw.get(name) for name in names]
    if any(value is not None and (type(value) is not int or value < 0) for value in counts):
        raise BedrockError("parse token usage", "InvalidTokenCount")
    return TokenUsage(input_tokens=counts[0], output_tokens=counts[1], total_tokens=counts[2]) if any(
        value is not None for value in counts
    ) else None


def _schema_unsupported(error: ClientError) -> bool:
    detail = error.response.get("Error", {})
    message = detail.get("Message", "").lower()
    return (
        detail.get("Code") == "ValidationException"
        and any(term in message for term in ("outputconfig", "output configuration", "structured output", "output format"))
        and any(term in message for term in ("does not support", "not supported", "unsupported"))
    )


def _safe_call(operation: str, call: Callable[..., Any], **kwargs: Any) -> Any:
    try:
        return call(**kwargs)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "")
        safe_code = code if re.fullmatch(r"[A-Za-z0-9.]{1,70}", code) else "ClientError"
        if _schema_unsupported(error):
            safe_code = "StructuredOutputUnsupported"
        retries = error.response.get("ResponseMetadata", {}).get("RetryAttempts", 0)
        raise BedrockError(operation, safe_code, retries) from None
    except BotoCoreError as error:
        raise BedrockError(operation, type(error).__name__) from None


def bearer_session(region: str, token: str) -> boto3.Session:
    """Give one Boto3 session its own Bedrock bearer credential."""
    if not token or "\r" in token or "\n" in token:
        raise ValueError("Invalid Bedrock bearer credential")
    core = botocore.session.get_session()

    class FixedTokenProvider:
        def load_token(self, **kwargs: Any) -> FrozenAuthToken:
            return FrozenAuthToken(token)

    core.register_component("token_provider", FixedTokenProvider())
    return boto3.Session(botocore_session=core, region_name=region)


class BedrockClient:
    """Synchronous Bedrock client using the process's Boto3 bearer credential."""

    def __init__(self, region: str, *, embedding_region: str | None = None,
                 llm_model: str = NEMOTRON, embedding_model: str = TITAN,
                 dimensions: int = 1024, connect_timeout: float = 5, read_timeout: float = 60,
                 total_attempts: int = 2, max_tokens: int = 1024,
                 llm_bearer_token: str | None = None, embedding_bearer_token: str | None = None):
        if dimensions not in (256, 512, 1024):
            raise ValueError("Titan supports 256, 512 or 1024 dimensions")
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.dimensions = dimensions
        self.max_tokens = max_tokens
        self._llm_client = _safe_call(
            "initialize Bedrock Runtime", (bearer_session(region, llm_bearer_token) if llm_bearer_token else boto3.Session(region_name=region)).client, service_name="bedrock-runtime",
            config=Config(signature_version="bearer" if llm_bearer_token else None,
                          connect_timeout=connect_timeout, read_timeout=read_timeout,
                          retries={"mode": "adaptive", "total_max_attempts": total_attempts},
                          ignore_configured_endpoint_urls=True),
        )
        self._embedding_client = self._llm_client if (embedding_region or region) == region and not embedding_bearer_token else _safe_call(
            "initialize Bedrock Runtime", (bearer_session(embedding_region or region, embedding_bearer_token) if embedding_bearer_token else boto3.Session(region_name=embedding_region)).client,
            service_name="bedrock-runtime",
            config=Config(signature_version="bearer" if embedding_bearer_token else None,
                          connect_timeout=connect_timeout, read_timeout=read_timeout,
                          retries={"mode": "adaptive", "total_max_attempts": total_attempts},
                          ignore_configured_endpoint_urls=True),
        )

    def generate(self, prompt: str, *, system: str | None = None,
                 output_config: dict[str, Any] | None = None) -> Generation:
        params: dict[str, Any] = {
            "modelId": self.llm_model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": self.max_tokens},
        }
        if system:
            params["system"] = [{"text": system}]
        if output_config:
            params["outputConfig"] = output_config
        response = _safe_call("Converse", self._llm_client.converse, **params)
        retries = response.get("ResponseMetadata", {}).get("RetryAttempts", 0)
        try:
            text = "".join(block.get("text", "") for block in response["output"]["message"]["content"])
        except (KeyError, TypeError, AttributeError):
            raise BedrockError("Converse", "InvalidResponse", retries) from None
        if not text.strip() or response.get("stopReason") in {"max_tokens", "guardrail_intervened", "content_filtered"}:
            raise BedrockError("Converse", "IncompleteTextResponse", retries)
        return Generation(text, _usage(response.get("usage", {}), ("inputTokens", "outputTokens", "totalTokens")), retries)

    def generate_json(self, prompt: str, schema: type[T], *, validation_attempts: int = 2) -> StructuredGeneration[T]:
        if not 1 <= validation_attempts <= 3:
            raise ValueError("validation_attempts must be between 1 and 3")
        schema_json = json.dumps(schema.model_json_schema())
        native = {"textFormat": {"type": "json_schema", "structure": {"jsonSchema": {
            "name": schema.__name__, "schema": schema_json,
        }}}}
        try:
            generated = self.generate(prompt, output_config=native)
        except BedrockError as error:
            if error.code != "StructuredOutputUnsupported":
                raise
        else:
            try:
                return StructuredGeneration(schema.model_validate_json(generated.text), generated, "native", 0)
            except ValidationError:
                raise BedrockError("validate structured output", "InvalidNativeJSON", generated.sdk_retries) from None

        instructions = f"Return only a JSON object matching this schema.\n{schema_json}"
        for attempt in range(validation_attempts):
            generated = self.generate(prompt, system=instructions)
            try:
                value = schema.model_validate_json(generated.text)
            except ValidationError:
                instructions += "\nReturn valid JSON with every required field and no surrounding prose."
                continue
            return StructuredGeneration(value, generated, "validated_json", attempt)
        raise BedrockError("validate structured output", f"InvalidJSONAfter{validation_attempts}Attempts")

    def embed(self, text: str) -> Embedding:
        if not text.strip():
            raise ValueError("embedding input must not be blank")
        response = _safe_call(
            "InvokeModel", self._embedding_client.invoke_model, modelId=self.embedding_model,
            contentType="application/json", accept="application/json",
            body=json.dumps({"inputText": text, "dimensions": self.dimensions,
                             "normalize": True, "embeddingTypes": ["float"]}),
        )
        retries = response.get("ResponseMetadata", {}).get("RetryAttempts", 0)
        try:
            with closing(response["body"]) as body:
                raw = _safe_call("read embedding response", json.load, fp=body)
            vector = raw["embedding"]
        except (KeyError, TypeError, ValueError):
            raise BedrockError("parse embedding", "InvalidResponse", retries) from None
        if not isinstance(vector, list) or len(vector) != self.dimensions:
            actual = len(vector) if isinstance(vector, list) else "unknown"
            raise BedrockError("validate embedding dimensions", f"Expected{self.dimensions}Got{actual}", retries)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
            raise BedrockError("parse embedding", "InvalidVectorValue", retries)
        return Embedding([float(value) for value in vector], _usage(raw, ("inputTextTokenCount", "", "")), retries)

    def embed_batch(self, texts: Sequence[str]) -> list[Embedding]:
        """Titan accepts one inputText per request. Preserve input order."""
        return [self.embed(text) for text in texts]

    def close(self) -> None:
        self._llm_client.close()
        if self._embedding_client is not self._llm_client:
            self._embedding_client.close()
