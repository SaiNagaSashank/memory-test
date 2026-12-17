"""Async Graphiti adapters for the existing independent Bedrock bearer clients."""

import asyncio
import json
from dataclasses import dataclass
from time import perf_counter

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig, ModelSize
from graphiti_core.prompts.models import Message
from pydantic import BaseModel, ValidationError

from src.models.bedrock_client import BedrockClient, BedrockError


@dataclass
class CallMetrics:
    requests: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int = 0
    throttles: int | None = None
    pacing_wait_seconds: float = 0.0
    retry_wait_seconds: float | None = None
    elapsed_seconds: float = 0.0
    validation_failures: int = 0
    last_validation_error: str | None = None

    def record(self, result, duration: float) -> None:
        self.requests += 1
        self.elapsed_seconds += duration
        self.retries += result.sdk_retries
        if result.usage is not None:
            for key in ("input_tokens", "output_tokens"):
                count = getattr(result.usage, key)
                if count is not None:
                    setattr(self, key, (getattr(self, key) or 0) + count)


class _Paced:
    def _pace_init(self, seconds: float) -> None:
        self.metrics = CallMetrics()
        self._interval = seconds
        self._next_request = 0.0
        self._semaphore = asyncio.Semaphore(1)

    async def _run(self, call):
        async with self._semaphore:
            delay = max(0.0, self._next_request - perf_counter())
            if delay:
                await asyncio.sleep(delay)
                self.metrics.pacing_wait_seconds += delay
            self._next_request = perf_counter() + self._interval
            started = perf_counter()
            try:
                result = await asyncio.to_thread(call)
            except BedrockError as error:
                self.metrics.requests += 1
                self.metrics.retries += error.retries
                if "Throttl" in error.code or "TooManyRequests" in error.code:
                    self.metrics.throttles = (self.metrics.throttles or 0) + 1
                raise
            self.metrics.record(result, perf_counter() - started)
            return result


class BedrockGraphitiLLM(_Paced, LLMClient):
    def __init__(self, settings):
        super().__init__(LLMConfig(model=settings.llm_model, small_model=settings.llm_model,
                                   max_tokens=settings.max_tokens), cache=False)
        self._pace_init(settings.llm_pacing_seconds)
        self.client = BedrockClient(settings.llm_region, llm_model=settings.llm_model,
                                    max_tokens=settings.max_tokens, total_attempts=settings.total_attempts,
                                    llm_bearer_token=settings.llm_token)

    async def _generate_response(self, messages: list[Message],
                                 response_model: type[BaseModel] | None = None,
                                 max_tokens: int = 2048,
                                 model_size: ModelSize = ModelSize.medium,
                                 *, model: str | None = None) -> dict:
        if model is not None and model != self.model:
            raise ValueError("Graphiti requested an unapproved model")
        system = "\n".join(message.content for message in messages if message.role == "system")
        prompt = "\n".join(message.content for message in messages if message.role != "system")
        if response_model is not None:
            system += "\nReturn one JSON object matching the response schema in the prompt. Include every required field. No markdown."
        for attempt in range(3):
            generated = await self._run(lambda: self.client.generate(prompt, system=system))
            try:
                value, _ = json.JSONDecoder().raw_decode(
                    generated.text[generated.text.find("{"):].strip())
                if not isinstance(value, dict):
                    raise ValueError("Graphiti response is not a JSON object")
                if response_model is not None:
                    value = response_model.model_validate(value).model_dump(mode="json")
                return value
            except (ValueError, ValidationError) as error:
                self.metrics.validation_failures += 1
                if isinstance(error, ValidationError):
                    self.metrics.last_validation_error = "schema:" + ",".join(
                        f"{'.'.join(map(str, item['loc']))}:{item['type']}"
                        for item in error.errors()[:4])
                else:
                    self.metrics.last_validation_error = type(error).__name__
                if attempt == 2:
                    raise ValueError("Graphiti structured response validation failed") from None
                missing = []
                if isinstance(error, ValidationError):
                    missing = [".".join(map(str, item["loc"])) for item in error.errors()
                               if item["type"] == "missing"]
                system += ("\nThe previous response failed schema validation. "
                           + ("Required missing fields: " + ", ".join(missing) + ". " if missing else "")
                           + "Return a complete JSON object with every required field; use empty lists only when the evidence truly has no matches. "
                           + "Schema: " + json.dumps(response_model.model_json_schema())
                           if response_model is not None else
                           "\nReturn one complete valid JSON object with no surrounding prose.")
        raise AssertionError("unreachable")


class BedrockGraphitiEmbedder(_Paced, EmbedderClient):
    def __init__(self, settings):
        self._pace_init(settings.embedding_pacing_seconds)
        self.client = BedrockClient(settings.embedding_region, embedding_region=settings.embedding_region,
                                    embedding_model=settings.embedding_model, dimensions=settings.dimensions,
                                    total_attempts=settings.total_attempts,
                                    llm_bearer_token=settings.embedding_token)
        self.dimensions = settings.dimensions

    async def create(self, input_data) -> list[float]:
        if isinstance(input_data, list) and len(input_data) == 1:
            input_data = input_data[0]
        if not isinstance(input_data, str):
            raise TypeError("Titan embedding input must be text")
        result = await self._run(lambda: self.client.embed(input_data))
        if len(result.vector) != self.dimensions:
            raise ValueError("Graphiti embedding dimensions differ from configured dimensions")
        return result.vector

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [await self.create(item) for item in input_data_list]


class NoModelReranker(CrossEncoderClient):
    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        raise RuntimeError("Cross-encoder reranking is not configured; use native RRF search")
