"""Mem0 provider adapters for independent Bedrock bearer sessions."""

import json
import os
import threading
import time
from dataclasses import dataclass

os.environ["MEM0_TELEMETRY"] = "False"

from mem0.embeddings.base import EmbeddingBase
from mem0.llms.base import LLMBase
from mem0.memory.utils import remove_code_blocks

from src.models.bedrock_client import BedrockClient, BedrockError


@dataclass
class RequestStats:
    requests: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    retries: int = 0
    throttles: int | None = None
    pacing_wait_seconds: float = 0.0
    retry_wait_seconds: float | None = None
    elapsed_seconds: float = 0.0

    def record(self, result, elapsed: float) -> None:
        self.requests += 1
        self.elapsed_seconds += elapsed
        self.retries += result.sdk_retries
        if result.usage:
            if result.usage.input_tokens is not None:
                self.input_tokens = (self.input_tokens or 0) + result.usage.input_tokens
            if result.usage.output_tokens is not None:
                self.output_tokens = (self.output_tokens or 0) + result.usage.output_tokens


class _Paced:
    def _setup(self, pace: float) -> None:
        self.stats = RequestStats()
        self._pace = pace
        self._next = 0.0
        self._lock = threading.Lock()

    def _wait(self) -> None:
        with self._lock:
            delay = max(0.0, self._next - time.monotonic())
            if delay:
                time.sleep(delay)
                self.stats.pacing_wait_seconds += delay
            self._next = time.monotonic() + self._pace

    def _failure(self, error: BedrockError) -> None:
        self.stats.requests += 1
        self.stats.retries += error.retries
        if "Throttl" in error.code or "TooManyRequests" in error.code:
            self.stats.throttles = (self.stats.throttles or 0) + 1


class Mem0BedrockLLM(_Paced, LLMBase):
    pacing_seconds = 2.0
    total_attempts = 2

    def __init__(self, config):
        super().__init__(config)
        self._setup(self.pacing_seconds)
        self.region = config.aws_region
        self.client = BedrockClient(
            self.region, llm_model=config.model, max_tokens=config.max_tokens,
            total_attempts=self.total_attempts, llm_bearer_token=config.api_key,
        )

    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto", stream=False, **kwargs):
        if stream or tools:
            raise ValueError("Mem0 Bedrock adapter supports text extraction only")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        prompt = "\n".join(m["content"] for m in messages if m["role"] != "system")
        if response_format and response_format.get("type") == "json_object":
            system += "\nReturn only a valid JSON object."
        self._wait()
        started = time.perf_counter()
        try:
            result = self.client.generate(prompt, system=system)
        except BedrockError as error:
            self._failure(error)
            raise
        self.stats.record(result, time.perf_counter() - started)
        if response_format and response_format.get("type") == "json_object":
            cleaned = remove_code_blocks(result.text)
            decoder = json.JSONDecoder(strict=False)
            for index, char in enumerate(cleaned):
                if char != "{":
                    continue
                try:
                    parsed, _ = decoder.raw_decode(cleaned[index:])
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and isinstance(parsed.get("memory"), list):
                    return json.dumps(parsed)
            raise ValueError("Bedrock extraction response lacks a valid memory JSON object")
        return result.text


class Mem0BedrockEmbedding(_Paced, EmbeddingBase):
    pacing_seconds = 2.0
    total_attempts = 2

    def __init__(self, config):
        super().__init__(config)
        self._setup(self.pacing_seconds)
        self.region = config.aws_region
        self.client = BedrockClient(
            self.region, embedding_region=self.region, embedding_model=config.model,
            dimensions=config.embedding_dims, total_attempts=self.total_attempts,
            llm_bearer_token=config.api_key, embedding_bearer_token=config.api_key,
        )

    def embed(self, text, memory_action=None):
        self._wait()
        started = time.perf_counter()
        try:
            result = self.client.embed(text)
        except BedrockError as error:
            self._failure(error)
            raise
        self.stats.record(result, time.perf_counter() - started)
        return result.vector

