import asyncio
from unittest.mock import AsyncMock

import pytest
from collections import Counter
from tenacity import retry, stop_after_attempt

from src.providers.bedrock_routing import BedrockEmbeddingRoute


def test_titan_route_sets_region_without_changing_per_request_credentials(monkeypatch):
    import litellm

    original = litellm.aembedding
    call = AsyncMock(return_value="ok")
    monkeypatch.setattr(litellm, "aembedding", call)
    route = BedrockEmbeddingRoute("ap-south-1")
    route.install()
    try:
        result = asyncio.run(litellm.aembedding(model="bedrock/amazon.titan-embed-text-v2:0",
                                                api_key="test-embedding-token", input=["x"]))
        assert result == "ok"
        assert call.call_args.kwargs["aws_region_name"] == "ap-south-1"
        assert call.call_args.kwargs["api_key"] == "test-embedding-token"
        assert route.stats["requests"] == 1
    finally:
        monkeypatch.setattr(litellm, "aembedding", original)


def test_titan_route_fails_closed_without_embedding_key(monkeypatch):
    import litellm

    original = litellm.aembedding
    call = AsyncMock()
    monkeypatch.setattr(litellm, "aembedding", call)
    BedrockEmbeddingRoute("ap-south-1").install()
    try:
        with pytest.raises(RuntimeError, match="credentials are not configured"):
            asyncio.run(litellm.aembedding(model="bedrock/amazon.titan-embed-text-v2:0", input=["x"]))
        call.assert_not_awaited()
    finally:
        monkeypatch.setattr(litellm, "aembedding", original)


def test_embedding_route_requires_explicit_region_and_single_concurrency():
    with pytest.raises(ValueError):
        BedrockEmbeddingRoute("")
    with pytest.raises(ValueError):
        BedrockEmbeddingRoute("ap-south-1", concurrency=2)


def test_cognee_retry_policy_is_bounded_to_five_retries():
    @retry(stop=stop_after_attempt(2))
    async def call():
        return None

    stats = Counter()
    from src.providers.bedrock_routing import apply_bounded_retry_policy
    apply_bounded_retry_policy(call, stats)
    assert call.retry.stop.max_attempt_number == 6
    assert call.retry.wait.max == 60
