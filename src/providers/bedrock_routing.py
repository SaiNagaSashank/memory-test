"""Per-request Bedrock routing for Cognee's native LiteLLM embedding engine."""

import asyncio
from collections import Counter
from time import perf_counter

from tenacity import stop_after_attempt, wait_exponential_jitter


class BedrockEmbeddingRoute:
    """Route Titan requests with request-scoped region and bounded concurrency."""

    def __init__(self, region: str, *, concurrency: int = 1, pacing_seconds: float = 2.0):
        if not region or concurrency != 1:
            raise ValueError("Bedrock embedding route requires an explicit region and concurrency 1")
        self.region = region
        self.last_region: str | None = None
        self.pacing_seconds = max(0.0, pacing_seconds)
        self.semaphore = asyncio.Semaphore(concurrency)
        self.pacing_lock = asyncio.Lock()
        self.next_request_at = 0.0
        self.stats = Counter()
        self.elapsed_seconds = 0.0

    def install(self) -> None:
        import litellm

        if getattr(litellm.aembedding, "_cognee_bedrock_route", None) is self:
            return
        original = litellm.aembedding
        route = self

        async def routed_aembedding(*args, **kwargs):
            model = kwargs.get("model", "")
            if model != "bedrock/amazon.titan-embed-text-v2:0":
                return await original(*args, **kwargs)
            if not kwargs.get("api_key"):
                raise RuntimeError("Titan embedding credentials are not configured")
            # LiteLLM's public per-call option selects the runtime endpoint region.
            kwargs["aws_region_name"] = route.region
            route.last_region = kwargs["aws_region_name"]
            kwargs["num_retries"] = 0
            route.stats["requests"] += 1
            started = perf_counter()
            async with route.semaphore:
                async with route.pacing_lock:
                    now = perf_counter()
                    delay = max(0.0, route.next_request_at - now)
                    if delay:
                        route.stats["pacing_waits"] += 1
                        route.stats["waiting_seconds"] += delay
                        await asyncio.sleep(delay)
                    route.next_request_at = perf_counter() + route.pacing_seconds
                try:
                    return await original(*args, **kwargs)
                except Exception as error:
                    if "throttl" in type(error).__name__.lower() or getattr(error, "status_code", None) == 429:
                        route.stats["throttled"] += 1
                    raise
                finally:
                    route.elapsed_seconds += perf_counter() - started

        routed_aembedding._cognee_bedrock_route = route
        litellm.aembedding = routed_aembedding


def apply_bounded_retry_policy(callable_: object, stats: Counter, *, name: str = "retries") -> None:
    """Set Cognee's existing Tenacity wrapper to five retries with bounded jitter."""
    candidate = callable_
    retrying = None
    seen: set[int] = set()
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        retrying = getattr(candidate, "retry", None)
        if retrying is not None:
            break
        candidate = getattr(candidate, "__func__", None) or getattr(candidate, "__wrapped__", None)
    if retrying is None:
        raise RuntimeError("Cognee call has no configurable retry policy")
    retrying.stop = stop_after_attempt(6)  # one initial request plus at most five retries
    retrying.wait = wait_exponential_jitter(multiplier=2, max=60)

    def before_sleep(state) -> None:
        stats[name] += 1
        error = state.outcome.exception() if state.outcome else None
        if error is not None and (
            "throttl" in type(error).__name__.lower() or getattr(error, "status_code", None) == 429
        ):
            stats[f"{name}_throttled"] += 1
        stats[f"{name}_waiting_seconds"] += state.next_action.sleep if state.next_action else 0

    retrying.before_sleep = before_sleep

