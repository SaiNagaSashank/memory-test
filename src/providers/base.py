"""Async contract shared by all memory provider adapters."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import final

from .models import (
    HealthCheckResult,
    IngestionResult,
    MemoryDocument,
    MemoryInspection,
    MemoryScope,
    ProviderConfig,
    ResetResult,
    SearchResponse,
)


class ProviderError(RuntimeError):
    """An operation failed. Adapter messages must omit secrets and private data."""


class ProviderStateError(ProviderError):
    """An operation was attempted outside the initialized provider lifecycle."""


class ScopeIsolationError(ProviderError):
    """The adapter could not establish or confirm exclusive scope ownership."""


class MemoryProvider(ABC):
    """Memory operations bound to one provider and one evaluation scope.

    Adapters use the full scope for all reads and writes and accept only corpus
    documents selected by the caller. Await native async APIs and offload blocking
    SDK calls so they do not block the caller's event loop. Translate operational
    SDK exceptions to ProviderError (or a subclass) with sanitized messages and
    let cancellation propagate. Use result statuses for expected outcomes such
    as partial ingestion or unsupported inspection.
    """

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config

    @property
    def config(self) -> ProviderConfig:
        """The configuration bound at construction."""
        return self._config

    @classmethod
    def validate_config(cls, config: ProviderConfig) -> None:
        """Optionally validate adapter settings without I/O or resource acquisition.

        Raise ValueError with a safe message if a setting is invalid.
        """

    @abstractmethod
    async def initialize(self) -> None:
        """Open required connections and establish the scoped backend resources.

        A failed initialization must be safe to follow with close().
        """

    @abstractmethod
    async def ingest(self, documents: Sequence[MemoryDocument]) -> IngestionResult:
        """Submit documents from an initialized provider to its configured scope.

        Measure elapsed time from submission. Wait for a readiness signal when
        the backend exposes one, and report searchable latency when observed.
        Report ACCEPTED or PROCESSING if work is queued or confirmation is still
        pending. Adapters may return a native job reference in metadata. Raise
        ProviderStateError when uninitialized and ValueError for invalid input.
        """

    @abstractmethod
    async def search(self, query: str, top_k: int) -> SearchResponse:
        """Retrieve up to top_k evidence items in native order for a scoped query.

        Reject blank queries and nonpositive or noninteger top_k with ValueError.
        Raise ProviderStateError when uninitialized. Preserve native provenance
        and scores, assign ranks starting at 1, and keep generated answers out
        of the retrieved results.
        """

    @abstractmethod
    async def inspect(self) -> MemoryInspection:
        """Inspect only the configured scope and declare supported structures.

        Return unavailable fields as None. Raise ProviderStateError when
        uninitialized. An empty list signals a supported, observed empty field.
        """

    @final
    async def reset(self) -> ResetResult:
        """Reset only the construction-time scope, with no caller-supplied target."""
        scope = self.config.scope
        result = await self._reset_scope(scope)
        if result.scope != scope or result.provider_name != self.config.provider_name:
            raise ScopeIsolationError("reset outcome does not match the configured provider and scope")
        return result

    @abstractmethod
    async def _reset_scope(self, scope: MemoryScope) -> ResetResult:
        """Clear this exact scope after establishing exclusive storage ownership.

        Verify ownership before deletion and raise ScopeIsolationError when it
        cannot be established. Return UNSUPPORTED if the backend lacks scoped
        deletion. Never fall back to a global clear or omit a scope filter.
        Raise ProviderStateError when uninitialized.
        """

    @abstractmethod
    async def health_check(self) -> HealthCheckResult:
        """Report observed availability with sanitized details, even before initialization."""

    @abstractmethod
    async def close(self) -> None:
        """Release resources without deleting memory. Safe after partial startup or prior close."""
