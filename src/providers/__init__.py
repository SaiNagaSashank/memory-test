"""Framework-independent memory provider interface and registry."""

from .base import MemoryProvider, ProviderError, ProviderStateError, ScopeIsolationError
from .models import (
    GraphEntity,
    GraphRelationship,
    HealthCheckResult,
    HealthStatus,
    IngestionResult,
    IngestionStatus,
    MemoryDocument,
    MemoryInspection,
    MemoryScope,
    ProviderCapabilities,
    ProviderConfig,
    ResetResult,
    ResetStatus,
    SearchResponse,
    SearchResult,
    SourceReference,
    TokenUsage,
)
from .registry import (
    DuplicateProviderError,
    ProviderRegistry,
    UnknownProviderError,
    get_provider,
    provider_registry,
)

__all__ = [
    "DuplicateProviderError",
    "GraphEntity",
    "GraphRelationship",
    "HealthCheckResult",
    "HealthStatus",
    "IngestionResult",
    "IngestionStatus",
    "MemoryDocument",
    "MemoryInspection",
    "MemoryProvider",
    "MemoryScope",
    "ProviderCapabilities",
    "ProviderConfig",
    "ProviderError",
    "ProviderRegistry",
    "ProviderStateError",
    "ResetResult",
    "ResetStatus",
    "ScopeIsolationError",
    "SearchResponse",
    "SearchResult",
    "SourceReference",
    "TokenUsage",
    "UnknownProviderError",
    "get_provider",
    "provider_registry",
]

