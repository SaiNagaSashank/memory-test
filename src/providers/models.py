"""Shared inputs and observations for memory provider adapters."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    model_validator,
)

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Count = Annotated[int, Field(strict=True, ge=0)]
DurationSeconds = Annotated[FiniteFloat, Field(strict=True, ge=0)]
Metadata = dict[str, JsonValue]


def _require_nonblank_text(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be blank")
    return value


RequiredText = Annotated[str, AfterValidator(_require_nonblank_text)]


class _ProviderModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoryDocument(_ProviderModel):
    """A document or conversation approved as input to the provider."""

    document_id: NonBlank
    content: RequiredText
    source_uri: NonBlank
    category: NonBlank
    original_timestamp: AwareDatetime | None = None
    metadata: Metadata | None = None


class MemoryScope(_ProviderModel):
    """Immutable identity of a single evaluation's storage boundary."""

    model_config = ConfigDict(frozen=True, revalidate_instances="always", hide_input_in_errors=True)

    evaluation_run_id: NonBlank
    dataset_id: NonBlank
    namespace: NonBlank


class ProviderConfig(MemoryScope):
    """Adapter settings. Resolve credentials at runtime where possible.

    Opaque settings are accessible to adapters and excluded from dumps and repr.
    Keep credentials out of provider names and scope identifiers. Avoid logging
    raw settings or raw validation error inputs.
    """

    provider_name: NonBlank
    llm_config: Metadata = Field(default_factory=dict, exclude=True, repr=False)
    embedding_config: Metadata = Field(default_factory=dict, exclude=True, repr=False)
    backend_config: Metadata = Field(default_factory=dict, exclude=True, repr=False)

    @property
    def scope(self) -> MemoryScope:
        return MemoryScope(
            evaluation_run_id=self.evaluation_run_id,
            dataset_id=self.dataset_id,
            namespace=self.namespace,
        )


class SourceReference(_ProviderModel):
    """Evidence provenance, identified by document ID, path/URI, or both."""

    document_id: NonBlank | None = None
    source_uri: NonBlank | None = None

    @model_validator(mode="after")
    def require_identifier(self) -> Self:
        if self.document_id is None and self.source_uri is None:
            raise ValueError("a document ID or source URI is required")
        return self


class TokenUsage(_ProviderModel):
    """Provider-reported token counts. A missing count is unknown."""

    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None


class IngestionStatus(StrEnum):
    ACCEPTED = "accepted"
    PROCESSING = "processing"
    SEARCHABLE = "searchable"
    PARTIAL = "partial"
    FAILED = "failed"


class IngestionResult(_ProviderModel):
    """Report the observed stage of one ingestion batch.

    The duration ends when the reported stage is observed. Searchable latency
    is measured from submission and is optional. PARTIAL is terminal with
    some failed documents and a searchable successful subset. Counts are for
    processing, independent of whether the documents are searchable yet.
    """

    provider_name: NonBlank
    document_ids: list[NonBlank]
    status: IngestionStatus
    duration_seconds: DurationSeconds
    processed_count: Count | None = None
    failed_count: Count | None = None
    searchable_duration_seconds: DurationSeconds | None = None
    errors: list[NonBlank] | None = None
    token_usage: TokenUsage | None = None
    metadata: Metadata | None = None

    @model_validator(mode="after")
    def check_batch_outcome(self) -> Self:
        batch_size = len(self.document_ids)
        if len(set(self.document_ids)) != batch_size:
            raise ValueError("ingestion result contains duplicate document IDs")
        if (self.processed_count or 0) + (self.failed_count or 0) > batch_size:
            raise ValueError("reported document counts exceed the batch size")
        if self.status == IngestionStatus.SEARCHABLE:
            if self.failed_count not in (None, 0) or self.processed_count not in (None, batch_size):
                raise ValueError("a searchable batch cannot report incomplete processing")
        if self.status == IngestionStatus.PARTIAL and 0 in (self.processed_count, self.failed_count):
            raise ValueError("a partial batch has both successful and failed documents")
        if self.searchable_duration_seconds is not None:
            if self.status not in (IngestionStatus.SEARCHABLE, IngestionStatus.PARTIAL):
                raise ValueError("searchable latency requires a searchable outcome")
            if self.searchable_duration_seconds > self.duration_seconds:
                raise ValueError("searchable latency cannot exceed the reported duration")
        return self


class SearchResult(_ProviderModel):
    """Retrieved evidence. Scores use the provider's own scale and direction."""

    memory_id: NonBlank | None = None
    content: str
    score: FiniteFloat | None = None
    rank: Annotated[int, Field(strict=True, ge=1)]
    source_references: list[SourceReference] | None = None
    timestamp: AwareDatetime | None = None
    metadata: Metadata | None = None


class SearchResponse(_ProviderModel):
    """Ranked retrieval evidence and observations for one search."""

    query: RequiredText
    provider_name: NonBlank
    results: list[SearchResult]
    duration_seconds: DurationSeconds
    token_usage: TokenUsage | None = None
    native_metadata: Metadata | None = None


class GraphEntity(_ProviderModel):
    """An inspectable node with a reference usable by graph relationships."""

    entity_id: NonBlank
    name: NonBlank | None = None
    labels: list[NonBlank] | None = None
    timestamp: AwareDatetime | None = None
    source_references: list[SourceReference] | None = None
    metadata: Metadata | None = None


class GraphRelationship(_ProviderModel):
    """An inspectable relationship between two entity references."""

    relationship_id: NonBlank | None = None
    source_entity_id: NonBlank
    target_entity_id: NonBlank
    relation_type: NonBlank | None = None
    timestamp: AwareDatetime | None = None
    source_references: list[SourceReference] | None = None
    metadata: Metadata | None = None


class ProviderCapabilities(_ProviderModel):
    """Inspection fields that the adapter can retrieve in this configuration."""

    graph_entities: bool = False
    graph_relationships: bool = False
    memory_metadata: bool = False
    source_references: bool = False


class MemoryInspection(_ProviderModel):
    """Scoped inspection. None means unavailable, and [] means observed empty."""

    capabilities: ProviderCapabilities
    entities: list[GraphEntity] | None = None
    relationships: list[GraphRelationship] | None = None
    memory_metadata: list[Metadata] | None = None
    source_references: list[SourceReference] | None = None

    @model_validator(mode="after")
    def check_capabilities(self) -> Self:
        fields = {
            "entities": self.capabilities.graph_entities,
            "relationships": self.capabilities.graph_relationships,
            "memory_metadata": self.capabilities.memory_metadata,
            "source_references": self.capabilities.source_references,
        }
        for field, supported in fields.items():
            if not supported and getattr(self, field) is not None:
                raise ValueError(f"cannot report {field} without inspection support")
        return self


class HealthStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"


class HealthCheckResult(_ProviderModel):
    """Observed availability and optional sanitized diagnostics."""

    provider_name: NonBlank
    status: HealthStatus
    details: NonBlank | None = None
    duration_seconds: DurationSeconds | None = None


class ResetStatus(StrEnum):
    COMPLETED = "completed"
    UNSUPPORTED = "unsupported"


class ResetResult(_ProviderModel):
    """Result of clearing exactly one scope, with an optional deletion count."""

    provider_name: NonBlank
    scope: MemoryScope
    status: ResetStatus
    deleted_count: Count | None = None
    details: NonBlank | None = None

    @model_validator(mode="after")
    def check_deleted_count(self) -> Self:
        if self.status == ResetStatus.UNSUPPORTED and self.deleted_count is not None:
            raise ValueError("an unsupported reset cannot report a deletion count")
        return self
