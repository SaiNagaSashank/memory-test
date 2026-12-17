"""Configuration and results for local object storage."""

import os
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Self
from urllib.parse import quote, urlsplit

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, computed_field, field_validator, model_validator
from enum import StrEnum

SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
BucketName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$")]


class StorageConfig(BaseModel):
    """Use explicit S3 credentials and a loopback HTTP(S) endpoint."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, frozen=True, revalidate_instances="always")

    endpoint_url: str
    access_key_id: SecretStr = Field(exclude=True, repr=False)
    secret_access_key: SecretStr = Field(exclude=True, repr=False)
    region: str = Field(default="us-east-1", pattern=r"^[a-z0-9-]+$")
    source_bucket: BucketName = "novacart-sources"
    artifact_bucket: BucketName = "evaluation-artifacts"
    connect_timeout: float = Field(default=5, gt=0, allow_inf_nan=False)
    read_timeout: float = Field(default=30, gt=0, allow_inf_nan=False)
    total_attempts: int = Field(default=3, ge=1, le=10)

    @field_validator("endpoint_url")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        if any(char.isspace() for char in value):
            raise ValueError("set a local SeaweedFS endpoint without whitespace")
        url = urlsplit(value)
        try:
            loopback = url.hostname == "localhost" or ip_address(url.hostname or "").is_loopback
            port = url.port
        except ValueError:
            raise ValueError("set a valid loopback SeaweedFS endpoint") from None
        if (not loopback or url.scheme not in {"http", "https"} or port == 0
                or url.username is not None or url.query or url.fragment or url.path not in {"", "/"}):
            raise ValueError("set a loopback HTTP(S) endpoint without credentials, path or query")
        return value.rstrip("/")

    @field_validator("access_key_id", "secret_access_key")
    @classmethod
    def validate_credentials(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        if not raw.strip() or raw.startswith("replace-with-"):
            raise ValueError("set the local SeaweedFS access key and secret")
        return value

    @model_validator(mode="after")
    def check_buckets(self) -> Self:
        if self.source_bucket == self.artifact_bucket:
            raise ValueError("sources and artifacts require separate buckets")
        return self

    @classmethod
    def from_env(cls, project_root: Path) -> Self:
        """Load shell settings first, then the project's existing dotenv files."""
        load_dotenv(project_root / ".env", override=False)
        load_dotenv(project_root / ".env.setup", override=False)
        return cls(
            endpoint_url=os.getenv("S3_ENDPOINT_URL", ""),
            access_key_id=SecretStr(os.getenv("S3_ACCESS_KEY_ID", "")),
            secret_access_key=SecretStr(os.getenv("S3_SECRET_ACCESS_KEY", "")),
            region=os.getenv("S3_REGION", "us-east-1"),
        )


class ObjectReference(BaseModel):
    bucket: BucketName
    key: str = Field(min_length=1)
    content_type: str | None = None
    size_bytes: int = Field(ge=0)
    sha256: SHA256 | None = None
    source_document_id: str | None = None

    @computed_field
    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{quote(self.key, safe='/')}"


class ObjectMetadata(BaseModel):
    reference: ObjectReference
    metadata: dict[str, str]


class UploadStatus(StrEnum):
    UPLOADED = "uploaded"
    FAILED = "failed"


class IntegrityStatus(StrEnum):
    VERIFIED = "verified"
    MISMATCH = "mismatch"
    NOT_CHECKED = "not_checked"


class UploadResult(BaseModel):
    status: UploadStatus
    reference: ObjectReference | None = None
    duration_seconds: float = Field(ge=0)
    integrity: IntegrityStatus = IntegrityStatus.NOT_CHECKED
    error: str | None = None


class DatasetUploadResult(BaseModel):
    """Counts for one upload or verification pass. Total bytes describe the local corpus."""

    dataset_id: str
    total_source_files: int = Field(ge=0)
    uploaded_files: int = Field(ge=0)
    skipped_unchanged_files: int = Field(ge=0)
    failed_files: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    integrity_results: dict[str, IntegrityStatus]
    errors: list[str] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return not self.errors and self.failed_files == 0
