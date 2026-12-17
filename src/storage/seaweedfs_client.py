"""Synchronous S3 operations against the local SeaweedFS gateway."""

from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from hashlib import file_digest, sha256
from mimetypes import guess_type
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import BinaryIO
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from .models import IntegrityStatus, ObjectMetadata, ObjectReference, StorageConfig, UploadResult, UploadStatus


class StorageError(RuntimeError):
    """An S3 operation failed. The message omits request headers and SDK details."""


class ObjectNotFoundError(StorageError):
    """The requested bucket or object does not exist."""


@contextmanager
def _s3_operation(operation: str) -> Iterator[None]:
    try:
        yield
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status == 404 or code in {"404", "NotFound", "NoSuchKey", "NoSuchBucket"}:
            raise ObjectNotFoundError(f"{operation} failed: bucket or object not found") from None
        detail = f" (HTTP {status})" if isinstance(status, int) else ""
        raise StorageError(f"{operation} failed{detail}") from None
    except (BotoCoreError, OSError) as error:
        raise StorageError(f"{operation} failed ({type(error).__name__})") from None


class SeaweedFSClient:
    """Path-style S3 client with explicit credentials and an endpoint guard."""

    def __init__(self, config: StorageConfig) -> None:
        self.config = StorageConfig.model_validate(config)
        self._endpoint = urlsplit(self.config.endpoint_url)
        self._s3 = boto3.Session().client(
            "s3",
            endpoint_url=self.config.endpoint_url,
            aws_access_key_id=self.config.access_key_id.get_secret_value(),
            aws_secret_access_key=self.config.secret_access_key.get_secret_value(),
            region_name=self.config.region,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                proxies={},
                connect_timeout=self.config.connect_timeout,
                read_timeout=self.config.read_timeout,
                retries={"mode": "standard", "total_max_attempts": self.config.total_attempts},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )
        self._s3.meta.events.register("before-send.s3", self._guard_endpoint)

    def _guard_endpoint(self, request, **kwargs) -> None:
        url = urlsplit(request.url)
        if (url.scheme, url.netloc) != (self._endpoint.scheme, self._endpoint.netloc):
            raise StorageError("refused to send an S3 request outside the configured SeaweedFS endpoint")

    def bucket_exists(self, bucket: str) -> bool:
        try:
            with _s3_operation("check bucket"):
                self._s3.head_bucket(Bucket=bucket)
        except ObjectNotFoundError:
            return False
        return True

    def create_bucket(self, bucket: str) -> bool:
        """Return True when created and False when the bucket already exists."""
        if self.bucket_exists(bucket):
            return False
        with _s3_operation("create bucket"):
            try:
                self._s3.create_bucket(Bucket=bucket)
            except self._s3.exceptions.BucketAlreadyOwnedByYou:
                return False
        return True

    def upload_file(self, bucket: str, key: str, path: Path, *,
                    content_type: str | None = None, metadata: Mapping[str, str] | None = None,
                    source_document_id: str | None = None) -> UploadResult:
        started = perf_counter()
        try:
            with Path(path).open("rb") as body:
                checksum = file_digest(body, "sha256").hexdigest()
                size = body.tell()
                body.seek(0)
                return self._upload(bucket, key, body, size, checksum, started,
                                    content_type or guess_type(str(path))[0],
                                    metadata, source_document_id)
        except OSError as error:
            return UploadResult(status=UploadStatus.FAILED, duration_seconds=perf_counter() - started,
                                error=f"read local file failed ({type(error).__name__})")

    def upload_bytes(self, bucket: str, key: str, content: bytes, *,
                     content_type: str | None = None, metadata: Mapping[str, str] | None = None,
                     source_document_id: str | None = None) -> UploadResult:
        started = perf_counter()
        return self._upload(bucket, key, content, len(content), sha256(content).hexdigest(), started,
                            content_type, metadata, source_document_id)

    def _upload(self, bucket: str, key: str, content: bytes | BinaryIO, size: int, checksum: str,
                started: float, content_type: str | None, metadata: Mapping[str, str] | None,
                source_document_id: str | None) -> UploadResult:
        content_type = content_type or "application/octet-stream"
        reference = ObjectReference(bucket=bucket, key=key, size_bytes=size, sha256=checksum,
                                    content_type=content_type, source_document_id=source_document_id)
        headers = {name.lower(): value for name, value in (metadata or {}).items()}
        headers["sha256"] = checksum
        headers.pop("source-document-id", None)
        if source_document_id is not None:
            headers["source-document-id"] = source_document_id
        written = False
        try:
            with _s3_operation("upload object"):
                self._s3.put_object(Bucket=bucket, Key=key, Body=content, ContentLength=size,
                                    ContentType=content_type, Metadata=headers)
            written = True
            if not self.verify_integrity(bucket, key, checksum):
                return UploadResult(status=UploadStatus.FAILED, reference=reference,
                                    duration_seconds=perf_counter() - started,
                                    integrity=IntegrityStatus.MISMATCH, error="SHA-256 mismatch after upload")
        except StorageError as error:
            return UploadResult(status=UploadStatus.FAILED, reference=reference if written else None,
                                duration_seconds=perf_counter() - started, error=str(error))
        return UploadResult(status=UploadStatus.UPLOADED, reference=reference,
                            duration_seconds=perf_counter() - started, integrity=IntegrityStatus.VERIFIED)

    @contextmanager
    def _read_object(self, bucket: str, key: str):
        with _s3_operation("read object"):
            with closing(self._s3.get_object(Bucket=bucket, Key=key)["Body"]) as body:
                yield body

    def download_bytes(self, bucket: str, key: str) -> bytes:
        with self._read_object(bucket, key) as body:
            return body.read()

    def download_file(self, bucket: str, key: str, path: Path) -> Path:
        """Commit the local file only after the complete response is read."""
        path = Path(path)
        temporary_path = None
        try:
            with self._read_object(bucket, key) as body:
                with NamedTemporaryFile(dir=path.parent, delete=False) as target:
                    temporary_path = Path(target.name)
                    copyfileobj(body, target)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return path

    def list_objects(self, bucket: str, prefix: str = "", *, page_size: int = 1000) -> Iterator[str]:
        """Yield object keys across all S3 listing pages."""
        if not 1 <= page_size <= 1000:
            raise ValueError("page_size must be between 1 and 1000")
        with _s3_operation("list objects"):
            pages = self._s3.get_paginator("list_objects_v2").paginate(
                Bucket=bucket, Prefix=prefix, PaginationConfig={"PageSize": page_size},
            )
            for page in pages:
                for entry in page.get("Contents", []):
                    yield entry["Key"]

    def get_metadata(self, bucket: str, key: str) -> ObjectMetadata:
        with _s3_operation("read object metadata"):
            response = self._s3.head_object(Bucket=bucket, Key=key)
        metadata = response.get("Metadata", {})
        return ObjectMetadata(
            reference=ObjectReference(bucket=bucket, key=key, size_bytes=response["ContentLength"],
                                      content_type=response.get("ContentType"), sha256=metadata.get("sha256"),
                                      source_document_id=metadata.get("source-document-id")),
            metadata=metadata,
        )

    def object_exists(self, bucket: str, key: str) -> bool:
        try:
            with _s3_operation("check object"):
                self._s3.head_object(Bucket=bucket, Key=key)
        except ObjectNotFoundError:
            return False
        return True

    def delete_object(self, bucket: str, key: str) -> None:
        """Issue an idempotent deletion for one exact object key."""
        with _s3_operation("delete object"):
            self._s3.delete_object(Bucket=bucket, Key=key)

    def verify_integrity(self, bucket: str, key: str, expected_sha256: str) -> bool:
        checksum = sha256()
        with self._read_object(bucket, key) as body:
            for chunk in body.iter_chunks(chunk_size=64 * 1024):
                checksum.update(chunk)
        return checksum.hexdigest() == expected_sha256

    def health_check(self) -> bool:
        """Check signed connectivity. Raise StorageError when the API is unavailable."""
        with _s3_operation("check SeaweedFS connectivity"):
            self._s3.list_buckets()
        return True

    def close(self) -> None:
        self._s3.close()
