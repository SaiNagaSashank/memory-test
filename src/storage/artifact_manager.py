"""Manifest-approved source storage and run-scoped artifact paths."""

import re
import stat
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from os import stat_result
from pathlib import Path, PureWindowsPath
from time import perf_counter

from pydantic import AwareDatetime, BaseModel, ConfigDict, TypeAdapter, ValidationError

from ..providers.models import MemoryDocument, SourceReference
from .models import SHA256, DatasetUploadResult, IntegrityStatus, ObjectReference, UploadResult, UploadStatus
from .seaweedfs_client import ObjectNotFoundError, SeaweedFSClient, StorageError

NOVACART_COUNTS = {
    "architecture": 6, "conversations": 20, "decisions": 10,
    "bugs": 10, "updates": 10, "distractors": 15,
}
ARTIFACT_PROVIDERS = frozenset({"cognee", "mem0", "graphiti", "baseline"})
SOURCE_CONTENT_TYPE = "text/markdown; charset=utf-8"
SEGMENT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")


class DatasetValidationError(ValueError):
    """The local corpus does not match the approved source manifest."""


class _ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    source_id: str
    category: str
    path: str
    recorded_at: AwareDatetime
    title: str
    sha256: SHA256


@dataclass(frozen=True)
class _SourceFile:
    entry: _ManifestEntry
    content: bytes = field(repr=False)

    @property
    def key(self) -> str:
        return self.entry.path.removeprefix("memory_sources/")

    @property
    def object_metadata(self) -> dict[str, str]:
        return {
            "category": self.entry.category,
            "recorded-at": self.entry.recorded_at.isoformat(),
            "relative-path": self.entry.path,
        }


@dataclass(frozen=True)
class ValidatedDataset:
    """Snapshot of the approved source bytes checked before any S3 writes."""

    dataset_id: str
    sources: tuple[_SourceFile, ...]


def _safe_segment(value: str) -> bool:
    return bool(SEGMENT.fullmatch(value)) and not value.endswith(".") and not PureWindowsPath(value).is_reserved()


def _reject_links(path: Path, info: stat_result) -> None:
    # Junctions and other Windows reparse points must be checked before traversal.
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise DatasetValidationError(f"links and reparse points are forbidden in the source tree: {path.name!r}")


def _source_files(directory: Path) -> set[str]:
    collected = set()
    pending = [directory]
    while pending:
        current = pending.pop()
        for path in current.iterdir():
            info = path.lstat()
            _reject_links(path, info)
            relative = path.relative_to(directory)
            if stat.S_ISDIR(info.st_mode):
                if len(relative.parts) != 1 or path.name not in NOVACART_COUNTS:
                    raise DatasetValidationError(f"unexpected source directory: {relative.as_posix()!r}")
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                collected.add(relative.as_posix())
            else:
                raise DatasetValidationError(f"unexpected source entry: {relative.as_posix()!r}")
    return collected


def load_dataset(root: Path) -> ValidatedDataset:
    """Validate structure, inventory and checksums before returning approved bytes."""
    root = Path(root).resolve()
    manifest_path = root / "source_manifest.json"
    source_root = root / "memory_sources"
    for path in (manifest_path, source_root):
        _reject_links(path, path.lstat())
    if not manifest_path.is_file() or not source_root.is_dir():
        raise DatasetValidationError("expected a regular source manifest and memory_sources directory")
    try:
        entries = TypeAdapter(list[_ManifestEntry]).validate_json(manifest_path.read_bytes())
    except ValidationError:
        raise DatasetValidationError("source manifest has invalid JSON or fields") from None
    counts = dict(Counter(entry.category for entry in entries))
    if counts != NOVACART_COUNTS:
        raise DatasetValidationError(f"manifest category counts must match {NOVACART_COUNTS}")

    expected = set()
    ids = set()
    for entry in entries:
        parts = entry.path.split("/")
        if (len(parts) != 3 or parts[:2] != ["memory_sources", entry.category]
                or not _safe_segment(parts[2]) or not parts[2].endswith(".md")):
            raise DatasetValidationError("unsafe manifest path outside the approved category/Markdown layout")
        key = "/".join(parts[1:])
        if (key.casefold() in expected or entry.source_id.casefold() in ids
                or not _safe_segment(entry.source_id)):
            raise DatasetValidationError("invalid or duplicate source ID or path")
        expected.add(key.casefold())
        ids.add(entry.source_id.casefold())

    manifest_keys = {entry.path.removeprefix("memory_sources/") for entry in entries}
    actual_keys = _source_files(source_root)
    errors = [f"missing source files: {sorted(manifest_keys - actual_keys)!r}"] if manifest_keys - actual_keys else []
    if unexpected := actual_keys - manifest_keys:
        errors.append(f"unexpected source files: {sorted(unexpected)!r}")
    sources = []
    for entry in entries:
        key = entry.path.removeprefix("memory_sources/")
        if key not in actual_keys:
            continue
        path = source_root / key
        _reject_links(path, path.lstat())
        if not path.resolve(strict=True).is_relative_to(source_root):
            raise DatasetValidationError("a manifest source resolves outside memory_sources")
        content = path.read_bytes()
        if sha256(content).hexdigest() != entry.sha256:
            errors.append(f"SHA-256 mismatch: {key}")
            continue
        try:
            if not content.decode("utf-8").strip():
                errors.append(f"empty source text: {key}")
        except UnicodeDecodeError:
            errors.append(f"non-UTF-8 source: {key}")
        sources.append(_SourceFile(entry, content))
    if errors:
        raise DatasetValidationError("\n".join(errors))
    return ValidatedDataset("novacart", tuple(sources))


class ArtifactManager:
    """Keep the approved corpus separate from provider and run artifacts."""

    def __init__(self, storage: SeaweedFSClient) -> None:
        self.storage = storage

    def initialize_buckets(self) -> dict[str, bool]:
        config = self.storage.config
        return {bucket: self.storage.create_bucket(bucket)
                for bucket in (config.source_bucket, config.artifact_bucket)}

    def _metadata_matches(self, source: _SourceFile) -> bool:
        obj = self.storage.get_metadata(self.storage.config.source_bucket, source.key)
        return (
            obj.reference.sha256 == source.entry.sha256
            and obj.reference.source_document_id == source.entry.source_id
            and obj.reference.size_bytes == len(source.content)
            and obj.reference.content_type == SOURCE_CONTENT_TYPE
            and all(obj.metadata.get(key) == value for key, value in source.object_metadata.items())
        )

    def _check_source(self, source: _SourceFile) -> bool:
        return self._metadata_matches(source) and self.storage.verify_integrity(
            self.storage.config.source_bucket, source.key, source.entry.sha256,
        )

    def upload_dataset(self, dataset: ValidatedDataset) -> DatasetUploadResult:
        """Write missing or changed manifest objects and verify every source."""
        return self._sync_dataset(dataset, upload=True)

    def verify_dataset(self, dataset: ValidatedDataset) -> DatasetUploadResult:
        """Verify exact bucket inventory, metadata and content without writing."""
        return self._sync_dataset(dataset, upload=False)

    def _sync_dataset(self, dataset: ValidatedDataset, *, upload: bool) -> DatasetUploadResult:
        started = perf_counter()
        bucket = self.storage.config.source_bucket
        existing = set(self.storage.list_objects(bucket))
        unexpected = existing - {source.key for source in dataset.sources}
        errors = [f"unexpected objects in source bucket: {sorted(unexpected)!r}"] if unexpected else []
        uploaded = skipped = failed = 0
        integrity = {}
        for source in dataset.sources:
            status = IntegrityStatus.NOT_CHECKED
            try:
                if source.key in existing and self._check_source(source):
                    status = IntegrityStatus.VERIFIED
                    skipped += 1
                elif upload and not unexpected:
                    result = self.storage.upload_bytes(
                        bucket, source.key, source.content, content_type=SOURCE_CONTENT_TYPE,
                        metadata=source.object_metadata, source_document_id=source.entry.source_id,
                    )
                    status = result.integrity
                    if result.status == UploadStatus.FAILED:
                        raise StorageError(result.error or "upload failed")
                    if not self._metadata_matches(source):
                        status = IntegrityStatus.MISMATCH
                        raise StorageError("stored metadata differs from the manifest")
                    uploaded += 1
                else:
                    if source.key in existing:
                        status = IntegrityStatus.MISMATCH
                    raise StorageError("missing object" if source.key not in existing else "content or metadata mismatch")
            except (StorageError, ValidationError) as error:
                failed += 1
                detail = str(error) if isinstance(error, StorageError) else "invalid object metadata"
                errors.append(f"{source.key}: {detail}")
            integrity[source.key] = status
        return DatasetUploadResult(
            dataset_id=dataset.dataset_id, total_source_files=len(dataset.sources),
            uploaded_files=uploaded, skipped_unchanged_files=skipped, failed_files=failed,
            total_bytes=sum(len(source.content) for source in dataset.sources),
            duration_seconds=perf_counter() - started, integrity_results=integrity, errors=errors,
        )

    def list_source_documents(self, dataset: ValidatedDataset) -> list[SourceReference]:
        """List present, approved objects in manifest order."""
        bucket = self.storage.config.source_bucket
        keys = set(self.storage.list_objects(bucket))
        return [
            SourceReference(document_id=source.entry.source_id, source_uri=self._reference(source).uri)
            for source in dataset.sources if source.key in keys
        ]

    def _reference(self, source: _SourceFile) -> ObjectReference:
        return ObjectReference(bucket=self.storage.config.source_bucket, key=source.key,
                               content_type=SOURCE_CONTENT_TYPE, size_bytes=len(source.content),
                               sha256=source.entry.sha256, source_document_id=source.entry.source_id)

    def get_source_document(self, dataset: ValidatedDataset, document_id: str) -> MemoryDocument:
        """Retrieve verified UTF-8 source text in the common provider format."""
        for source in dataset.sources:
            if source.entry.source_id == document_id:
                reference = self._reference(source)
                content = self.storage.download_bytes(reference.bucket, reference.key)
                if sha256(content).hexdigest() != source.entry.sha256:
                    raise StorageError("source content differs from the manifest")
                return MemoryDocument(
                    document_id=document_id, content=content.decode("utf-8"), source_uri=reference.uri,
                    category=source.entry.category, original_timestamp=source.entry.recorded_at,
                    metadata={"relative_path": source.entry.path, "title": source.entry.title,
                              "sha256": source.entry.sha256},
                )
        raise ObjectNotFoundError("source document is not in the approved manifest")

    @staticmethod
    def _artifact_prefix(provider: str, run_id: str) -> str:
        if provider not in ARTIFACT_PROVIDERS or not _safe_segment(run_id):
            raise ValueError("invalid artifact provider or run ID")
        return f"{provider}/{run_id}/"

    def _artifact_key(self, provider: str, run_id: str, name: str) -> str:
        if not all(_safe_segment(segment) for segment in name.split("/")):
            raise ValueError("invalid artifact name")
        return self._artifact_prefix(provider, run_id) + name

    def store_artifact(self, provider: str, run_id: str, name: str, content: bytes, *,
                       content_type: str | None = None) -> UploadResult:
        return self.storage.upload_bytes(self.storage.config.artifact_bucket,
                                         self._artifact_key(provider, run_id, name), content,
                                         content_type=content_type)

    def get_artifact(self, provider: str, run_id: str, name: str) -> bytes:
        return self.storage.download_bytes(self.storage.config.artifact_bucket,
                                           self._artifact_key(provider, run_id, name))

    def list_artifacts(self, provider: str, run_id: str) -> list[str]:
        return list(self.storage.list_objects(self.storage.config.artifact_bucket,
                                             self._artifact_prefix(provider, run_id)))
