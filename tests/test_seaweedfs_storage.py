"""Storage tests with a mocked S3 client and no network calls."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from botocore.exceptions import ClientError, EndpointConnectionError
from botocore.response import StreamingBody
from pydantic import ValidationError
import pytest

from src.storage import (
    ArtifactManager, DatasetValidationError, IntegrityStatus, ObjectNotFoundError,
    SeaweedFSClient, StorageConfig, StorageError, UploadStatus, load_dataset,
)
from src.storage.artifact_manager import NOVACART_COUNTS


def s3_error(code: str, status: int) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "sensitive SDK details"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, "S3")


@pytest.fixture
def backend(monkeypatch):
    s3 = Mock()
    session = Mock()
    session.client.return_value = s3
    monkeypatch.setattr("src.storage.seaweedfs_client.boto3.Session", lambda: session)
    config = StorageConfig(endpoint_url="http://127.0.0.1:18333",
                           access_key_id="local-test-key", secret_access_key="local-test-secret")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "cloud-key")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "cloud-bearer")
    storage = SeaweedFSClient(config)
    buckets = {}

    def bucket(Bucket):
        if Bucket not in buckets:
            raise s3_error("NoSuchBucket", 404)
        return buckets[Bucket]

    def head(Bucket, Key):
        objects = bucket(Bucket)
        if Key not in objects:
            raise s3_error("NoSuchKey", 404)
        value, kwargs = objects[Key]
        return dict(ContentLength=len(value), ContentType=kwargs["ContentType"], Metadata=kwargs["Metadata"])

    def put(Bucket, Key, Body, ContentLength, **kwargs):
        content = Body if isinstance(Body, bytes) else Body.read()
        assert len(content) == ContentLength
        bucket(Bucket)[Key] = (content, kwargs)

    def get(Bucket, Key):
        head(Bucket, Key)
        data = bucket(Bucket)[Key][0]
        return {"Body": StreamingBody(BytesIO(data), len(data))}

    def pages(Bucket, Prefix, PaginationConfig):
        keys = [key for key in sorted(bucket(Bucket)) if key.startswith(Prefix)]
        size = PaginationConfig["PageSize"]
        yield {}
        for start in range(0, len(keys), size):
            yield {"Contents": [{"Key": key} for key in keys[start:start + size]]}

    s3.head_bucket.side_effect = bucket
    s3.create_bucket.side_effect = lambda Bucket: buckets.setdefault(Bucket, {})
    s3.put_object.side_effect = put
    s3.head_object.side_effect = head
    s3.get_object.side_effect = get
    s3.get_paginator.return_value.paginate.side_effect = pages
    s3.delete_object.side_effect = lambda Bucket, Key: bucket(Bucket).pop(Key, None)
    return SimpleNamespace(storage=storage, sdk=s3, session=session, buckets=buckets)


@pytest.fixture
def corpus(tmp_path):
    entries = []
    for category, count in NOVACART_COUNTS.items():
        directory = tmp_path / "memory_sources" / category
        directory.mkdir(parents=True)
        for index in range(count):
            source = directory / f"{index}.md"
            data = f"{category} {index} café\r\n".encode()
            source.write_bytes(data)
            entries.append(dict(source_id=f"{category}-{index}", category=category,
                                path=source.relative_to(tmp_path).as_posix(),
                                recorded_at="2026-01-05T12:00:00Z", title=source.stem,
                                sha256=sha256(data).hexdigest()))
    (tmp_path / "source_manifest.json").write_text(json.dumps(entries), encoding="utf-8")
    for name in ("evaluation_private", "agent_workspace"):
        separate = tmp_path / name
        separate.mkdir()
        (separate / "private.md").write_bytes(b"excluded")
    (tmp_path / ".env").write_bytes(b"credentials outside source tree")
    return tmp_path, entries


def test_configuration_and_credential_protection(backend):
    config = backend.storage.config
    for text in (repr(config), config.model_dump_json(), str(config.model_dump())):
        assert "local-test-key" not in text and "local-test-secret" not in text
    options = backend.session.client.call_args.kwargs
    assert options["endpoint_url"] == "http://127.0.0.1:18333"
    assert options["aws_access_key_id"] == "local-test-key"
    assert options["aws_secret_access_key"] == "local-test-secret"
    assert options["config"].s3["addressing_style"] == "path"
    with pytest.raises(StorageError):
        backend.storage._guard_endpoint(SimpleNamespace(url="https://s3.amazonaws.com/bucket"))
    with pytest.raises(ValidationError):
        StorageConfig.model_validate(config.model_copy(update={"artifact_bucket": config.source_bucket}))
    with pytest.raises(ValidationError):
        StorageConfig.model_validate(config.model_copy(update={"connect_timeout": 0}))


@pytest.mark.parametrize("url", [
    "https://s3.amazonaws.com", "http://127.0.0.1@example.com", "http://127.0.0.1/foo",
    "http://localhost:99999", "http://user:test-secret@localhost:18333",
])
def test_invalid_endpoint_is_rejected_without_printing_credentials(url):
    with pytest.raises(ValidationError) as error:
        StorageConfig(endpoint_url=url, access_key_id="local-key", secret_access_key="test-secret")
    assert "test-secret" not in str(error.value)


def test_bucket_initialization_and_close(backend):
    manager = ArtifactManager(backend.storage)
    assert manager.initialize_buckets() == {"novacart-sources": True, "evaluation-artifacts": True}
    assert manager.initialize_buckets() == {"novacart-sources": False, "evaluation-artifacts": False}
    assert backend.sdk.create_bucket.call_count == 2
    assert backend.storage.health_check()
    backend.storage.close()
    backend.sdk.close.assert_called_once()


def test_file_and_byte_roundtrips_with_metadata(backend, tmp_path):
    client = backend.storage
    client.create_bucket("bucket")
    local = tmp_path / "source.md"
    local.write_bytes(b"line one\r\nline two\x00")
    upload = client.upload_file("bucket", "docs/a b.md", local, source_document_id="doc-1")
    assert upload.status == UploadStatus.UPLOADED and upload.integrity == IntegrityStatus.VERIFIED
    head = client.get_metadata("bucket", "docs/a b.md")
    assert head.reference.uri == "s3://bucket/docs/a%20b.md"
    assert head.reference.sha256 == sha256(local.read_bytes()).hexdigest()
    assert head.reference.source_document_id == "doc-1"
    assert head.reference.size_bytes == len(local.read_bytes())
    target = tmp_path / "download.md"
    client.download_file("bucket", "docs/a b.md", target)
    assert target.read_bytes() == local.read_bytes()
    assert client.upload_bytes("bucket", "blob", b"\x00\xff").status == UploadStatus.UPLOADED
    assert client.download_bytes("bucket", "blob") == b"\x00\xff"
    assert not client.verify_integrity("bucket", "blob", "0" * 64)
    assert client.verify_integrity("bucket", "blob", sha256(b"\x00\xff").hexdigest())


def test_prefix_listing_paginates_and_delete_is_scoped(backend):
    client = backend.storage
    client.create_bucket("bucket")
    for key in ("a/1", "a/2", "b/1"):
        assert client.upload_bytes("bucket", key, b"data").status == UploadStatus.UPLOADED
    assert list(client.list_objects("bucket", "a/", page_size=1)) == ["a/1", "a/2"]
    backend.sdk.get_paginator.assert_called_with("list_objects_v2")
    client.delete_object("bucket", "a/1")
    assert list(client.list_objects("bucket")) == ["a/2", "b/1"]


def test_missing_and_failed_operations_are_distinguishable(backend, tmp_path):
    client = backend.storage
    assert not client.bucket_exists("missing")
    assert not client.object_exists("missing", "key")
    destination = tmp_path / "existing"
    destination.write_bytes(b"original")
    with pytest.raises(ObjectNotFoundError):
        client.download_file("missing", "key", destination)
    assert destination.read_bytes() == b"original"
    backend.sdk.head_object.side_effect = s3_error("AccessDenied", 403)
    with pytest.raises(StorageError, match="HTTP 403"):
        client.object_exists("bucket", "key")
    backend.sdk.list_buckets.side_effect = EndpointConnectionError(endpoint_url="http://private-endpoint")
    with pytest.raises(StorageError, match=r"^check SeaweedFS connectivity failed \(EndpointConnectionError\)$"):
        client.health_check()
    backend.sdk.put_object.side_effect = s3_error("InternalError", 500)
    result = client.upload_bytes("bucket", "key", b"a")
    assert result.status == UploadStatus.FAILED and result.integrity == IntegrityStatus.NOT_CHECKED
    assert "sensitive SDK details" not in result.error


def test_dataset_idempotency_integrity_and_metadata(backend, corpus):
    root, entries = corpus
    manager = ArtifactManager(backend.storage)
    dataset = load_dataset(root)
    manager.initialize_buckets()
    first = manager.upload_dataset(dataset)
    assert first.succeeded and first.uploaded_files == 71
    second = manager.upload_dataset(dataset)
    assert second.succeeded and second.skipped_unchanged_files == 71
    assert backend.sdk.put_object.call_count == 71
    assert set(manager.verify_dataset(dataset).integrity_results.values()) == {IntegrityStatus.VERIFIED}
    all_keys = list(backend.storage.list_objects("novacart-sources"))
    assert set(all_keys) == {entry["path"].removeprefix("memory_sources/") for entry in entries}
    refs = manager.list_source_documents(dataset)
    assert len(refs) == 71
    entry = entries[0]
    document = manager.get_source_document(dataset, refs[0].document_id)
    assert document.content.encode("utf-8") == (root / entry["path"]).read_bytes()
    assert document.metadata["relative_path"] == entry["path"]
    assert document.category == entry["category"]
    assert document.original_timestamp.isoformat() == "2026-01-05T12:00:00+00:00"
    assert document.source_uri == refs[0].source_uri
    with pytest.raises(ObjectNotFoundError):
        manager.get_source_document(dataset, "private")
    key = all_keys[0]
    objects = backend.buckets["novacart-sources"]
    _, headers = objects[key]
    objects[key] = (b"corrupted content", headers)
    assert manager.verify_dataset(dataset).failed_files == 1
    repaired = manager.upload_dataset(dataset)
    assert (repaired.uploaded_files, repaired.skipped_unchanged_files) == (1, 70)
    backend.storage.upload_bytes("novacart-sources", "unexpected.md", b"test")
    assert not manager.verify_dataset(dataset).succeeded


@pytest.mark.parametrize("unsafe", [
    "evaluation_private/answers.md", "memory_sources/architecture/../../private.md",
    r"memory_sources\architecture\bad.md", "memory_sources/architecture/C:bad.md",
    "memory_sources/architecture/CON.md", "memory_sources/architecture/.env",
])
def test_unsafe_manifest_paths_are_rejected(corpus, unsafe):
    root, entries = corpus
    entries[0]["path"] = unsafe
    (root / "source_manifest.json").write_text(json.dumps(entries), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="unsafe manifest path"):
        load_dataset(root)


def test_source_inventory_and_checksum_fail_before_upload(corpus):
    root, entries = corpus
    (root / entries[0]["path"]).unlink()
    (root / entries[1]["path"]).write_bytes(b"edited")
    (root / "memory_sources/architecture/unexpected.md").write_bytes(b"unexpected")
    with pytest.raises(DatasetValidationError) as error:
        load_dataset(root)
    for detail in ("missing source files", "unexpected source files", "SHA-256 mismatch"):
        assert detail in str(error.value)


def test_artifacts_are_isolated_by_provider_and_run(backend):
    manager = ArtifactManager(backend.storage)
    manager.initialize_buckets()
    for provider, run in (("cognee", "run1"), ("cognee", "run10"), ("mem0", "run1")):
        result = manager.store_artifact(provider, run, "logs/result.txt", f"{provider}-{run}".encode())
        assert result.status == UploadStatus.UPLOADED
    assert manager.list_artifacts("cognee", "run1") == ["cognee/run1/logs/result.txt"]
    assert manager.get_artifact("mem0", "run1", "logs/result.txt") == b"mem0-run1"
    assert list(backend.storage.list_objects("novacart-sources")) == []
    for provider, run, name in (("cognee", "../run", "valid"), ("unknown", "run", "valid"),
                                ("cognee", "run", "logs/../file"), ("cognee", "run", "/file")):
        with pytest.raises(ValueError):
            manager.store_artifact(provider, run, name, b"unsafe")
