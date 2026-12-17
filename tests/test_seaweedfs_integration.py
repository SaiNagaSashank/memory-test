"""Opt-in integration coverage against the local SeaweedFS gateway."""

from hashlib import sha256
import os
from pathlib import Path
from uuid import uuid4

import pytest

from src.storage import ArtifactManager, IntegrityStatus, SeaweedFSClient, StorageConfig, UploadStatus, load_dataset

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_SEAWEEDFS_INTEGRATION") != "1", reason="set RUN_SEAWEEDFS_INTEGRATION=1 to use local SeaweedFS",
)


@pytest.fixture
def storage():
    suffix = uuid4().hex
    config = StorageConfig.from_env(ROOT).model_copy(update={
        "source_bucket": f"storage-test-sources-{suffix}",
        "artifact_bucket": f"storage-test-artifacts-{suffix}",
    })
    client = SeaweedFSClient(config)
    created = []
    try:
        for bucket in (config.source_bucket, config.artifact_bucket):
            assert client.create_bucket(bucket), "temporary test bucket already exists"
            created.append(bucket)
        yield client
    finally:
        cleanup_errors = []
        for bucket in created:
            try:
                for key in list(client.list_objects(bucket)):
                    client.delete_object(bucket, key)
                client._s3.delete_bucket(Bucket=bucket)
            except Exception as error:
                cleanup_errors.append(f"{bucket}: {type(error).__name__}")
        client.close()
        assert not cleanup_errors, f"temporary SeaweedFS bucket cleanup failed: {cleanup_errors}"


def test_live_roundtrip_listing_and_scoped_deletion(storage, tmp_path):
    bucket = storage.config.artifact_bucket
    assert storage.health_check()
    assert storage.bucket_exists(bucket)
    assert not storage.create_bucket(bucket)
    original = tmp_path / "original.bin"
    payload = b"\x00\xff first line\r\nsecond line\n"
    original.write_bytes(payload)
    result = storage.upload_file(bucket, "probe/file.bin", original, content_type="application/octet-stream")
    assert result.status == UploadStatus.UPLOADED and result.integrity == IntegrityStatus.VERIFIED, result.error
    assert storage.upload_bytes(bucket, "probe/keep.bin", b"keep").status == UploadStatus.UPLOADED
    downloaded = storage.download_file(bucket, "probe/file.bin", tmp_path / "downloaded.bin")
    assert downloaded.read_bytes() == storage.download_bytes(bucket, "probe/file.bin") == payload
    assert storage.verify_integrity(bucket, "probe/file.bin", sha256(payload).hexdigest())
    meta = storage.get_metadata(bucket, "probe/file.bin").reference
    assert meta.sha256 == sha256(payload).hexdigest() and meta.size_bytes == len(payload)
    assert meta.content_type == "application/octet-stream"
    assert sorted(storage.list_objects(bucket, "probe/", page_size=1)) == ["probe/file.bin", "probe/keep.bin"]
    storage.delete_object(bucket, "probe/file.bin")
    assert not storage.object_exists(bucket, "probe/file.bin")
    assert storage.download_bytes(bucket, "probe/keep.bin") == b"keep"


def test_live_manifest_inventory_and_idempotency(storage):
    dataset = load_dataset(ROOT / "datasets")
    manager = ArtifactManager(storage)
    first = manager.upload_dataset(dataset)
    assert first.succeeded and first.uploaded_files == 71, first.errors
    second = manager.upload_dataset(dataset)
    assert second.succeeded and second.uploaded_files == 0 and second.skipped_unchanged_files == 71, second.errors
    verification = manager.verify_dataset(dataset)
    assert verification.succeeded and set(verification.integrity_results.values()) == {IntegrityStatus.VERIFIED}
    keys = set(storage.list_objects(storage.config.source_bucket))
    assert len(keys) == 71 and keys == {source.key for source in dataset.sources}
    assert list(storage.list_objects(storage.config.artifact_bucket)) == []
    for source in dataset.sources:
        received = manager.get_source_document(dataset, source.entry.source_id)
        assert received.content.encode("utf-8") == source.content
