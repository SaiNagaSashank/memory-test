"""Upload or verify the manifest-approved NovaCart corpus."""

import argparse
from collections import Counter
from pathlib import Path
import sys

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.storage import ArtifactManager, SeaweedFSClient, StorageConfig, StorageError, load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=ROOT / "datasets", help="NovaCart dataset directory")
    parser.add_argument("--verify-only", action="store_true", help="verify the corpus without writing to S3")
    args = parser.parse_args()

    try:
        dataset = load_dataset(args.dataset_path)
        config = StorageConfig.from_env(ROOT)
        storage = SeaweedFSClient(config)
        try:
            manager = ArtifactManager(storage)
            if args.verify_only:
                result = manager.verify_dataset(dataset)
            else:
                buckets = manager.initialize_buckets()
                for bucket, created in buckets.items():
                    print(f"{bucket}: {'created' if created else 'already available'}")
                result = manager.upload_dataset(dataset)
        finally:
            storage.close()
    except ValidationError as error:
        print(f"Invalid storage configuration: {error}", file=sys.stderr)
        return 1
    except (ValueError, StorageError, OSError) as error:
        print(f"Dataset operation failed: {error}", file=sys.stderr)
        return 1

    categories = Counter(source.entry.category for source in dataset.sources)
    print("Manifest categories:", ", ".join(f"{name}={count}" for name, count in categories.items()))
    print(f"{result.dataset_id}: files={result.total_source_files}, uploaded={result.uploaded_files}, "
          f"unchanged={result.skipped_unchanged_files}, failed={result.failed_files}, "
          f"bytes={result.total_bytes}, seconds={result.duration_seconds:.2f}")
    integrity = Counter(result.integrity_results.values())
    print("SHA-256:", ", ".join(f"{status}={count}" for status, count in sorted(integrity.items())))
    for error in result.errors:
        print(error, file=sys.stderr)
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
