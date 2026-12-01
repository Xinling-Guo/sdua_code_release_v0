#!/usr/bin/env python3
"""Verify or retrieve the frozen inputs for one GitHub release."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
RELEASE_URL = "https://github.com/Xinling-Guo/sdua_code_release_V0/releases/download/v0.1.0"
FILENAMES = {"low_id_architecture_overlap_units.csv.gz", "frozen_test_bundle.npz"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(destination, expected):
    temporary = None
    try:
        with urlopen(f"{RELEASE_URL}/{destination.name}", timeout=30) as response:
            with NamedTemporaryFile(dir=HERE, delete=False) as handle:
                temporary = Path(handle.name)
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
        actual = file_hash(temporary)
        if actual != expected:
            raise ValueError(f"Downloaded SHA-256 {actual} differs from {expected}")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files only.")
    args = parser.parse_args()
    manifest = {}
    for line in (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        manifest[name] = expected
    if manifest.keys() != FILENAMES:
        raise SystemExit("Unexpected filenames in SHA256SUMS.txt.")

    for name, expected in manifest.items():
        destination = HERE / name
        if not destination.exists():
            if args.check:
                raise SystemExit(f"{name}: missing. Download the v0.1.0 release asset.")
            try:
                download_verified(destination, expected)
            except (OSError, ValueError) as error:
                raise SystemExit(f"{name}: download failed: {error}") from error
        actual = file_hash(destination)
        if actual != expected:
            raise SystemExit(
                f"{name}: SHA-256 mismatch (got {actual}, expected {expected}). "
                "Move the invalid file aside and download the release asset again."
            )
        print(f"{name}: OK")


if __name__ == "__main__":
    main()
