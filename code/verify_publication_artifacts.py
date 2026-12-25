#!/usr/bin/env python3
"""Check byte identity of the currently checked-in publication PDFs and tables.

This verifies accepted Git blob hashes, not scientific equivalence of newly
regenerated PDF drawing commands. See verify_histogram_figures.py for the
numerical and layout checks of publication histograms.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path


def git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent
    manifest = root / "results/publication_artifact_manifest.csv"
    failures = []
    with manifest.open(newline="") as f:
        for row in csv.DictReader(f):
            path = (root / row["path"]).resolve()
            expected = row["git_blob_sha"].strip()
            if not path.exists():
                failures.append((str(path), expected, "MISSING"))
                continue
            actual = git_blob_sha(path)
            if actual != expected:
                failures.append((str(path), expected, actual))
            else:
                print(f"OK  {path.relative_to(root.parent)}  {actual}")

    if failures:
        print("\nArtifact mismatches:")
        for path, expected, actual in failures:
            print(f"FAIL {path}\n  expected: {expected}\n  actual:   {actual}")
        raise SystemExit(1)
    print("\nAll publication figures and tables match the recorded Git blobs.")


if __name__ == "__main__":
    main()
