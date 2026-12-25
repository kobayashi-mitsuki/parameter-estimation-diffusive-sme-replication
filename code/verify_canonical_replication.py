#!/usr/bin/env python3
"""Strictly compare the current Monte Carlo archive with canonical publication hashes."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np


def array_sha256(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(b"\0")
    h.update(repr(a.shape).encode("ascii"))
    h.update(b"\0")
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def read_hashes(path: Path) -> dict[str, str]:
    if not path.exists():
        raise AssertionError(f"missing hash manifest: {path}")
    with path.open(newline="") as f:
        return {row["array"]: row["sha256"].strip() for row in csv.DictReader(f)}


def main() -> None:
    root = Path(__file__).resolve().parent
    results = root / "results"
    archive_path = results / "discrete_mesh_replications.npz"
    canonical_path = results / "canonical_replication_array_hashes.csv"
    generated_path = results / "replication_array_hashes.csv"

    if not archive_path.exists():
        raise AssertionError(f"missing publication replication archive: {archive_path}")

    canonical = read_hashes(canonical_path)
    generated = read_hashes(generated_path)
    data = np.load(archive_path)

    failures = []
    for name in ("estimates", "vhats", "condition_numbers"):
        actual = array_sha256(data[name])
        if canonical.get(name) != actual:
            failures.append((name, "canonical", canonical.get(name), actual))
        if generated.get(name) != actual:
            failures.append((name, "generated", generated.get(name), actual))

    if failures:
        print("Strict canonical replication check failed.")
        for name, source, expected, actual in failures:
            print(f"{name} ({source} manifest):")
            print(f"  expected: {expected}")
            print(f"  actual:   {actual}")
        raise SystemExit(1)

    print("Current Monte Carlo archive matches the canonical publication arrays exactly.")


if __name__ == "__main__":
    main()
