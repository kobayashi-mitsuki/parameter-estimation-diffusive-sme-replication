#!/usr/bin/env python3
"""Check that generated numerical data reproduce the values stated in Section 5."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np


def read_rows(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def find(rows, N, dt):
    for row in rows:
        if int(row["N"]) == N and abs(float(row.get("Delta_t", row.get("Delta_n"))) - dt) < 1e-12:
            return row
    raise KeyError((N, dt))


def assert_close(value, target, tol, label):
    if abs(float(value) - target) > tol:
        raise AssertionError(f"{label}: got {value}, expected {target} within {tol}")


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
        raise AssertionError(f"missing replication hash manifest: {path}")
    with path.open(newline="") as f:
        return {row["array"]: row["sha256"].strip() for row in csv.DictReader(f)}


def verify_replication_archive(results: Path) -> None:
    archive_path = results / "discrete_mesh_replications.npz"
    generated_path = results / "replication_array_hashes.csv"
    if not archive_path.exists():
        raise AssertionError(f"missing tracked publication archive: {archive_path}")

    generated = read_hashes(generated_path)
    data = np.load(archive_path)
    for name in ("estimates", "vhats", "condition_numbers"):
        actual = array_sha256(data[name])
        if generated.get(name) != actual:
            raise AssertionError(
                f"generated hash manifest mismatch for {name}: "
                f"got {generated.get(name)}, archive has {actual}"
            )

    if data["estimates"].shape != (1000, 3, 3, 2):
        raise AssertionError(f"unexpected estimates shape: {data['estimates'].shape}")
    if data["vhats"].shape != (1000, 3, 3, 2, 2):
        raise AssertionError(f"unexpected vhats shape: {data['vhats'].shape}")
    if data["condition_numbers"].shape != (1000, 3, 3):
        raise AssertionError(f"unexpected condition-number shape: {data['condition_numbers'].shape}")


def main() -> None:
    root = Path(__file__).resolve().parent
    results = root / "results"

    verify_replication_archive(results)

    limit_rows = read_rows(results / "limit_covariance.csv")
    if len(limit_rows) != 1:
        raise AssertionError("limit_covariance.csv must contain exactly one data row")
    limit_row = limit_rows[0]
    for key, target in (("cov_11", 1.6805), ("cov_12", 0.6367), ("cov_22", 0.6476)):
        assert_close(limit_row[key], target, 5.0e-5, f"limiting covariance {key}")

    grid = {}
    with (results / "limit_covariance_grid_check.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            grid[row["quantity"]] = row["value"]
    assert_close(grid["paths"], 25000, 0.0, "paired-grid path count")
    assert_close(grid["coarse_dt"], 1.0e-3, 1.0e-15, "paired-grid coarse dt")
    assert_close(grid["fine_dt"], 1.0e-4, 1.0e-15, "paired-grid fine dt")
    percent = 100.0 * float(grid["max_relative_change"])
    assert_close(percent, 0.17, 0.005, "paired-grid maximum relative change (percent)")

    summary = read_rows(results / "summary.csv")
    coarse = find(summary, 1000, 0.5)
    fine = find(summary, 1000, 0.01)
    assert_close(coarse["scaled_alpha_mean"], 2.28, 0.005, "scaled alpha mean at (1000,0.5)")
    assert_close(coarse["scaled_beta_mean"], -1.62, 0.005, "scaled beta mean at (1000,0.5)")
    assert_close(fine["scaled_alpha_mean"], 0.21, 0.005, "scaled alpha mean at (1000,0.01)")
    assert_close(fine["scaled_beta_mean"], 0.09, 0.005, "scaled beta mean at (1000,0.01)")

    cov = read_rows(results / "estimated_covariance_summary.csv")
    finest = find(cov, 1000, 0.01)
    for key, target in (
        ("mean_Vhat_11", 1.6852),
        ("mean_Vhat_12", 0.6408),
        ("mean_Vhat_22", 0.6475),
    ):
        assert_close(finest[key], target, 5.0e-5, f"empirical covariance {key} at (1000,0.01)")

    for dt, expected_undefined in ((0.5, 43), (0.1, 42), (0.01, 42)):
        row = find(cov, 4, dt)
        if int(row["undefined"]) != expected_undefined:
            raise AssertionError(
                f"undefined covariance count at (4,{dt}): got {row['undefined']}, expected {expected_undefined}"
            )

    print("Publication replication archive is internally consistent and numerical summaries agree with Section 5.")


if __name__ == "__main__":
    main()
