#!/usr/bin/env python3
"""Reproduce the verified 1000-replication Monte Carlo publication run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import publication_experiment as exp


def array_sha256(array: np.ndarray) -> str:
    """Hash array metadata and C-order bytes, independent of NPZ container metadata."""
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(b"\0")
    h.update(repr(a.shape).encode("ascii"))
    h.update(b"\0")
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def run_worker(batch_index: int, outdir: Path) -> None:
    cfg = exp.Config()
    _, alpha, beta, cache = exp.precompute_grid(cfg)
    estimates, vhats, conds, statuses, diagnostics = exp.simulate_batch(
        batch_index, cfg, alpha, beta, cache
    )
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outdir / f"batch_{batch_index:02d}.npz",
        estimates=estimates,
        vhats=vhats,
        condition_numbers=conds,
        statuses=np.array(statuses, dtype=object),
        diagnostics=np.array(diagnostics, dtype=object),
    )


def combine(outdir: Path, results_dir: Path, tables_dir: Path) -> None:
    cfg = exp.Config()
    parts = [
        np.load(outdir / f"batch_{k:02d}.npz", allow_pickle=True)
        for k in range(exp.BATCHES)
    ]
    estimates = np.concatenate([p["estimates"] for p in parts])
    vhats = np.concatenate([p["vhats"] for p in parts])
    conds = np.concatenate([p["condition_numbers"] for p in parts])
    statuses = [tuple(s) for p in parts for s in p["statuses"].tolist()]
    diagnostics = [tuple(s) for p in parts for s in p["diagnostics"].tolist()]
    if estimates.shape[0] != cfg.replicates:
        raise RuntimeError(f"expected {cfg.replicates} replications, got {estimates.shape[0]}")

    # This archive records the result of the current reproduction run.  Exact
    # comparison with the accepted publication arrays is deliberately handled
    # by verify_canonical_replication.py, not by the reproduction step itself.
    results_dir.mkdir(parents=True, exist_ok=True)
    archive = results_dir / "discrete_mesh_replications.npz"
    np.savez_compressed(
        archive,
        estimates=estimates,
        vhats=vhats,
        condition_numbers=conds,
        N_values=exp.N_VALUES,
        Delta_t_values=exp.DT_VALUES,
        alpha0=cfg.alpha0,
        beta0=cfg.beta0,
    )

    with (results_dir / "replication_array_hashes.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["array", "sha256"])
        writer.writerow(["estimates", array_sha256(estimates)])
        writer.writerow(["vhats", array_sha256(vhats)])
        writer.writerow(["condition_numbers", array_sha256(conds)])

    exp.write_summary(estimates, vhats, conds, cfg, results_dir)
    exp.write_tables(estimates, tables_dir)
    exp.write_status_summary(statuses, results_dir)
    exp.write_optimizer_diagnostics(diagnostics, results_dir)
    exp.write_settings(cfg, results_dir)
    exp.write_environment(results_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--combine-only", action="store_true")
    parser.add_argument("--batch-dir", type=Path, default=Path("work/verified_batches"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("../tables"))
    args = parser.parse_args()

    if args.batch_index is not None and args.combine_only:
        parser.error("--batch-index and --combine-only are mutually exclusive")

    if args.batch_index is not None:
        run_worker(args.batch_index, args.batch_dir)
        return

    if args.combine_only:
        combine(args.batch_dir, args.results_dir, args.tables_dir)
        return

    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    for k in range(exp.BATCHES):
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--batch-index", str(k),
                "--batch-dir", str(args.batch_dir),
            ],
            check=True,
            env=env,
        )
    combine(args.batch_dir, args.results_dir, args.tables_dir)


if __name__ == "__main__":
    main()
