#!/usr/bin/env python3
"""Run the complete Section 5 numerical reproduction pipeline.

Run this script from any directory. It executes all numerical calculations in
``code/`` and finishes by checking the manuscript-reported values, publication
figure content and exact equality with the canonical Monte Carlo arrays.
Byte-exact publication PDF checks are available with --strict-publication-bytes.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(script: str, root: Path, env: dict[str, str]) -> None:
    print(f"\n==> {script}", flush=True)
    subprocess.run([sys.executable, script], cwd=root, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-publication-bytes", action="store_true",
        help="Require byte-for-byte agreement with the accepted PDF/table files "
             "after figure regeneration (not required for scientific reproduction).",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })

    run("check_environment.py", root, env)
    run("compute_limit_covariance.py", root, env)
    run("check_limit_covariance_grid.py", root, env)
    run("reproduce_verified_monte_carlo.py", root, env)
    run("generate_publication_figures.py", root, env)
    run("verify_numerical_results.py", root, env)
    run("verify_histogram_figures.py", root, env)
    run("verify_canonical_replication.py", root, env)
    if args.strict_publication_bytes:
        run("verify_publication_artifacts.py", root, env)
    else:
        print("\nPDF-byte-identity comparison skipped: PDF serialization may differ "
              "despite matching numerical and visual content. "
              "Run verify_publication_artifacts.py separately on a clean "
              "checkout to verify the accepted publication files.")


if __name__ == "__main__":
    main()
