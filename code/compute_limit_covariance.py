#!/usr/bin/env python3
"""Compute the fine-grid Monte Carlo reference for the limiting covariance."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from numerical_model import h_and_gradient
from publication_experiment import project_bloch_ball

ALPHA0, BETA0, T = 1.2, 0.7, 5.0
DT = 1.0e-3
PATHS = 25000
BATCH_SIZE = 5000
SEED = 20260816


def main() -> None:
    n = int(round(T / DT))
    times = np.arange(n, dtype=float) * DT
    h, dh = h_and_gradient((ALPHA0, BETA0), times)
    information = DT * (dh.T @ dh)
    score_second_moment = np.zeros((2, 2))
    count = 0

    for batch_index, start in enumerate(range(0, PATHS, BATCH_SIZE)):
        size = min(BATCH_SIZE, PATHS - start)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, batch_index]))
        x = np.zeros(size)
        y = np.zeros(size)
        z = np.ones(size)
        score = np.zeros((size, 2))
        sqrt_dt = math.sqrt(DT)
        b2 = BETA0**2

        for k in range(n):
            d_w = rng.normal(0.0, sqrt_dt, size)
            d_y = 2.0 * BETA0 * z * DT + d_w
            score += (d_y - h[k] * DT)[:, None] * dh[k]

            x0, y0, z0 = x.copy(), y.copy(), z.copy()
            x = x0 - 2.0 * b2 * x0 * DT - 2.0 * BETA0 * z0 * x0 * d_w
            y = y0 + (-2.0 * b2 * y0 - ALPHA0 * z0) * DT - 2.0 * BETA0 * z0 * y0 * d_w
            z = z0 + ALPHA0 * y0 * DT + 2.0 * BETA0 * (1.0 - z0 * z0) * d_w
            project_bloch_ball(x, y, z)

        score_second_moment += score.T @ score
        count += size

    sigma = score_second_moment / count
    information_inv = np.linalg.inv(information)
    V = information_inv @ sigma @ information_inv

    out = Path("results/limit_covariance.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Delta_t", "cov_11", "cov_12", "cov_22", "paths", "seed", "batch_size"])
        writer.writerow([DT, V[0, 0], V[0, 1], V[1, 1], PATHS, SEED, BATCH_SIZE])
    print(V)


if __name__ == "__main__":
    main()
