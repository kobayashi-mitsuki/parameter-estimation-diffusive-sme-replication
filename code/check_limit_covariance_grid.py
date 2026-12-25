#!/usr/bin/env python3
"""Paired-grid sensitivity check for the limiting covariance approximation.

The fine Euler--Maruyama scheme uses dt=1e-4.  Every ten consecutive fine-grid
Brownian increments are aggregated and used to drive the paired dt=1e-3 scheme.
Thus the two approximations are compared pathwise under the same Brownian
realizations, exactly as described in Section 5 of the manuscript.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from numerical_model import h_and_gradient
from publication_experiment import project_bloch_ball

ALPHA0 = 1.2
BETA0 = 0.7
T = 5.0
COARSE_DT = 1.0e-3
FINE_DT = 1.0e-4
RATIO = 10
PATHS = 25000
BATCH_SIZE = 5000
SEED = 20260817


def reference_objects(dt: float):
    n = int(round(T / dt))
    times = np.arange(n, dtype=float) * dt
    h, dh = h_and_gradient((ALPHA0, BETA0), times)
    information = dt * (dh.T @ dh)
    return h, dh, information


def update_state(x, y, z, d_w, dt):
    b2 = BETA0**2
    x0, y0, z0 = x.copy(), y.copy(), z.copy()
    x = x0 - 2.0 * b2 * x0 * dt - 2.0 * BETA0 * z0 * x0 * d_w
    y = y0 + (-2.0 * b2 * y0 - ALPHA0 * z0) * dt - 2.0 * BETA0 * z0 * y0 * d_w
    z = z0 + ALPHA0 * y0 * dt + 2.0 * BETA0 * (1.0 - z0 * z0) * d_w
    project_bloch_ball(x, y, z)
    return x, y, z


def main() -> None:
    if not math.isclose(COARSE_DT / FINE_DT, RATIO):
        raise RuntimeError("coarse/fine grid ratio is inconsistent")

    h_c, dh_c, info_c = reference_objects(COARSE_DT)
    h_f, dh_f, info_f = reference_objects(FINE_DT)
    n_c = len(h_c)

    second_c = np.zeros((2, 2))
    second_f = np.zeros((2, 2))
    count = 0

    for batch_index, start in enumerate(range(0, PATHS, BATCH_SIZE)):
        size = min(BATCH_SIZE, PATHS - start)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, batch_index]))

        xc = np.zeros(size); yc = np.zeros(size); zc = np.ones(size)
        xf = np.zeros(size); yf = np.zeros(size); zf = np.ones(size)
        score_c = np.zeros((size, 2))
        score_f = np.zeros((size, 2))
        sqrt_fine = math.sqrt(FINE_DT)

        for kc in range(n_c):
            d_w_coarse = np.zeros(size)
            fine_start = kc * RATIO
            for ell in range(RATIO):
                kf = fine_start + ell
                d_w = rng.normal(0.0, sqrt_fine, size)
                d_y_f = 2.0 * BETA0 * zf * FINE_DT + d_w
                score_f += (d_y_f - h_f[kf] * FINE_DT)[:, None] * dh_f[kf]
                xf, yf, zf = update_state(xf, yf, zf, d_w, FINE_DT)
                d_w_coarse += d_w

            d_y_c = 2.0 * BETA0 * zc * COARSE_DT + d_w_coarse
            score_c += (d_y_c - h_c[kc] * COARSE_DT)[:, None] * dh_c[kc]
            xc, yc, zc = update_state(xc, yc, zc, d_w_coarse, COARSE_DT)

        second_c += score_c.T @ score_c
        second_f += score_f.T @ score_f
        count += size

    sigma_c = second_c / count
    sigma_f = second_f / count
    inv_c = np.linalg.inv(info_c)
    inv_f = np.linalg.inv(info_f)
    Vc = inv_c @ sigma_c @ inv_c
    Vf = inv_f @ sigma_f @ inv_f

    changes = np.abs(np.array([Vc[0, 0] - Vf[0, 0], Vc[0, 1] - Vf[0, 1], Vc[1, 1] - Vf[1, 1]]))
    fine_entries = np.abs(np.array([Vf[0, 0], Vf[0, 1], Vf[1, 1]]))
    relative = changes / fine_entries

    out = Path("results/limit_covariance_grid_check.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["quantity", "value"])
        writer.writerow(["paths", PATHS])
        writer.writerow(["seed", SEED])
        writer.writerow(["coarse_dt", COARSE_DT])
        writer.writerow(["fine_dt", FINE_DT])
        writer.writerow(["abs_change_V11", changes[0]])
        writer.writerow(["abs_change_V12", changes[1]])
        writer.writerow(["abs_change_V22", changes[2]])
        writer.writerow(["max_relative_change", relative.max()])

    print("coarse V =")
    print(Vc)
    print("fine V =")
    print(Vf)
    print("max relative change =", relative.max())


if __name__ == "__main__":
    main()
