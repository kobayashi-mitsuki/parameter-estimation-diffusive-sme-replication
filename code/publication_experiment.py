#!/usr/bin/env python3
"""Canonical implementation of the Section 5 publication Monte Carlo experiment.

All publication summaries, consistency tables, optimizer diagnostics, settings,
and the temporary replication archive are generated from this module. The
random-number scheme is batch based and independent of execution order.
"""
from __future__ import annotations

import csv
import math
import platform
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from numerical_model import contrast, exact_h, h_and_gradient, sandwich_covariance

N_VALUES = np.array([4, 100, 1000], dtype=int)
DT_VALUES = np.array([0.5, 0.1, 0.01], dtype=float)
BATCH_SIZE = 50
BATCHES = 20

FD_STEP = 1.0e-5
GN_RIDGE = 1.0e-10
MAX_STEP_NORM = 1.0
CONVERGENCE_TOL = 1.0e-8
ACCEPTANCE_TOL = 1.0e-12


@dataclass(frozen=True)
class Config:
    alpha0: float = 1.2
    beta0: float = 0.7
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 1.0
    T: float = 5.0
    fine_dt: float = 1.0e-3
    replicates: int = 1000
    seed: int = 20260815
    theta_lower: float = 0.0
    theta_upper: float = 10.0
    global_grid_spacing: float = 0.05
    top_k_starts: int = 8
    min_start_separation: float = 0.15
    max_refine_iter: int = 40


def project_bloch_ball(x, y, z):
    radius = np.sqrt(x * x + y * y + z * z)
    mask = radius > 1.0
    if np.any(mask):
        x[mask] /= radius[mask]
        y[mask] /= radius[mask]
        z[mask] /= radius[mask]


def parameter_grid(cfg: Config):
    axis = np.arange(
        cfg.theta_lower,
        cfg.theta_upper + 0.5 * cfg.global_grid_spacing,
        cfg.global_grid_spacing,
    )
    aa, bb = np.meshgrid(axis, axis, indexing="ij")
    return axis, aa.ravel(), bb.ravel()


def precompute_grid(cfg: Config):
    axis, alpha, beta = parameter_grid(cfg)
    cache = {}
    for dt in DT_VALUES:
        n = int(round(cfg.T / float(dt)))
        times = np.arange(n, dtype=float) * float(dt)
        h_all = np.empty((alpha.size, n), dtype=float)
        for start in range(0, alpha.size, 2048):
            stop = min(start + 2048, alpha.size)
            h_all[start:stop] = exact_h(alpha[start:stop], beta[start:stop], times)
        penalty = 0.5 * float(dt) * np.sum(h_all * h_all, axis=1)
        cache[float(dt)] = (times, h_all, penalty)
    return axis, alpha, beta, cache


def local_maximum_candidates(values, axis_size, alpha, beta, cfg: Config):
    surface = values.reshape(axis_size, axis_size)
    padded = np.pad(surface, 1, mode="constant", constant_values=-np.inf)
    mask = np.ones_like(surface, dtype=bool)
    for di in range(3):
        for dj in range(3):
            if di == 1 and dj == 1:
                continue
            mask &= surface >= padded[di:di + axis_size, dj:dj + axis_size]
    candidate_idx = np.flatnonzero(mask.ravel())
    candidate_idx = candidate_idx[np.argsort(values[candidate_idx])[::-1]]

    selected = []
    for k in candidate_idx:
        point = np.array([alpha[k], beta[k]])
        if all(np.linalg.norm(point - q) >= cfg.min_start_separation for q in selected):
            selected.append(point)
            if len(selected) == cfg.top_k_starts:
                break
    if not selected:
        k = int(np.argmax(values))
        selected = [np.array([alpha[k], beta[k]])]
    return selected


def refine(start, d_y_bar, dt, times, cfg: Config):
    """Refine one grid start without changing the published optimization rule."""
    theta = np.asarray(start, dtype=float).copy()
    value = contrast(theta, d_y_bar, dt, times)
    initial_value = value
    status = "max_iter"
    iterations = 0
    for iteration in range(cfg.max_refine_iter):
        iterations = iteration + 1
        h, dh = h_and_gradient(theta, times, step=FD_STEP)
        residual = d_y_bar - h * dt
        grad = dh.T @ residual
        gn = dt * (dh.T @ dh) + GN_RIDGE * np.eye(2)
        try:
            step = np.linalg.solve(gn, grad)
        except np.linalg.LinAlgError:
            status = "singular_gn"
            break
        step_norm = float(np.linalg.norm(step))
        if step_norm > MAX_STEP_NORM:
            step /= step_norm
        if np.max(np.abs(step)) < CONVERGENCE_TOL:
            status = "converged"
            break
        accepted = False
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            trial = np.clip(theta + factor * step, cfg.theta_lower, cfg.theta_upper)
            trial_value = contrast(trial, d_y_bar, dt, times)
            if trial_value >= value - ACCEPTANCE_TOL:
                theta, value = trial, trial_value
                accepted = True
                break
        if not accepted:
            status = "backtracking_stopped"
            break

    if np.any(np.isclose(theta, cfg.theta_lower, atol=CONVERGENCE_TOL)) or np.any(
        np.isclose(theta, cfg.theta_upper, atol=CONVERGENCE_TOL)
    ):
        status = "boundary"

    h, dh = h_and_gradient(theta, times, step=FD_STEP)
    final_grad = dh.T @ (d_y_bar - h * dt)
    diagnostics = {
        "iterations": iterations,
        "gradient_norm": float(np.linalg.norm(final_grad)),
        "gradient_inf_norm": float(np.max(np.abs(final_grad))),
        "objective_gain": float(value - initial_value),
    }
    return theta, value, status, diagnostics


def simulate_batch(batch_index, cfg: Config, alpha_grid, beta_grid, grid_cache):
    """Simulate one deterministic publication batch of 50 replications."""
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, batch_index]))
    B = BATCH_SIZE
    max_n = int(N_VALUES[-1])
    fine_steps = int(round(cfg.T / cfg.fine_dt))
    factors = [int(round(float(dt) / cfg.fine_dt)) for dt in DT_VALUES]
    coarse_steps = [int(round(cfg.T / float(dt))) for dt in DT_VALUES]

    x = np.full((B, max_n), cfg.x0)
    y = np.full((B, max_n), cfg.y0)
    z = np.full((B, max_n), cfg.z0)
    coarse = [np.empty((B, max_n, n)) for n in coarse_steps]
    accum = [np.zeros((B, max_n)) for _ in DT_VALUES]
    coarse_index = [0, 0, 0]
    sqrt_dt = math.sqrt(cfg.fine_dt)
    a, b, b2 = cfg.alpha0, cfg.beta0, cfg.beta0**2

    for m in range(fine_steps):
        d_w = rng.normal(0.0, sqrt_dt, size=(B, max_n))
        d_y = 2.0 * b * z * cfg.fine_dt + d_w
        for acc in accum:
            acc += d_y

        x0, y0, z0 = x.copy(), y.copy(), z.copy()
        x = x0 + (-2.0 * b2 * x0) * cfg.fine_dt - 2.0 * b * z0 * x0 * d_w
        y = y0 + (-2.0 * b2 * y0 - a * z0) * cfg.fine_dt - 2.0 * b * z0 * y0 * d_w
        z = z0 + a * y0 * cfg.fine_dt + 2.0 * b * (1.0 - z0 * z0) * d_w
        project_bloch_ball(x, y, z)

        for j, factor in enumerate(factors):
            if (m + 1) % factor == 0:
                coarse[j][:, :, coarse_index[j]] = accum[j]
                accum[j].fill(0.0)
                coarse_index[j] += 1

    estimates = np.empty((B, 3, 3, 2))
    vhats = np.full((B, 3, 3, 2, 2), np.nan)
    conds = np.full((B, 3, 3), np.nan)
    status_rows = []
    diagnostic_rows = []
    axis_size = int(round((cfg.theta_upper - cfg.theta_lower) / cfg.global_grid_spacing)) + 1

    for j, dt in enumerate(DT_VALUES):
        times, h_grid, penalty = grid_cache[float(dt)]
        for i, N in enumerate(N_VALUES):
            d_y = coarse[j][:, :int(N)]
            bars = d_y.mean(axis=1)
            values = h_grid @ bars.T - penalty[:, None]
            for r in range(B):
                starts = local_maximum_candidates(values[:, r], axis_size, alpha_grid, beta_grid, cfg)
                best_theta, best_value, best_status, best_diag = None, -np.inf, "", None
                for start in starts:
                    theta, value, status, diag = refine(start, bars[r], float(dt), times, cfg)
                    if value > best_value:
                        best_theta, best_value, best_status, best_diag = theta, value, status, diag
                estimates[r, i, j] = best_theta
                vhat, cond = sandwich_covariance(best_theta, d_y[r], float(dt), times)
                conds[r, i, j] = cond
                if vhat is not None:
                    vhats[r, i, j] = vhat
                status_rows.append((int(N), float(dt), best_status))
                diagnostic_rows.append((
                    int(N), float(dt), best_status, int(best_diag["iterations"]),
                    float(best_diag["gradient_norm"]), float(best_diag["gradient_inf_norm"]),
                    float(best_diag["objective_gain"]),
                ))
    return estimates, vhats, conds, status_rows, diagnostic_rows


def write_summary(estimates, vhats, conds, cfg: Config, results_dir: Path):
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, dt in enumerate(DT_VALUES):
        for i, N in enumerate(N_VALUES):
            alpha = estimates[:, i, j, 0]
            beta = estimates[:, i, j, 1]
            rows.append([
                N, dt, math.sqrt(N) * dt,
                alpha.mean(), alpha.std(ddof=1), beta.mean(), beta.std(ddof=1),
                math.sqrt(N) * (alpha.mean() - cfg.alpha0), math.sqrt(N) * alpha.std(ddof=1),
                math.sqrt(N) * (beta.mean() - cfg.beta0), math.sqrt(N) * beta.std(ddof=1),
                np.sum(np.isclose(alpha, cfg.theta_lower)), np.sum(np.isclose(alpha, cfg.theta_upper)),
                np.sum(np.isclose(beta, cfg.theta_lower)), np.sum(np.isclose(beta, cfg.theta_upper)),
                cfg.replicates,
            ])
    with (results_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "N", "Delta_t", "sqrtN_Delta_t", "alpha_mean", "alpha_sd",
            "beta_mean", "beta_sd", "scaled_alpha_mean", "scaled_alpha_sd",
            "scaled_beta_mean", "scaled_beta_sd", "alpha_lower_boundary_count",
            "alpha_upper_boundary_count", "beta_lower_boundary_count",
            "beta_upper_boundary_count", "replicates",
        ])
        writer.writerows(rows)

    cov_rows = []
    for j, dt in enumerate(DT_VALUES):
        for i, N in enumerate(N_VALUES):
            v = vhats[:, i, j]
            defined = np.isfinite(v[:, 0, 0])
            vd = v[defined]
            if len(vd):
                err = estimates[defined, i, j] - np.array([cfg.alpha0, cfg.beta0])
                scaled = math.sqrt(N) * err
                ta = scaled[:, 0] / np.sqrt(vd[:, 0, 0])
                tb = scaled[:, 1] / np.sqrt(vd[:, 1, 1])
                mean_v = vd.mean(axis=0)
                cov_rows.append([
                    N, dt, int(defined.sum()), int((~defined).sum()),
                    ta.mean(), ta.std(ddof=1), tb.mean(), tb.std(ddof=1),
                    mean_v[0, 0], mean_v[0, 1], mean_v[1, 1],
                    np.nanmax(conds[defined, i, j]),
                ])
            else:
                cov_rows.append([N, dt, 0, cfg.replicates] + [np.nan] * 8)
    with (results_dir / "estimated_covariance_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "N", "Delta_n", "defined", "undefined", "alpha_studentized_mean",
            "alpha_studentized_sd", "beta_studentized_mean", "beta_studentized_sd",
            "mean_Vhat_11", "mean_Vhat_12", "mean_Vhat_22", "max_condition_number_defined",
        ])
        writer.writerows(cov_rows)


def write_tables(estimates, table_dir: Path):
    """Write exactly the table layout currently included by the manuscript."""
    table_dir.mkdir(parents=True, exist_ok=True)
    row_end = " \\\\"
    for p, name in enumerate(("alpha", "beta")):
        lines = [
            r"\begin{tabular}{@{}lccc@{}}",
            r"\toprule",
            "$N$ & $\\Delta_n=0.5$ & $\\Delta_n=0.1$ & $\\Delta_n=0.01$" + row_end,
            r"\midrule",
        ]
        for i, N in enumerate(N_VALUES):
            means = " & ".join(f"${estimates[:, i, j, p].mean():.3f}$" for j in range(3))
            sds = " & ".join(f"$({estimates[:, i, j, p].std(ddof=1):.3f})$" for j in range(3))
            lines.append(f"{int(N)} & {means}" + row_end)
            suffix = " \\\\[.2em]" if i < len(N_VALUES) - 1 else row_end
            lines.append(f" & {sds}" + suffix)
        lines += [r"\bottomrule", r"\end{tabular}"]
        (table_dir / f"discrete_mesh_consistency_{name}.tex").write_text("\n".join(lines) + "\n")


def write_status_summary(status_rows, results_dir: Path):
    counts = Counter(status_rows)
    with (results_dir / "refinement_status.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "Delta_t", "status", "count"])
        for (N, dt, status), count in sorted(counts.items()):
            writer.writerow([N, dt, status, count])


def write_optimizer_diagnostics(diagnostic_rows, results_dir: Path):
    """Summarize convergence diagnostics without altering published estimates."""
    groups = defaultdict(list)
    for row in diagnostic_rows:
        groups[(row[0], row[1], row[2])].append(row)
    with (results_dir / "refinement_diagnostics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "N", "Delta_t", "status", "count", "max_iterations",
            "mean_gradient_norm", "max_gradient_norm", "max_gradient_inf_norm",
            "min_objective_gain", "mean_objective_gain",
        ])
        for key in sorted(groups):
            rows = groups[key]
            iterations = np.array([r[3] for r in rows], dtype=float)
            grad = np.array([r[4] for r in rows], dtype=float)
            grad_inf = np.array([r[5] for r in rows], dtype=float)
            gain = np.array([r[6] for r in rows], dtype=float)
            writer.writerow([
                key[0], key[1], key[2], len(rows), int(iterations.max()),
                grad.mean(), grad.max(), grad_inf.max(), gain.min(), gain.mean(),
            ])


def write_settings(cfg: Config, results_dir: Path):
    with (results_dir / "settings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "value"])
        for key, value in cfg.__dict__.items():
            writer.writerow([key, value])
        writer.writerows([
            ["fd_step", FD_STEP], ["gn_ridge", GN_RIDGE],
            ["max_step_norm", MAX_STEP_NORM], ["convergence_tol", CONVERGENCE_TOL],
            ["acceptance_tol", ACCEPTANCE_TOL],
            ["N_values", " ".join(map(str, N_VALUES))],
            ["Delta_t_values", " ".join(map(str, DT_VALUES))],
            ["rng_scheme", "SeedSequence([seed,batch_index])"],
            ["monte_carlo_batch_size", BATCH_SIZE], ["monte_carlo_batches", BATCHES],
        ])


def write_environment(results_dir: Path):
    import matplotlib
    with (results_dir / "environment.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quantity", "value"])
        writer.writerow(["python_implementation", platform.python_implementation()])
        writer.writerow(["python_version", platform.python_version()])
        writer.writerow(["numpy_version", np.__version__])
        writer.writerow(["matplotlib_version", matplotlib.__version__])
