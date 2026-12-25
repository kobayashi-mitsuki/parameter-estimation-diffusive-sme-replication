"""Shared numerical routines for the Section 5 qubit example."""
from __future__ import annotations
import numpy as np

def exact_z(alpha, beta, times):
    a = np.asarray(alpha, dtype=float)[..., None]
    b = np.asarray(beta, dtype=float)[..., None]
    t = np.asarray(times, dtype=float)
    gamma = b * b
    omega = np.sqrt((gamma * gamma - a * a).astype(complex))
    wt = omega * t
    small = np.abs(omega) < 1.0e-12
    sinh_over_omega = np.empty_like(wt, dtype=complex)
    np.divide(np.sinh(wt), omega, out=sinh_over_omega, where=~small)
    sinh_over_omega = np.where(small, t + 0j, sinh_over_omega)
    z = np.exp(-gamma * t) * (np.cosh(wt) + gamma * sinh_over_omega)
    return np.real(z)

def exact_h(alpha, beta, times):
    b = np.asarray(beta, dtype=float)[..., None]
    return 2.0 * b * exact_z(alpha, beta, times)

def h_and_gradient(theta, times, step=1.0e-5):
    alpha, beta = float(theta[0]), float(theta[1])
    h0 = exact_h(alpha, beta, times).reshape(-1)
    ha_p = exact_h(alpha + step, beta, times).reshape(-1)
    ha_m = exact_h(alpha - step, beta, times).reshape(-1)
    hb_p = exact_h(alpha, beta + step, times).reshape(-1)
    hb_m = exact_h(alpha, beta - step, times).reshape(-1)
    dh = np.column_stack([(ha_p-ha_m)/(2*step),(hb_p-hb_m)/(2*step)])
    return h0, dh

def contrast(theta, d_y_bar, dt, times):
    h = exact_h(float(theta[0]), float(theta[1]), times).reshape(-1)
    return float(h @ d_y_bar - 0.5 * dt * (h @ h))

def information_and_scores(theta, d_y, dt, times):
    h, dh = h_and_gradient(theta, times)
    residual = d_y - h[None,:] * dt
    scores = residual @ dh
    info = dt * (dh.T @ dh)
    return info, scores

def sandwich_covariance(theta, d_y, dt, times):
    info, scores = information_and_scores(theta, d_y, dt, times)
    if not np.all(np.isfinite(info)) or np.linalg.matrix_rank(info) < 2:
        return None, np.inf
    cond = float(np.linalg.cond(info))
    try:
        info_inv = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return None, cond
    centered = scores - scores.mean(axis=0, keepdims=True)
    sigma_hat = (centered.T @ centered) / scores.shape[0]
    v_hat = info_inv @ sigma_hat @ info_inv
    if not np.all(np.isfinite(v_hat)):
        return None, cond
    return v_hat, cond

def inverse_sqrt_spd(matrix):
    values, vectors = np.linalg.eigh(np.asarray(matrix, dtype=float))
    if np.min(values) <= 0:
        raise np.linalg.LinAlgError("matrix is not positive definite")
    return (vectors * (1/np.sqrt(values))) @ vectors.T
