#!/usr/bin/env python3
"""Generate the marginal and joint diagnostics used in Section 5."""
from pathlib import Path
import argparse
from statistics import NormalDist
import csv
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numerical_model import inverse_sqrt_spd

NORMAL = NormalDist()
BLUE = 'tab:blue'
ORANGE = 'tab:orange'
GREEN = 'tab:green'
PDFMETA = {'CreationDate': None, 'ModDate': None}

# Publication display rules.
# Side-by-side histogram bars are deliberately narrower than the full bins.
# These factors affect display geometry only, not histogram density heights.
HIST_BAR_WIDTH_RATIO = 0.44
HIST_CENTER_OFFSET = 0.235
GRID_COLOR = '0.90'
INSET_GRID_COLOR = '0.92'
GRID_LW = 0.30
ANNOT_FONTSIZE = 5.0
RASTER_DPI = 300
RASTER_ZORDER = 3.5

# The two halves of Figure 2 are inserted side by side at the same width.
# Keep their 3x3 plotting boxes at exactly the same positions and physical
# sizes.  In particular, do not let tight_layout choose different margins for
# the scatter and chi-square QQ figures.
JOINT_FIGSIZE = (4.65, 4.55)
JOINT_LAYOUT = {
    'left': 0.155,
    'right': 0.985,
    'bottom': 0.135,
    'top': 0.95,
    'wspace': 0.145,
    'hspace': 0.09,
}
JOINT_XLABEL_Y = 0.045
JOINT_YLABEL_X = 0.045


def load_limit_covariance(path: Path):
    with path.open(newline='') as f:
        row = next(csv.DictReader(f))
    return np.array([
        [float(row['cov_11']), float(row['cov_12'])],
        [float(row['cov_12']), float(row['cov_22'])],
    ])


def normal_quantiles(n):
    p = (np.arange(1, n + 1) - 0.5) / n
    return np.array([NORMAL.inv_cdf(float(x)) for x in p])


def chi2_df2_quantiles(n):
    p = (np.arange(1, n + 1) - 0.5) / n
    return -2.0 * np.log1p(-p)


def marginal_arrays(estimates, vhats, N_values, theta0, V):
    z_list, t_list = [], []
    for p in range(2):
        z = np.empty(estimates.shape[:3])
        t = np.full(estimates.shape[:3], np.nan)
        for i, N in enumerate(N_values):
            scaled = math.sqrt(int(N)) * (estimates[:, i, :, p] - theta0[p])
            z[:, i] = scaled / math.sqrt(V[p, p])
            denom = np.sqrt(vhats[:, i, :, p, p])
            good = np.isfinite(denom) & (denom > 0.0)
            cell = t[:, i]
            cell[good] = scaled[good] / denom[good]
        z_list.append(z)
        t_list.append(t)
    return z_list, t_list


def joint_arrays(estimates, vhats, N_values, theta0, V):
    z = np.empty(estimates.shape[:3] + (2,))
    t = np.full(estimates.shape[:3] + (2,), np.nan)
    V_inv_sqrt = inverse_sqrt_spd(V)
    for i, N in enumerate(N_values):
        scaled = math.sqrt(int(N)) * (estimates[:, i] - theta0)
        z[:, i] = scaled @ V_inv_sqrt.T
        for r in range(estimates.shape[0]):
            for j in range(estimates.shape[2]):
                try:
                    inv = inverse_sqrt_spd(vhats[r, i, j])
                except (np.linalg.LinAlgError, ValueError):
                    continue
                t[r, i, j] = inv @ scaled[r, j]
    return z, t


def add_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(True, linewidth=GRID_LW, color=GRID_COLOR)


def save_pdf(fig, outfile):
    """Save a hybrid PDF; the finalizer removes raster-layer transparency."""
    fig.savefig(
        outfile,
        metadata=PDFMETA,
        dpi=RASTER_DPI,
        facecolor='white',
        transparent=False,
    )


def joint_figure_axes():
    """Create the common 3x3 layout used by both panels of Figure 2."""
    fig, axes = plt.subplots(
        3, 3, figsize=JOINT_FIGSIZE, sharex=True, sharey=True,
    )
    fig.subplots_adjust(**JOINT_LAYOUT)
    for ax in axes.flat:
        # The scatter panels are necessarily square because both coordinate
        # ranges are [-6, 6].  Fix the QQ plotting boxes to the same physical
        # square shape so that all row and column boundaries line up when the
        # two PDFs are placed side by side.
        ax.set_box_aspect(1.0)
    return fig, axes


def annotate_counts(ax, z, t, limit, joint=False):
    if joint:
        out_z = int(np.sum(np.any(np.abs(z) > limit, axis=1)))
        defined = np.all(np.isfinite(t), axis=1)
        out_t = int(np.sum(np.any(np.abs(t[defined]) > limit, axis=1)))
    else:
        out_z = int(np.sum(np.abs(z) > limit))
        defined = np.isfinite(t)
        out_t = int(np.sum(np.abs(t[defined]) > limit))
    undef = int(np.sum(~defined))
    # The joint scatter uses bottom-left annotations to avoid the N=4
    # upper-right insets; marginal plots retain their top-right annotations.
    x, y, va, ha = (0.03, 0.03, 'bottom', 'left') if joint else (0.97, 0.97, 'top', 'right')
    ax.text(
        x, y, f'out Z/T: {out_z}/{out_t}\nundef: {undef}',
        transform=ax.transAxes, va=va, ha=ha, fontsize=ANNOT_FONTSIZE,
        zorder=20,
    )


def histogram_density(sample, bins):
    sample = np.asarray(sample, dtype=float)
    counts, _ = np.histogram(sample, bins=bins)
    return counts / (sample.size * np.diff(bins))


def hist_figure(z, t, N_values, dt_values, outfile):
    fig, axes = plt.subplots(3, 3, figsize=(4.9, 3.45), sharex=True, sharey=True)
    x = np.linspace(-3.0, 3.0, 400)
    pdf = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    bins = np.linspace(-3.0, 3.0, 19)
    widths = np.diff(bins)
    bar_widths = HIST_BAR_WIDTH_RATIO * widths
    centers = 0.5 * (bins[:-1] + bins[1:])
    blue_centers = centers - HIST_CENTER_OFFSET * widths
    orange_centers = centers + HIST_CENTER_OFFSET * widths

    for i, N in enumerate(N_values):
        for j, dt in enumerate(dt_values):
            ax = axes[i, j]
            zz = z[:, i, j]
            raw_t = t[:, i, j]
            good = np.isfinite(raw_t)
            tt = raw_t[good]
            hz = histogram_density(zz, bins)
            ht = histogram_density(tt, bins) if tt.size else np.zeros_like(hz)

            # Both bar series sit above the means and below the frame.
            # Draw the reference curves on top of both series.
            ax.axvline(np.mean(zz), color=BLUE, linestyle=':', linewidth=0.8, zorder=1)
            if tt.size:
                ax.axvline(np.mean(tt), color=ORANGE, linestyle='-.', linewidth=0.8, zorder=1)
            ax.bar(
                blue_centers, hz, width=bar_widths, align='center',
                color=BLUE, linewidth=0.0, zorder=2,
            )
            ax.bar(
                orange_centers, ht, width=bar_widths, align='center',
                color=ORANGE, linewidth=0.0, zorder=2,
            )
            ax.plot(x, pdf, color=GREEN, linewidth=1.0, zorder=5)
            ax.axvline(0.0, color=GREEN, linestyle='-', linewidth=0.7, zorder=6)

            ax.set_xlim(-3.0, 3.0)
            ax.set_ylim(0.0, 0.825)
            ax.set_xticks([-3.0, 0.0, 3.0])
            ax.set_yticks([0.0, 0.25, 0.50, 0.75])
            add_grid(ax)
            annotate_counts(ax, zz, raw_t, 3.0)
            ax.tick_params(labelsize=6.0, length=2.0, pad=1.2)
            if i == 0:
                ax.set_title(rf'$\Delta_n={dt:g}$', fontsize=7.0)
            if j == 0:
                ax.set_ylabel(rf'$N={int(N)}$', fontsize=7.0)

    axes[-1, 1].set_xlabel('Std. error', fontsize=6.5, labelpad=1.0)
    fig.tight_layout(pad=0.32, w_pad=0.28, h_pad=0.28)
    save_pdf(fig, outfile)
    plt.close(fig)


def qq_figure(z, t, N_values, dt_values, outfile, sample_limit):
    fig, axes = plt.subplots(3, 3, figsize=(4.9, 3.45), sharex=True, sharey=True)
    y_lim = (-sample_limit, sample_limit)
    y_ticks = [-5.0, 0.0, 5.0] if sample_limit > 3.0 else [-2.5, 0.0, 2.5]

    for i, N in enumerate(N_values):
        for j, dt in enumerate(dt_values):
            ax = axes[i, j]
            ax.set_rasterization_zorder(RASTER_ZORDER)
            raw_z = z[:, i, j]
            zz = np.sort(raw_z)
            raw_t = t[:, i, j]
            tt = np.sort(raw_t[np.isfinite(raw_t)])

            if len(tt):
                ax.plot(
                    normal_quantiles(len(tt)), tt, 'o',
                    color=ORANGE, markersize=1.95, fillstyle='none',
                    markeredgewidth=0.55, zorder=2,
                )
            ax.plot(
                normal_quantiles(len(zz)), zz, '+',
                color=BLUE, markersize=2.10, markeredgewidth=0.60, zorder=3,
            )
            ax.plot([-3, 3], [-3, 3], color=GREEN, linestyle='-', linewidth=0.7, zorder=4)

            ax.set_xlim(-3.0, 3.0)
            ax.set_ylim(*y_lim)
            ax.set_xticks([-2.5, 0.0, 2.5])
            ax.set_yticks(y_ticks)
            add_grid(ax)
            out_z = int(np.sum(np.abs(raw_z) > sample_limit))
            defined = np.isfinite(raw_t)
            out_t = int(np.sum(np.abs(raw_t[defined]) > sample_limit))
            undef = int(np.sum(~defined))
            ax.text(
                0.97, 0.035, f'out Z/T: {out_z}/{out_t}\nundef: {undef}',
                transform=ax.transAxes, va='bottom', ha='right',
                fontsize=ANNOT_FONTSIZE, zorder=20,
            )
            ax.tick_params(labelsize=6.0, length=2.0, pad=1.2)
            if i == 0:
                ax.set_title(rf'$\Delta_n={dt:g}$', fontsize=7.0)
            if j == 0:
                ax.set_ylabel(rf'$N={int(N)}$', fontsize=7.0)

    axes[-1, 1].set_xlabel('Normal q.', fontsize=6.5, labelpad=1.0)
    fig.tight_layout(pad=0.32, w_pad=0.28, h_pad=0.28)
    save_pdf(fig, outfile)
    plt.close(fig)


def sample_covariance_2d(sample):
    """Return the unbiased 2D covariance with a fixed reduction order."""
    sample = np.asarray(sample, dtype=float)
    if sample.ndim != 2 or sample.shape[1] != 2 or sample.shape[0] < 2:
        raise ValueError('sample must have shape (n, 2) with n >= 2')
    mean = sample.mean(axis=0)
    x0 = sample[:, 0] - mean[0]
    x1 = sample[:, 1] - mean[1]
    scale = 1.0 / (sample.shape[0] - 1)
    c00 = float(np.sum(x0 * x0)) * scale
    c01 = float(np.sum(x0 * x1)) * scale
    c11 = float(np.sum(x1 * x1)) * scale
    return mean, np.array([[c00, c01], [c01, c11]], dtype=float)


def symmetric_sqrt_2x2(cov):
    """Return the unique symmetric PSD square root of a 2x2 PSD matrix."""
    cov = np.asarray(cov, dtype=float)
    a = float(cov[0, 0])
    b = 0.5 * float(cov[0, 1] + cov[1, 0])
    d = float(cov[1, 1])
    det = max(a * d - b * b, 0.0)
    s = math.sqrt(det)
    denom_sq = max(a + d + 2.0 * s, 0.0)
    if denom_sq <= 1.0e-30:
        return np.zeros((2, 2), dtype=float)
    denom = math.sqrt(denom_sq)
    return np.array([[a + s, b], [b, d + s]], dtype=float) / denom


def ellipse_points(mean, cov, level=0.95, n=180):
    radius = math.sqrt(-2.0 * math.log(1.0 - level))
    angles = np.linspace(0.0, 2.0 * math.pi, n)
    circle = np.vstack([np.cos(angles), np.sin(angles)])
    transform = radius * symmetric_sqrt_2x2(cov)
    return np.asarray(mean, dtype=float)[:, None] + transform @ circle


def joint_scatter(z, t, N_values, dt_values, outfile):
    fig, axes = joint_figure_axes()
    angles = np.linspace(0.0, 2.0 * math.pi, 180)
    r95 = math.sqrt(-2.0 * math.log(0.05))

    for i, N in enumerate(N_values):
        for j, dt in enumerate(dt_values):
            ax = axes[i, j]
            ax.set_rasterization_zorder(RASTER_ZORDER)
            zz = z[:, i, j]
            tt = t[:, i, j]
            good = np.all(np.isfinite(tt), axis=1)

            if np.any(good):
                ax.plot(
                    tt[good, 0], tt[good, 1], 'o', color=ORANGE,
                    markersize=1.20, fillstyle='none', markeredgewidth=0.40,
                    zorder=2,
                )
            ax.plot(
                zz[:, 0], zz[:, 1], '+', color=BLUE,
                markersize=1.30, markeredgewidth=0.42, zorder=3,
            )
            ax.plot(
                r95 * np.cos(angles), r95 * np.sin(angles),
                color=GREEN, linestyle='-', linewidth=0.8, zorder=4,
            )

            if np.any(good) and np.sum(good) > 2:
                mean_t, cov_t = sample_covariance_2d(tt[good])
                ep = ellipse_points(mean_t, cov_t)
                ax.plot(ep[0], ep[1], color=ORANGE, linestyle='-.', linewidth=0.72, zorder=4)
            if len(zz) > 2:
                mean_z, cov_z = sample_covariance_2d(zz)
                ep = ellipse_points(mean_z, cov_z)
                ax.plot(ep[0], ep[1], color=BLUE, linestyle=':', linewidth=0.72, zorder=5)

            ax.set_xlim(-6.0, 6.0)
            ax.set_ylim(-6.0, 6.0)
            ax.set_xticks([-5.0, 0.0, 5.0])
            ax.set_yticks([-5.0, 0.0, 5.0])
            ax.set_aspect('equal', adjustable='box')
            add_grid(ax)
            annotate_counts(ax, zz, tt, 6.0, joint=True)
            ax.tick_params(labelsize=6.0, length=2.0, pad=1.2)

            if int(N) == 4:
                inset = ax.inset_axes([0.54, 0.54, 0.42, 0.42])
                inset.set_rasterization_zorder(RASTER_ZORDER)
                if np.any(good):
                    inset.plot(
                        tt[good, 0], tt[good, 1], 'o', color=ORANGE,
                        markersize=0.65, fillstyle='none', markeredgewidth=0.30,
                        zorder=2,
                    )
                inset.plot(
                    zz[:, 0], zz[:, 1], '+', color=BLUE,
                    markersize=0.70, markeredgewidth=0.30, zorder=3,
                )
                inset.plot(
                    r95 * np.cos(angles), r95 * np.sin(angles),
                    color=GREEN, linestyle='-', linewidth=0.5, zorder=4,
                )
                if np.any(good) and np.sum(good) > 2:
                    ep_t = ellipse_points(mean_t, cov_t)
                    inset.plot(ep_t[0], ep_t[1], color=ORANGE, linestyle='-.', linewidth=0.45, zorder=4)
                if len(zz) > 2:
                    ep_z = ellipse_points(mean_z, cov_z)
                    inset.plot(ep_z[0], ep_z[1], color=BLUE, linestyle=':', linewidth=0.45, zorder=5)
                inset.set_xlim(-20.0, 20.0)
                inset.set_ylim(-20.0, 20.0)
                inset.set_xticks([-20, 0, 20])
                inset.set_yticks([-20, 0, 20])
                inset.set_aspect('equal', adjustable='box')
                inset.set_axisbelow(True)
                inset.grid(True, linewidth=0.25, color=INSET_GRID_COLOR)
                inset.tick_params(labelsize=4, pad=0.6, length=1.5)

            if i == 0:
                ax.set_title(rf'$\Delta_n={dt:g}$', fontsize=7.0)
            if j == 0:
                ax.set_ylabel(rf'$N={int(N)}$', fontsize=7.0, labelpad=2.0)

    fig.supxlabel(r'First component of $Z_{N,n}$ and $T_{N,n}$', fontsize=6.5, y=JOINT_XLABEL_Y)
    fig.supylabel(r'Second component of $Z_{N,n}$ and $T_{N,n}$', fontsize=6.5, x=JOINT_YLABEL_X)
    save_pdf(fig, outfile)
    plt.close(fig)


def joint_qq(z, t, N_values, dt_values, outfile):
    fig, axes = joint_figure_axes()
    x_limit = 15.0
    y_limit = 40.0

    for i, N in enumerate(N_values):
        for j, dt in enumerate(dt_values):
            ax = axes[i, j]
            ax.set_rasterization_zorder(RASTER_ZORDER)
            dz = np.sort(np.sum(z[:, i, j] ** 2, axis=1))
            raw_t = t[:, i, j]
            good = np.all(np.isfinite(raw_t), axis=1)
            dt2 = np.sort(np.sum(raw_t[good] ** 2, axis=1))

            if len(dt2):
                ax.plot(
                    chi2_df2_quantiles(len(dt2)), dt2, 'o', color=ORANGE,
                    markersize=1.95, fillstyle='none', markeredgewidth=0.55,
                    zorder=2,
                )
            ax.plot(
                chi2_df2_quantiles(len(dz)), dz, '+', color=BLUE,
                markersize=2.10, markeredgewidth=0.60, zorder=3,
            )
            ax.plot([0.0, x_limit], [0.0, x_limit], color=GREEN, linestyle='-', linewidth=0.7, zorder=4)

            ax.set_xlim(0.0, x_limit)
            ax.set_ylim(0.0, y_limit)
            ax.set_xticks([0.0, 5.0, 10.0, 15.0])
            ax.set_yticks([0.0, 10.0, 20.0, 30.0, 40.0])
            add_grid(ax)

            undef = int(np.sum(~good))
            out_z = int(np.sum(dz > y_limit))
            out_t = int(np.sum(dt2 > y_limit))
            ax.text(
                0.97, 0.97, f'out Z/T: {out_z}/{out_t}\nundef: {undef}',
                transform=ax.transAxes, va='top', ha='right',
                fontsize=ANNOT_FONTSIZE, zorder=20,
            )
            ax.tick_params(labelsize=6.0, length=2.0, pad=1.2)
            if i == 0:
                ax.set_title(rf'$\Delta_n={dt:g}$', fontsize=7.0)
            if j == 0:
                ax.set_ylabel(rf'$N={int(N)}$', fontsize=7.0, labelpad=2.0)

    fig.supxlabel(r'Theoretical $\chi^2_2$ quantiles', fontsize=6.5, y=JOINT_XLABEL_Y)
    fig.supylabel(r'Empirical quantiles of $D^2_{N,n}(Z)$ and $D^2_{N,n}(T)$', fontsize=6.5, x=JOINT_YLABEL_X)
    save_pdf(fig, outfile)
    plt.close(fig)


def write_standardized_summary(z_list, N_values, dt_values, results_dir):
    rows = []
    for i, N in enumerate(N_values):
        for j, dt in enumerate(dt_values):
            rows.append([
                N, dt, math.sqrt(int(N)) * float(dt),
                np.mean(z_list[0][:, i, j]), np.std(z_list[0][:, i, j], ddof=1),
                np.mean(z_list[1][:, i, j]), np.std(z_list[1][:, i, j], ddof=1),
            ])
    with (results_dir / 'standardized_summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'N', 'Delta_t', 'sqrtN_Delta_t', 'alpha_standardized_mean',
            'alpha_standardized_sd', 'beta_standardized_mean', 'beta_standardized_sd',
        ])
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/discrete_mesh_replications.npz'))
    parser.add_argument('--limit-covariance', type=Path, default=Path('results/limit_covariance.csv'))
    parser.add_argument('--figures-dir', type=Path, default=Path('../figures'))
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    return parser.parse_args()


def main():
    args = parse_args()
    data = np.load(args.input)
    V = load_limit_covariance(args.limit_covariance)
    N_values = data['N_values']
    dt_values = data['Delta_t_values']
    theta0 = np.array([float(data['alpha0']), float(data['beta0'])])

    z_marginal, t_marginal = marginal_arrays(data['estimates'], data['vhats'], N_values, theta0, V)
    z_joint, t_joint = joint_arrays(data['estimates'], data['vhats'], N_values, theta0, V)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    hist_figure(z_marginal[0], t_marginal[0], N_values, dt_values, args.figures_dir / 'discrete_mesh_hist_alpha.pdf')
    hist_figure(z_marginal[1], t_marginal[1], N_values, dt_values, args.figures_dir / 'discrete_mesh_hist_beta.pdf')
    qq_figure(z_marginal[0], t_marginal[0], N_values, dt_values, args.figures_dir / 'discrete_mesh_qq_alpha.pdf', sample_limit=6.0)
    qq_figure(z_marginal[1], t_marginal[1], N_values, dt_values, args.figures_dir / 'discrete_mesh_qq_beta.pdf', sample_limit=3.0)
    joint_scatter(z_joint, t_joint, N_values, dt_values, args.figures_dir / 'discrete_mesh_scatter_joint.pdf')
    joint_qq(z_joint, t_joint, N_values, dt_values, args.figures_dir / 'discrete_mesh_qq_chi2_joint.pdf')
    write_standardized_summary(z_marginal, N_values, dt_values, args.results_dir)


if __name__ == '__main__':
    main()
