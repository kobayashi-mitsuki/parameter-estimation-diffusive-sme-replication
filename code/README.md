# Numerical experiment

This directory contains the reproducible implementation of the numerical example in Section 5.

## Canonical publication design

The publication experiment uses `theta0 = (1.2, 0.7)`, `T = 5`, Euler--Maruyama data-generation step `fine_dt = 1e-3`, `N = {4,100,1000}`, `Delta_n = {0.5,0.1,0.01}`, and 1000 Monte Carlo replications. The estimator is searched over `[0,10]^2` using a global grid of spacing `0.05`, up to eight well-separated local maxima, and bounded Gauss--Newton refinement with backtracking.

After every stochastic Euler--Maruyama state update, a Bloch vector outside the unit ball is projected radially onto the unit sphere. The observation increment is evaluated from the pre-update state. The deterministic observation drift used in the contrast is evaluated from the exact averaged Bloch flow; Euler--Maruyama is used only to generate stochastic observation paths.

`publication_experiment.py` is the single source of truth for the Monte Carlo model, optimizer, tables, settings, environment record, and optimizer diagnostics. The previous independent experiment driver has been removed, so there is only one publication RNG scheme and one stochastic simulation implementation.

## Verify the figures and numerical summaries

In a fresh CPython 3.13.5 virtual environment on Ubuntu 24.04 x86-64, run these commands from the repository root.

```sh
python -m pip install --only-binary=:all: -r code/requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONHASHSEED=0 python code/verify_regeneration.py
```

This check uses a temporary directory. It copies the Python sources, `discrete_mesh_replications.npz` and `limit_covariance.csv` into it. From those inputs it rebuilds the six PDF panels, the two Table I fragments and the three numerical summaries. It compares the eight figure and table files byte for byte, checks every CSV field and inspects the plotted histogram geometry. The original PDFs, tables and summaries stay outside the temporary directory. Results can depend on fonts, native libraries and the renderer, so use the specified environment for exact reproduction.

## Repeating the full Monte Carlo calculation

Use CPython 3.13.5 with the versions in `requirements.txt`, then run from the archive root in a separate working copy:

```bash
python code/reproduce_all.py
```

The pipeline performs, in order:

1. a publication-environment preflight;
2. the 25,000-path limiting-covariance calculation at `dt = 1e-3`;
3. the paired `dt = 1e-3` versus `dt = 1e-4` covariance sensitivity check;
4. the 1000-replication Monte Carlo experiment;
5. regeneration and finalization of all six publication diagnostic figures;
6. verification that the generated archive is internally consistent and that the numerical summaries agree with the values stated in Section 5;
7. numerical and PDF-geometry verification of the generated paired histograms against the retained simulation arrays; and
8. a separate strict check that the reproduced Monte Carlo arrays match the accepted canonical publication arrays exactly.

The full pipeline is computationally intensive. Once the publication replication archive has been generated and committed, figure regeneration no longer requires repeating the Monte Carlo calculation.

The default `reproduce_all.py` run verifies the simulation arrays and plotted histogram geometry. To also check the exact bytes of the regenerated figure and table files, use

```bash
python code/reproduce_all.py --strict-publication-bytes
```

For a check of the files already on disk, run `python code/verify_publication_artifacts.py` before overwriting any output.

## Monte Carlo reproduction

Run from `code/`:

```bash
python reproduce_verified_monte_carlo.py
```

The 1000 replications are split into 20 batches of 50. Batch `k` uses `SeedSequence([20260815, k])`, so its random-number stream is determined by the batch index and does not depend on execution order. Each batch is launched in a fresh Python process with BLAS thread counts fixed to one and the 20 batch files are combined in index order.

The individual batch archives are temporary and are written under `work/verified_batches/`. After combination, the compact publication-level archive is written to

```text
results/discrete_mesh_replications.npz
```

and is intentionally tracked by Git. It contains only the quantities required to reproduce the publication tables and figures: the 1000-replication parameter estimates, covariance estimates, condition numbers, the `N` and `Delta_n` grids, and the true parameter values. Full stochastic trajectories and Brownian increments are not retained.

Because an NPZ file is a ZIP container and its file-level bytes need not be a stable scientific identifier, `results/replication_array_hashes.csv` is regenerated from each reproduction run using SHA-256 hashes of the array dtype, shape, and C-order data bytes. This manifest records the numerical identity of the archive produced by that run.

The reproduction script itself does not require exact agreement with the accepted publication arrays. It completes the requested computation and writes the resulting archive and summaries. Exact comparison with the accepted publication result is deliberately separated into the strict verification step described below.

If the 20 temporary batch archives already exist, they can be combined without rerunning any simulation:

```bash
python reproduce_verified_monte_carlo.py --combine-only
```

`results/refinement_status.csv` retains the optimizer status counts. `results/refinement_diagnostics.csv` additionally records gradient norms, iteration counts, and objective gains by `(N, Delta_n, status)`. These diagnostics do not alter the optimization rule or the publication estimates.

## Strict canonical verification

The fixed accepted publication hashes are stored in

```text
results/canonical_replication_array_hashes.csv
```

They are not rewritten by the reproduction script. To require exact equality between the current `discrete_mesh_replications.npz` arrays and those accepted hashes, run:

```bash
python verify_canonical_replication.py
```

This is intentionally a separate verification command. A hash mismatch therefore does not interrupt an ordinary reproduction run; it is reported only when exact canonical equality is explicitly checked, or at the final step of `reproduce_all.py`.

## Limiting covariance

The limiting covariance reference is generated independently from 25,000 single-trajectory paths:

```bash
python compute_limit_covariance.py
```

The reference run uses seed `20260816`, batch size 5000, and fine step `1e-3`.

The discretization sensitivity statement in the manuscript is independently reproducible with:

```bash
python check_limit_covariance_grid.py
```

This calculation uses seed `20260817` and 25,000 paired trajectories. The `dt = 1e-4` Brownian increments are generated first; each block of ten increments is aggregated to drive the corresponding `dt = 1e-3` Euler--Maruyama update. Hence the coarse and fine covariance approximations are compared pathwise under the same Brownian realizations. The summary is written to `results/limit_covariance_grid_check.csv`.

## Figures

With the tracked publication archive present, run from `code/`:

```bash
python generate_publication_figures.py
```

This reads `results/discrete_mesh_replications.npz` and `results/limit_covariance.csv`, writes all six publication PDFs to `../figures/` and refreshes `results/standardized_summary.csv`. Run this command in a working copy.

The output remains PDF so that text, axes, reference curves, the 95% reference circle, and empirical ellipses stay as resolution-independent vector graphics. For the point-heavy normal QQ plots, joint scatter plot, and joint chi-square QQ plot, the Monte Carlo marker clouds are rasterized at 300 dpi inside the PDF. Markers belonging to the same panel are grouped into a raster layer rather than emitted as thousands of separate PDF vector objects. A 300 dpi marker layer was selected after comparison with 450 and 600 dpi outputs; at normal document and print inspection scale the appearance was unchanged, while the joint-scatter file size was substantially smaller.

The finalization step can remove PDF transparency from rasterized marker layers by compositing them onto white. **The joint scatter is intentionally excluded from this conversion:** a 200 dpi comparison of the accepted September 8 scatter PDF with the opacity-converted version found white raster rectangles obscuring some underlying green reference curves and grid lines. The scatter therefore retains its original soft masks pending a visually faithful alternative; do not report it as transparency-free. The other rasterized diagnostics are still finalized. The fully opaque side-by-side histogram bars are vector graphics and require no raster opacity conversion.

Internally, `plot_diagnostics.py` performs the Matplotlib drawing, and `finalize_publication_figures.py` processes only figures for which the conversion is visually acceptable. `generate_publication_figures.py` runs both steps in sequence. Reproducing the raw joint-scatter PDF from the tracked 1000-replication archive matches the September 8 Git blob exactly under the pinned rendering environment.

Each histogram uses 18 equal bins on `[-3,3]` with two side-by-side colored bars per bin, each drawn at 0.44 of the full bin width, and a vertical display range `[0, 0.825]`. The bar centers lie 0.235 bin widths to either side of the midpoint. Both series are drawn below the axis frame. The dotted/dash-dotted Monte Carlo mean lines are drawn behind the bars, and the solid green normal reference curve and zero line in front. Each bin count is divided by the full sample size and **full bin width**, not by the visually narrowed bar width. Thus the density heights, rather than the drawn rectangles' geometric areas, are comparable with the standard normal density. Values outside the displayed interval are not discarded before normalization. PDF creation/modification timestamps are suppressed.

The histogram content can be checked independently of PDF byte identity with:

```bash
python verify_histogram_figures.py
```

This reads the tracked replication arrays, the reference covariance and the two PDF histograms. It checks all 18 bins in all nine designs, blue/orange bar placement, plotted density heights, sample means, the normal-density reference, annotation counts and painting order. No trajectories are regenerated. The check is intentionally independent of the PDF file's Git SHA; the scientific quantities are verified, while the original published bytes remain separately frozen in the manifest.

The manuscript-level numerical checks can be run separately with:

```bash
python verify_numerical_results.py
```

This verifies the internal consistency of the current replication archive and its generated hash manifest, then checks the numerical values quoted in Section 5 within the stated tolerances. It does not require bit-for-bit equality with the canonical Monte Carlo arrays.

To check byte identity of the **accepted checked-in** publication figures and tables (rather than that of arbitrary regenerated PDFs), run:

```bash
python verify_publication_artifacts.py
```

The expected Git blob hashes are stored in `results/publication_artifact_manifest.csv`. The six regenerated panels and both table fragments match these hashes in the reference environment. The joint scatter preserves its original transparency to keep the reference circles and grid lines visible.

## Environment and retained data

The verified publication environment is CPython 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8, and PyMuPDF 1.26.7. The Python version is recorded in `.python-version`, package pins are in `requirements.txt`, and `check_environment.py` prevents the full pipeline from running under a different recorded environment. Every Monte Carlo reproduction run rewrites `results/environment.csv` and `results/settings.csv` from the actual code and environment so that stale metadata cannot silently survive a rerun.

The repository deliberately retains the compact publication-level replication archive `results/discrete_mesh_replications.npz`, together with code, seeds/settings, compact summaries, optimizer diagnostics, publication tables, publication figures, and both canonical and generated hash manifests. Large trajectory-level arrays, individual Brownian increments, and temporary batch files remain untracked under `work/`.
