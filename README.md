# Parameter Estimation for Diffusive Stochastic Master Equations in Continuously Observed Quantum Systems

## Numerical data and code for Section V

[![Zenodo DOI for v1.0.0](https://zenodo.org/badge/DOI/10.5281/zenodo.25623149.svg)](https://doi.org/10.5281/zenodo.25623149)

Mitsuki Kobayashi and Shohei Nakajima · [arXiv:2609.10291](https://arxiv.org/abs/2609.10291)

This archive contains the simulation code, the retained estimates and covariance matrices, the reference covariance and grid check, the plotting scripts, and the six PDF panels and two table fragments used in the paper. It contains simulated data only. The experiment uses a known initial state and independent trajectories on a fixed time interval. The three sample sizes are nested within each replication, and the three sampling grids use the same fine paths.

## Citation

Mitsuki Kobayashi and Shohei Nakajima (2026). *Code and data for Parameter Estimation for Diffusive Stochastic Master Equations in Continuously Observed Quantum Systems* (v1.0.0). Zenodo. [https://doi.org/10.5281/zenodo.25623149](https://doi.org/10.5281/zenodo.25623149)

Please cite the specific release you used together with the [paper](https://arxiv.org/abs/2609.10291). The file [CITATION.cff](CITATION.cff) gives the authors and title for this software and its data.

## Reproduce the figures and tables

Use a fresh CPython 3.13.5 environment on Ubuntu 24.04 (x86-64) at the repository root.

```sh
python -m pip install --only-binary=:all: -r code/requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONHASHSEED=0 python code/verify_regeneration.py
```

The verifier starts from the archived replication arrays and the reference covariance CSV. It regenerates the six panels of Figures 1 and 2 and the two TeX fragments of Table I in a temporary directory and compares their bytes with the paper files. It also compares every field in three reconstructed CSV summaries. The full Monte Carlo simulation is a separate, longer calculation described in [code/README.md](code/README.md).

## Check the archived results

Extract the archive and run the following commands at its root. The first command uses the Python standard library. The next three also use NumPy, version 2.3.5 in the reference environment. These checks never overwrite the archived results.

```sh
python code/verify_publication_artifacts.py
python code/verify_canonical_replication.py
python code/verify_numerical_results.py
python code/verify_archived_summaries.py
```

To check the histogram PDF geometry using the original rendering environment, run `python code/verify_histogram_figures.py`. For a fresh simulation or to overwrite the figure files, work on a **separate copy**. Instructions, package versions and random seeds are in [code/README.md](code/README.md). The simulation and plotting programs write to the output directories. A new simulation can differ in floating-point details across platforms. The strict array check compares the resulting array hashes with the reference hashes.

## Contents

- `code/results/discrete_mesh_replications.npz` stores estimates, sandwich matrices, condition numbers, the parameter values and both grids. The first three indices are replication, sample size and sampling interval. Parameter order is alpha, beta. Rows with an undefined covariance matrix contain NaNs in that matrix.
- `code/results/summary.csv` and `estimated_covariance_summary.csv` provide the values for Tables I and II. For Table II, take the means in the three `mean_Vhat` columns for each design and the reference entries in `limit_covariance.csv`, rounded to four decimals. The means use replications with a defined covariance. `standardized_summary.csv` uses the reference matrix from `limit_covariance.csv`.
- `code/results/refinement_status.csv` and `refinement_diagnostics.csv` describe the selected optimization runs. The maximum is approximated numerically with up to 40 iterations per initial point. The selected candidates are retained even when the iteration cap is reached. Boundary points receive a separate status. Each group of status counts totals 1,000.
- `code/results/settings.csv` and `environment.csv` record simulation parameters and software. The original full trajectories and Brownian increments are regenerated from seeds and are absent from this compact archive.
- `figures/` contains the panels of Figures 1 and 2. `tables/` contains both components of Table I. The verifier checks the raw files against their recorded hashes.

## Provenance

The replication arrays and the five associated CSV files (settings, estimation summary, covariance summary, standardized summary and optimization status) come from the same 2 September 2026 calculation. The three numerical summaries can be reconstructed directly from the archived arrays. The optimization counts are checked against the accompanying aggregate diagnostics. Changing the density display or the PDF metadata does not change the numerical estimates.

## Sensitivity to the optimization cap for N = 4

The supplementary file `code/results/continuation_n4.csv` records the continuation check described in Sec. V. For each of the three observation grids, each of the 1,000 selected, archived estimates was used as the starting point for a further refinement with up to 160 iterations. The observations were regenerated from the same seeds and batch layout. Only the first four paths were propagated, after drawing the complete arrays of Brownian increments to preserve the original random stream. No alternative starting points were compared again. All main figures and tables continue to use the original estimates.

Indices for replication and grid start at zero. The columns alpha and beta contain the archived coordinates, new_alpha and new_beta the new coordinates, new_status the termination category and iterations the number of extra iterations. The gain column is the change in contrast. The covariance check compares the recalculated covariance at the archived coordinates with its stored value, using the largest absolute entry of the difference divided by the larger of one and the maximum absolute stored entry. This diagnostic is NaN when the covariance is undefined.

To repeat the check run `python code/check_continuation_n4.py` from the root in a working copy. Five worker processes are used. This creates `continuation_n4_recomputed.csv` in the working directory and stops if the file already exists. The original continuation check used Python 3.12.16 and NumPy 2.3.5. Numerical details and stopping categories may vary with the environment. Compare the printed means and sample standard deviations with Table I at three decimal places.

## Numerical implementation

The authors specified the trajectory simulation and estimation procedures. They used ChatGPT (OpenAI, 5.6 Sol, 6.2 Sol and 6.3 Astra) to refine the design and help write and check the numerical code. The simulation programs use seeded pseudorandom draws.

## Licenses

Copyright © 2026 Mitsuki Kobayashi and Shohei Nakajima.

- The original software and workflow files are distributed under the [MIT License](LICENSE).
- The data in [code/results](code/results/), [figures](figures/), [tables](tables/) and documentation are licensed under [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt). Please credit both authors, link to the [license](https://creativecommons.org/licenses/by/4.0/) and identify any changes.
- Third-party packages retain their own licenses. They are installed separately.
