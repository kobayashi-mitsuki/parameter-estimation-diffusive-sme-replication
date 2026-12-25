"""Check numerical summaries against retained arrays and optimization counts."""
from pathlib import Path
import csv
import math
import tempfile

import numpy as np
import publication_experiment as exp


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    results = Path(__file__).resolve().parent / "results"
    cfg = exp.Config()
    with np.load(results / "discrete_mesh_replications.npz", allow_pickle=False) as data:
        for name, ref in (("N_values", exp.N_VALUES), ("Delta_t_values", exp.DT_VALUES),
                          ("alpha0", cfg.alpha0), ("beta0", cfg.beta0)):
            np.testing.assert_array_equal(data[name], ref)
        est = data["estimates"]
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            exp.write_summary(est, data["vhats"], data["condition_numbers"], cfg, dest)
            exp.write_settings(cfg, dest)
            for name in ("summary.csv", "estimated_covariance_summary.csv"):
                recorded, computed = rows(results / name), rows(dest / name)
                if len(recorded) != 9 or len(computed) != 9:
                    raise AssertionError(name)
                for a, b in zip(recorded, computed):
                    if a.keys() != b.keys():
                        raise AssertionError(name)
                    for key in b:
                        np.testing.assert_allclose(float(a[key]), float(b[key]),
                                                   rtol=1e-12, atol=1e-13, err_msg=name+"/"+key)
            if rows(results / "settings.csv") != rows(dest / "settings.csv"):
                raise AssertionError("settings.csv")
    cov = rows(results / "limit_covariance.csv")[0]
    sd = np.sqrt([float(cov["cov_11"]), float(cov["cov_22"])])
    standardized = rows(results / "standardized_summary.csv")
    if len(standardized) != 9:
        raise AssertionError("standardized_summary.csv")
    for i, N in enumerate(exp.N_VALUES):
        for j, dt in enumerate(exp.DT_VALUES):
            a = standardized[3*i + j]
            z = math.sqrt(int(N)) * (est[:, i, j] - [cfg.alpha0, cfg.beta0]) / sd
            expected = (N, dt, math.sqrt(int(N))*dt, z[:, 0].mean(), z[:, 0].std(ddof=1),
                        z[:, 1].mean(), z[:, 1].std(ddof=1))
            np.testing.assert_allclose(list(map(float, a.values())), expected,
                                       rtol=1e-12, atol=1e-13)
    def counts(name):
        entries = rows(results / name)
        groups = {(int(r["N"]), float(r["Delta_t"]), r["status"]): int(r["count"])
                  for r in entries}
        if len(groups) != len(entries):
            raise AssertionError("duplicate status in " + name)
        return groups
    status = counts("refinement_status.csv")
    if status != counts("refinement_diagnostics.csv"):
        raise AssertionError("Optimization status counts disagree")
    for N in exp.N_VALUES:
        for dt in exp.DT_VALUES:
            if sum(n for (i, j, _), n in status.items() if (i, j) == (N, dt)) != cfg.replicates:
                raise AssertionError((N, dt))
    print("All nine designs agree with the stored arrays, settings and optimization counts.")


if __name__ == "__main__":
    main()
