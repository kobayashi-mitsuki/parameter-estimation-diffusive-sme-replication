#!/usr/bin/env python3
"""Check PDF histogram geometry and density heights against publication arrays.

Unlike verify_publication_artifacts.py, this checks numerical/visual content
rather than requiring identical PDF serialization. It runs without simulation.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import fitz
import numpy as np

PARAMETERS = (("alpha", 0, 1.2), ("beta", 1, 0.7))
COLORS = {
    "blue": (0.1215686, 0.4666667, 0.7058824),
    "orange": (1.0, 0.4980392, 0.0549020),
    "green": (0.1725490, 0.6274510, 0.1725490),
}
BINS = np.linspace(-3.0, 3.0, 19)
YMAX = 0.825
BAR_WIDTH_RATIO = 0.44
BAR_OFFSETS = (0.045, 0.515)


def same_color(color, reference) -> bool:
    return color is not None and max(abs(a - b) for a, b in zip(color, reference)) < 0.003


def assert_close(actual: float, expected: float, tol: float, message: str) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        raise AssertionError(
            f"{message}: observed {actual}, expected {expected}, tolerance {tol}"
        )


def verify_histogram(name: str, component: int, theta0: float,
                     data, reference_variance: float, figures: Path) -> None:
    path = figures / f"discrete_mesh_hist_{name}.pdf"
    with fitz.open(path) as doc:
        if len(doc) != 1:
            raise AssertionError(f"{path.name}: expected one PDF page")
        page = doc[0]
        drawings = page.get_drawings()
        panels = [
            item["rect"] for item in drawings
            if same_color(item["fill"], (1.0, 1.0, 1.0))
            and item["rect"].width < 0.8 * page.rect.width
        ]
        bars = {
            key: [item for item in drawings if same_color(item["fill"], value)]
            for key, value in (("blue", COLORS["blue"]), ("orange", COLORS["orange"]))
        }
        mean_lines = {
            key: [
                item for item in drawings if item["type"] == "s"
                and same_color(item["color"], value) and item["dashes"] != "[] 0"
            ]
            for key, value in (("blue", COLORS["blue"]), ("orange", COLORS["orange"]))
        }
        green = [
            item for item in drawings if item["type"] == "s"
            and same_color(item["color"], COLORS["green"])
        ]
        if (
            len(panels) != 9 or len(green) != 18
            or any(len(bars[key]) != 162 or len(mean_lines[key]) != 9
                   for key in ("blue", "orange"))
        ):
            raise AssertionError(f"{path.name}: incorrect panel, bar or reference count")

        text = page.get_text()
        worst_height = 0.0
        worst_geometry = 0.0
        for i, N in enumerate(data["N_values"]):
            for j, dt in enumerate(data["Delta_t_values"]):
                k = 3*i + j
                region = panels[k]
                centered = math.sqrt(int(N)) * (
                    data["estimates"][:, i, j, component] - theta0
                )
                z = centered / math.sqrt(reference_variance)
                denominator = np.sqrt(data["vhats"][:, i, j, component, component])
                defined = np.isfinite(denominator) & (denominator > 0)
                t = centered[defined] / denominator[defined]
                if not len(t):
                    raise AssertionError(f"{name}: no defined Studentized samples")
                histograms = [
                    np.histogram(sample, bins=BINS)[0] /
                    (len(sample) * np.diff(BINS))
                    for sample in (z, t)
                ]
                if any(float(np.max(histogram)) > YMAX for histogram in histograms):
                    raise AssertionError(f"{name}, N={N}, dt={dt}: clipped bar")

                for key, densities, offset, sample in (
                    ("blue", histograms[0], BAR_OFFSETS[0], z),
                    ("orange", histograms[1], BAR_OFFSETS[1], t),
                ):
                    line = mean_lines[key][k]
                    for ell in range(18):
                        element = bars[key][18*k + ell]
                        box = element["rect"]
                        drawn = (region.y1 - box.y0) * YMAX / region.height
                        worst_height = max(worst_height, abs(drawn - densities[ell]))
                        assert_close(drawn, float(densities[ell]), 2e-5,
                                     f"{name}, panel {k}, bin {ell} height")
                        expected_x = region.x0 + (ell + offset) * region.width/18
                        expected_width = BAR_WIDTH_RATIO * region.width/18
                        for actual, expected, label in (
                            (box.x0, expected_x, "x"),
                            (box.width, expected_width, "width"),
                        ):
                            worst_geometry = max(worst_geometry, abs(actual-expected))
                            assert_close(actual, expected, .02,
                                         f"{name}, panel {k}, bin {ell} {label}")
                        if line["seqno"] >= element["seqno"]:
                            raise AssertionError(f"{name}, panel {k}: mean above bars")
                    mean_x = region.x0 + (float(np.mean(sample)) + 3)*region.width/6
                    assert_close(line["rect"].x0, mean_x, .02,
                                 f"{name}, panel {k}: mean location")

                if not (bars["blue"][18*k]["seqno"] <
                        bars["orange"][18*k]["seqno"] < green[2*k]["seqno"]):
                    raise AssertionError(f"{name}, panel {k}: drawing order")
                normal_peak_y = region.y1 - (
                    1/math.sqrt(2*math.pi) * region.height / YMAX
                )
                assert_close(green[2*k]["rect"].y0, normal_peak_y, .02,
                             f"{name}, panel {k}: normal-density peak")
                assert_close(green[2*k+1]["rect"].x0,
                             region.x0 + region.width/2, .02,
                             f"{name}, panel {k}: zero reference")
                out_z = int(np.sum((z < -3) | (z > 3)))
                out_t = int(np.sum((t < -3) | (t > 3)))
                undefined = len(z) - len(t)
                for label in (f"out Z/T: {out_z}/{out_t}",
                              f"undef: {undefined}"):
                    if label not in text:
                        raise AssertionError(f"{name}, panel {k}: missing {label}")
        print(f"OK {path.name}: 9 panels x 18 bins; "
              f"maximum density discrepancy {worst_height:.3g}, "
              f"geometry discrepancy {worst_geometry:.3g} pt")


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=root / "results/discrete_mesh_replications.npz")
    parser.add_argument("--limit-covariance", type=Path,
                        default=root / "results/limit_covariance.csv")
    parser.add_argument("--figures-dir", type=Path, default=root.parent / "figures")
    args = parser.parse_args()
    with args.limit_covariance.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    if len(records) != 1:
        raise ValueError("Expected one covariance row")
    values = {key: float(records[0][key]) for key in ("cov_11", "cov_22")}
    if any(not math.isfinite(x) or x <= 0 for x in values.values()):
        raise ValueError("Expected finite positive variances")
    data = np.load(args.input)
    if data["estimates"].shape != (1000, 3, 3, 2):
        raise AssertionError("unexpected publication replication array shape")
    for name, component, theta0 in PARAMETERS:
        reference_variance = values[("cov_11", "cov_22")[component]]
        verify_histogram(name, component, theta0, data,
                         reference_variance, args.figures_dir)
    print("All histogram densities, mean lines, reference curves, "
          "annotations and bar placements match the retained numerical data.")


if __name__ == "__main__":
    main()
