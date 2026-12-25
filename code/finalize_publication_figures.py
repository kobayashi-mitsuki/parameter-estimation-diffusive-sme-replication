#!/usr/bin/env python3
"""Remove PDF transparency from rasterized publication marker layers."""
from __future__ import annotations

import argparse
from pathlib import Path

from pdf_opaque_raster import make_raster_layers_opaque

# The joint scatter is deliberately excluded: precompositing its raster
# layers onto white conceals underlying vector reference curves and grids.
# Keep its accepted transparent PDF until a visually equivalent flattening
# method has been independently validated.
UNFINALIZED_FIGURE_NAMES = ("discrete_mesh_scatter_joint.pdf",)

FIGURE_NAMES = (
    "discrete_mesh_hist_alpha.pdf",
    "discrete_mesh_hist_beta.pdf",
    "discrete_mesh_qq_alpha.pdf",
    "discrete_mesh_qq_beta.pdf",
    "discrete_mesh_qq_chi2_joint.pdf",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, default=Path("../figures"))
    args = parser.parse_args()

    for name in UNFINALIZED_FIGURE_NAMES:
        if not (args.figures_dir / name).exists():
            raise FileNotFoundError(args.figures_dir / name)
        print(f"SKIP opacity conversion (preserve appearance): {name}")

    for name in FIGURE_NAMES:
        path = args.figures_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        make_raster_layers_opaque(path)


if __name__ == "__main__":
    main()
