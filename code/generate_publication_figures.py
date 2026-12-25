#!/usr/bin/env python3
"""Generate and finalize all Section 5 publication figures."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, "plot_diagnostics.py"], cwd=root, check=True)
    subprocess.run([sys.executable, "finalize_publication_figures.py"], cwd=root, check=True)


if __name__ == "__main__":
    main()
