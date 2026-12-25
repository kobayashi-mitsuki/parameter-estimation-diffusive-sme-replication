#!/usr/bin/env python3
"""Fail before reproduction if the recorded publication environment is not active."""
from __future__ import annotations

from importlib.metadata import version
import platform

EXPECTED = {
    "python_implementation": "CPython",
    "python_version": "3.13.5",
    "numpy": "2.3.5",
    "matplotlib": "3.10.8",
    "PyMuPDF": "1.26.7",
    "contourpy": "1.3.3",
    "cycler": "0.12.1",
    "fonttools": "4.64.0",
    "kiwisolver": "1.5.1",
    "packaging": "26.3",
    "pillow": "12.3.0",
    "pyparsing": "3.3.2",
    "python-dateutil": "2.9.0.post0",
    "six": "1.17.0",
}


def main() -> None:
    actual = {
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
    }
    for package in EXPECTED:
        if package not in actual:
            actual[package] = version(package)

    mismatches = [
        f"{key}: expected {EXPECTED[key]}, got {actual[key]}"
        for key in EXPECTED
        if actual[key] != EXPECTED[key]
    ]
    if mismatches:
        raise SystemExit(
            "Publication environment mismatch; no artifacts were regenerated.\n"
            + "\n".join(mismatches)
        )
    print("Publication environment matches the recorded versions.")


if __name__ == "__main__":
    main()
