"""Regenerate the published figures and tables in isolation and compare every byte."""
from pathlib import Path
import csv
import hashlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def run(code, script):
    subprocess.run([sys.executable, str(code / script)], cwd=code, check=True)


def main():
    code = Path(__file__).resolve().parent
    root = code.parent
    for script in ("check_environment.py", "verify_canonical_replication.py",
                   "verify_numerical_results.py", "verify_archived_summaries.py",
                   "verify_publication_artifacts.py"):
        run(code, script)
    differences = []
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        work = target / "code"
        data = work / "results"
        data.mkdir(parents=True)
        for source in code.glob("*.py"):
            shutil.copyfile(source, work / source.name)
        for name in ("discrete_mesh_replications.npz", "limit_covariance.csv"):
            shutil.copyfile(code / "results" / name, data / name)
        # No original figure, table or summary is copied to the working area.
        run(work, "generate_publication_figures.py")
        sys.path.insert(0, str(work))
        from publication_experiment import Config, write_summary, write_tables
        with np.load(data / "discrete_mesh_replications.npz", allow_pickle=False) as archive:
            write_tables(archive["estimates"], target / "tables")
            write_summary(archive["estimates"], archive["vhats"],
                          archive["condition_numbers"], Config(), data)
        with (code / "results/publication_artifact_manifest.csv").open(newline="") as f:
            names = [Path(row["path"]).relative_to("..") for row in csv.DictReader(f)]
        files = sorted(p.relative_to(target) for sub in ("figures", "tables")
                       for p in (target / sub).iterdir() if p.is_file())
        if sorted(names) != files or len(files) != 8:
            raise RuntimeError("Unexpected number or names of regenerated outputs")
        for path in files:
            original = (root / path).read_bytes()
            generated = (target / path).read_bytes()
            print(path, hashlib.sha256(generated).hexdigest(), "IDENTICAL" if original == generated else "DIFFERENT", flush=True)
            if original != generated:
                differences.append(str(path))
                if path.suffix == ".pdf":
                    import fitz
                    for dpi in (150, 300, 600):
                        with fitz.open(root / path) as old, fitz.open(target / path) as new:
                            lhs, rhs = [p[0].get_pixmap(dpi=dpi) for p in (old, new)]
                            if (lhs.width, lhs.height) != (rhs.width, rhs.height):
                                print("Different image dimensions", flush=True)
                                break
                            changed = (np.frombuffer(lhs.samples, np.uint8) !=
                                       np.frombuffer(rhs.samples, np.uint8)).reshape(-1, 3).any(axis=1)
                            print(dpi, "dpi: changed pixels", int(changed.sum()), flush=True)
        for name in ("summary.csv", "estimated_covariance_summary.csv", "standardized_summary.csv"):
            with (data / name).open(newline="") as g, (code / "results" / name).open(newline="") as f:
                if list(csv.reader(g)) != list(csv.reader(f)):
                    differences.append(name)
                else:
                    print("All fields identical in", name)
        run(work, "verify_histogram_figures.py")
        if differences:
            raise RuntimeError("Regeneration mismatch: " + ", ".join(differences))
    print("PASS: all six PDFs and both TeX tables are byte-for-byte identical.")


if __name__ == "__main__":
    main()
