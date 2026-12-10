"""Band-gap evaluation: ALIGNN (mp_gappbe_alignn) on generated or relaxed structures.

    python tools/comparison/eval_bandgap.py --structures-path ARM/mg_relaxed.extxyz \
        --target-bg 2.4 --tol 0.1 --output ARM/band_gap_metrics_relaxed.json

A thin wrapper over eval_property.py, which also holds `load_structures`.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import ase.io
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor



def load_structures(path: Path) -> list[Structure]:
    """Structures from an .extxyz file, or from ARM/generated_crystals.extxyz."""
    path = Path(path)
    if path.is_dir():
        path = path / "generated_crystals.extxyz"
    if path.suffix not in (".xyz", ".extxyz"):
        raise ValueError(f"Unsupported file format: {path.suffix}")
    return [AseAtomsAdaptor.get_structure(a) for a in ase.io.read(str(path), ":")]


def main() -> None:
    ap = argparse.ArgumentParser(description="Band gap evaluation")
    ap.add_argument("--structures-path", required=True)
    ap.add_argument("--target-bg", type=float, required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--tol", type=float, default=0.1)
    a = ap.parse_args()
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "eval_property.py"),
           "--structures-path", str(a.structures_path), "--prop-model", "alignn",
           "--target", str(a.target_bg), "--tol", str(a.tol)]
    if a.output:
        cmd += ["--output", str(a.output)]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
