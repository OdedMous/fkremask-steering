#!/usr/bin/env python3
"""Filter generated structures to the subset `mattergen-evaluate` can process.

  * many distinct elements make the convex-hull construction explode -> --max-elements (6);
  * degenerate geometry (zero volume, atoms < 0.5 A apart) crashes spglib -> validity checks;
  * an element without an MP2020 elemental reference (noble gases) makes the hull unbuildable and
    the evaluator then drops the energy metrics for the whole set -> --drop-elements.

Every rejection is counted in `<out>_filter.json`, with `kept_indices` so per-structure results
can be aligned back to the generated file. Rejected structures count as failures in the tables.

    python tools/comparison/prep_for_evaluate.py --in RUN/generated_crystals.extxyz \
        --out RUN/gen_eval.extxyz --max-elements 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", dest="dst", type=Path, required=True)
    ap.add_argument("--max-elements", type=int, default=6)
    ap.add_argument("--min-dist", type=float, default=0.5, help="angstrom")
    ap.add_argument("--drop-elements", default="He,Ne,Ar,Kr,Xe,Rn",
                    help="comma-separated; structures containing any of these are removed. "
                         "MP2020 has no elemental reference for them, and a single one makes "
                         "the evaluator drop the energy metrics for the whole arm. Pass '' to "
                         "disable.")
    a = ap.parse_args()

    from ase.io import read, write
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    atoms = read(str(a.src), index=":")
    drop = {e.strip() for e in a.drop_elements.split(",") if e.strip()}
    keep, reasons = [], {"many_elements": 0, "bad_volume": 0, "atoms_too_close": 0,
                         "spglib_crash": 0, "no_hull_reference": 0}
    for i, x in enumerate(atoms):
        if drop & set(x.get_chemical_symbols()):
            reasons["no_hull_reference"] += 1
            continue
        if len(set(x.get_chemical_symbols())) > a.max_elements:
            reasons["many_elements"] += 1
            continue
        s = AseAtomsAdaptor.get_structure(x)
        if s.volume < 1.0 or not np.isfinite(s.lattice.matrix).all():
            reasons["bad_volume"] += 1
            continue
        # A crash pre-filter for the evaluator, not a quality criterion (--min-dist defaults to 0.5 A).
        d = s.distance_matrix.copy()
        np.fill_diagonal(d, 9e9)
        if d.min() < a.min_dist:
            reasons["atoms_too_close"] += 1
            continue
        try:                                   # crashes the evaluator mid-run if left in
            SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
        except Exception:
            reasons["spglib_crash"] += 1
            continue
        keep.append(i)

    write(str(a.dst), [atoms[i] for i in keep])
    meta = {"n_input": len(atoms), "n_kept": len(keep),
            "filtered_pct": round(100.0 * (len(atoms) - len(keep)) / max(len(atoms), 1), 1),
            "kept_indices": keep, "reasons": reasons,
            "max_elements": a.max_elements, "min_dist": a.min_dist,
            "drop_elements": sorted(drop)}
    out_meta = a.dst.with_name(a.dst.stem + "_filter.json")
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"{a.src.parent.name}: kept {len(keep)}/{len(atoms)} "
          f"({meta['filtered_pct']}% filtered) {reasons} -> {a.dst}")


if __name__ == "__main__":
    main()
