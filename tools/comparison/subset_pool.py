#!/usr/bin/env python3
"""Carve a k'-candidate sub-pool out of a slot-major k-candidate pool, reusing its evaluation.

    python tools/comparison/subset_pool.py --pool <k-pool>/combined --k 8 --keep 4 --out <dir>

Position i*k + j of the source is (slot i, candidate j). The sub-pool keeps candidates 0..keep-1 of
every slot, at position i*keep + j, so `build_best_of_k.py --k <keep>` groups it correctly. (A plain
`--k 4` on the 8-pool would split each slot's 8 candidates into two groups of 4.)

Nothing is re-relaxed or re-scored: the sub-pool carries the source's relaxations and ALIGNN
values, so Best-of-4 differs from Best-of-8 only in how many candidates it selects from.

Files written: generated_crystals.extxyz, gen_eval_filter.json (kept_indices remapped to the
sub-pool) and band_gap_metrics_relaxed.json (values over the kept subset, in order).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import ase.io
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--k", required=True, type=int)
    ap.add_argument("--keep", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--verify-against", type=Path,
                    help="an existing sub-pool this run must reproduce (structures, kept set, values)")
    a = ap.parse_args()
    assert 0 < a.keep < a.k

    atoms = ase.io.read(a.pool / "generated_crystals.extxyz", index=":")
    n = len(atoms)
    if n % a.k:
        raise SystemExit(f"{n} structures is not a multiple of k={a.k}")
    slots = n // a.k
    src_of_new = [i * a.k + j for i in range(slots) for j in range(a.keep)]   # new index -> source
    new_of_src = {s: t for t, s in enumerate(src_of_new)}

    filt = json.load(open(a.pool / "gen_eval_filter.json"))
    kept_src = list(filt["kept_indices"])
    bg = json.load(open(a.pool / "band_gap_metrics_relaxed.json"))
    vals = bg["band_gaps"]
    if len(vals) != len(kept_src):
        raise SystemExit(f"band_gaps has {len(vals)} values but {len(kept_src)} kept structures")
    # values are indexed over the KEPT set, in kept order; keep the ones whose source is retained
    pairs = [(new_of_src[s], v) for s, v in zip(kept_src, vals) if s in new_of_src]
    kept_new = [t for t, _ in pairs]
    if kept_new != sorted(kept_new):
        raise SystemExit("kept indices are not monotone after remapping; refusing")

    a.out.mkdir(parents=True, exist_ok=True)
    ase.io.write(a.out / "generated_crystals.extxyz", [atoms[s] for s in src_of_new], format="extxyz")
    filt_out = dict(filt, kept_indices=kept_new, _derived_from=str(a.pool),
                    _note=f"subset of the k={a.k} pool: shape i candidates 0..{a.keep - 1}; "
                          f"kept_indices remapped to this pool's {slots * a.keep}-index space")
    json.dump(filt_out, open(a.out / "gen_eval_filter.json", "w"))
    bg_out = dict(bg, band_gaps=[v for _, v in pairs], n_structures=len(pairs),
                  _derived_from=str(a.pool / "band_gap_metrics_relaxed.json"),
                  _note=f"subset, same relaxations and same ALIGNN scores as the k={a.k} pool")
    json.dump(bg_out, open(a.out / "band_gap_metrics_relaxed.json", "w"))
    print(f"  {slots} slots x {a.keep} = {len(src_of_new)} structures, {len(kept_new)} kept -> {a.out}")

    if a.verify_against:
        ref = a.verify_against
        rf = json.load(open(ref / "gen_eval_filter.json"))["kept_indices"]
        rv = json.load(open(ref / "band_gap_metrics_relaxed.json"))["band_gaps"]
        ra = ase.io.read(ref / "generated_crystals.extxyz", index=":")
        same_atoms = len(ra) == len(src_of_new) and all(
            x.get_chemical_symbols() == atoms[s].get_chemical_symbols()
            and np.allclose(x.get_positions(), atoms[s].get_positions())
            and np.allclose(x.get_cell().array, atoms[s].get_cell().array)
            for x, s in zip(ra, src_of_new))
        ok = same_atoms and rf == kept_new and rv == [v for _, v in pairs]
        print(f"  verify against {ref}: structures {same_atoms}, kept {rf == kept_new}, "
              f"values {rv == [v for _, v in pairs]}")
        if not ok:
            raise SystemExit("does NOT reproduce the reference sub-pool")


if __name__ == "__main__":
    main()
