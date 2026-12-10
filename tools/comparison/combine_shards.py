#!/usr/bin/env python3
"""Concatenate an arm's per-shard structures into ARM/combined, in seeds-offset order.

An arm is generated as shards (ARM/c0, ARM/c32, ...), each a `steering-generate` run with its own
--seeds-offset. Structure i of ARM/combined must be the crystal of prior-bank slot i, so that arms
can be compared slot by slot; shard directories are therefore sorted by their integer offset
(a string sort would give c0, c128, c160, ..., c32).

    python tools/comparison/combine_shards.py runs/s0/fk_bandgap
"""
from __future__ import annotations
import argparse, re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", type=Path)
    ap.add_argument("--glob", default="c*", help="shard directory pattern (default c*)")
    ap.add_argument("--out", default="combined")
    a = ap.parse_args()

    from ase.io import read, write

    # Shard directories are named c<offset> (also accepted: chunk_<offset>, s<n>), sorted numerically.
    pat = re.compile(r"^(?:c|chunk_|s)(\d+)$")
    shards = sorted(
        (d for d in a.arm.glob(a.glob) if d.is_dir() and pat.match(d.name)),
        key=lambda d: int(pat.match(d.name).group(1)),
    )
    shards = [d for d in shards if (d / "generated_crystals.extxyz").exists()]
    if not shards:
        raise SystemExit(f"no shards with structures under {a.arm}")

    atoms = []
    for d in shards:
        atoms += read(str(d / "generated_crystals.extxyz"), index=":")

    # --out is a directory name inside the arm (default: combined), not a path.
    if "/" in str(a.out):
        raise SystemExit(
            f"--out is relative to the arm directory and must be a single name, got {a.out!r}. "
            f"Use --out combined (the default) and it lands in {a.arm / 'combined'}.")
    out = a.arm / a.out
    out.mkdir(parents=True, exist_ok=True)
    write(str(out / "generated_crystals.extxyz"), atoms)
    print(f"{out}: {len(atoms)} structures from {len(shards)} shards "
          f"({shards[0].name} .. {shards[-1].name})")


if __name__ == "__main__":
    main()
