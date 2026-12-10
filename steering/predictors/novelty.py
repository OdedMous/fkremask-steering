"""Composition novelty against the evaluator's reference set, for the FK reward.

1.0 if a crystal's reduced formula is absent from the reference set (MP + Alexandria, the set
MatterGen's evaluator uses), 0.0 otherwise. Used as

    --fk-prop novelty:1:1:LAMBDA

The evaluator calls a structure novel when its relaxed structure matches no reference entry,
which is far too slow to run at every selection event. A composition absent from the reference
cannot match any entry, so the term rewards only structures that are novel; a known composition
can still be a novel polymorph, so it under-rewards rather than over-rewards.

The index of reference reduced formulas is data/reference_reduced_formulas.json (path from
$FK_NOVELTY_INDEX). Formulas are reduced with pymatgen, as when the index was built.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import torch

_DEFAULT_INDEX = "data/reference_reduced_formulas.json"

# Element symbols by atomic number, index 0 unused. Mirrors pymatgen's ordering so the reduced
# formula computed here is string-identical to the one the index was built from.
_SYMBOLS = (
    "_ H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd "
    "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am "
    "Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()


@lru_cache(maxsize=4)
def load_reference_formulas(path: str | None = None) -> frozenset[str]:
    """The reference set's reduced formulas, loaded once per process.

    Raises rather than returning an empty set when the index is missing: an empty set would make
    EVERY structure look novel and silently turn the term into a constant +1, which is worse than
    a crash because it looks like the term is working.
    """
    p = Path(path or os.environ.get("FK_NOVELTY_INDEX", _DEFAULT_INDEX))
    if not p.exists():
        raise SystemExit(
            f"novelty reward needs the reference formula index at {p}, which does not exist "
            f"(set FK_NOVELTY_INDEX to data/reference_reduced_formulas.json)")
    blob = json.loads(p.read_text())
    forms = frozenset(blob["formulas"])
    if not forms:
        raise SystemExit(f"{p} holds no formulas; rebuild it")
    print(f"  [fk-novelty] {len(forms)} reference reduced formulas from {p.name} "
          f"({blob.get('n_entries', '?')} entries)")
    return forms


@lru_cache(maxsize=200_000)
def _reduced_formula_cached(symbols: tuple[str, ...]) -> str:
    """Reduced formula, memoised by composition (the k particles of a group repeat it)."""
    from pymatgen.core import Composition
    return Composition(" ".join(symbols)).reduced_formula


def _reduced_formula(symbols: list[str]) -> str:
    """pymatgen's reduced formula for a list of element symbols, via Composition.

    Using pymatgen rather than hand-rolling the reduction: the index was built from
    `entry.composition.reduced_formula`, and two different reductions of the same composition
    (ordering, anion conventions, Hill vs alphabetical) would silently never match, making every
    structure look novel. Same function both sides or the term is meaningless.
    """
    return _reduced_formula_cached(tuple(sorted(symbols)))


def compute_composition_novelty(
    atomic_numbers: torch.Tensor,
    num_atoms: torch.Tensor,
    index_path: str | None = None,
) -> torch.Tensor:
    """1.0 for each structure whose reduced composition is absent from the reference, else 0.0.

    atomic_numbers: flat per-atom tensor; num_atoms: per-structure counts, summing to its length.
    Returns a float tensor on CPU of shape (len(num_atoms),).
    """
    forms = load_reference_formulas(index_path)
    an = atomic_numbers.detach().cpu().tolist()
    counts = [int(n) for n in num_atoms.detach().cpu().tolist()]
    out = torch.zeros(len(counts), dtype=torch.float32)
    off = 0
    for i, n in enumerate(counts):
        syms = []
        for z in an[off:off + n]:
            z = int(z)
            # MASK / padding tokens and anything outside the table are skipped rather than
            # crashing: at an intermediate t the predicted clean structure can still hold them,
            # and a reward term must never be the thing that kills a trajectory.
            if 1 <= z < len(_SYMBOLS):
                syms.append(_SYMBOLS[z])
        off += n
        if not syms:
            continue                      # no interpretable composition -> not rewarded
        try:
            out[i] = 0.0 if _reduced_formula(syms) in forms else 1.0
        except Exception:
            continue                      # unparseable composition -> not rewarded
    return out
