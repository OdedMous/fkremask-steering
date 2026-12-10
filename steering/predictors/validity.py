"""SMACT composition validity, exactly as MatterGen's evaluator computes it, for the FK reward.

The `valid` metric is MatterGen's `structure_comp_validity`: a structure check AND a SMACT
composition check (charge balance and Pauling electronegativity ordering). This term rewards the
composition half: 1.0 if the composition passes, 0.0 if not. Used as

    --fk-prop smact_valid:1:1:LAMBDA

the reward is 0 for a valid composition and -LAMBDA for an invalid one.

`_smact_valid_cached` calls the evaluator's own `is_smact_valid` on a stand-in object carrying
the one attribute it reads (`atomic_numbers`), so the reduction, the flags and the
unknown-element rule are the evaluator's. `smact_self_check` runs at startup and fails loudly if
that stops working (the term would otherwise be a constant). Results are cached per reduced
composition, and a timing summary is printed at exit.
"""
from __future__ import annotations

import atexit
import time
from functools import lru_cache
from math import gcd

import torch

_MAX_Z = 118

# calls = structures scored; distinct = SMACT evaluations actually run (cache misses).
_STATS = {"calls": 0, "valid": 0, "distinct": 0, "errors": 0, "smact_s": 0.0,
          "slowest_s": 0.0, "slowest": None, "skipped_empty": 0}
_REGISTERED = False


class _AtomicNumbersOnly:
    """What `is_smact_valid` reads from a pymatgen Structure, and nothing else."""

    __slots__ = ("atomic_numbers",)

    def __init__(self, atomic_numbers: tuple[int, ...]):
        self.atomic_numbers = atomic_numbers


def _composition_key(zs) -> tuple[tuple[int, int], ...]:
    """Sorted (Z, gcd-reduced count) pairs: the cache key, and exactly what SMACT is asked about."""
    counts: dict[int, int] = {}
    for z in zs:
        counts[int(z)] = counts.get(int(z), 0) + 1
    g = 0
    for c in counts.values():
        g = gcd(g, c)
    return tuple(sorted((z, c // g) for z, c in counts.items()))


@lru_cache(maxsize=200_000)
def _smact_valid_cached(key: tuple[tuple[int, int], ...]) -> bool:
    """One SMACT evaluation per distinct reduced composition per process.

    A pure function of the composition, so caching cannot change a result. An exception other
    than the ones the evaluator handles itself is counted and scored invalid: a reward term must
    never kill a trajectory, and `smact_self_check` at startup is what stops that fallback from
    hiding a broken install behind a constant 0.
    """
    from mattergen.evaluation.metrics.structure import is_smact_valid

    zs = tuple(z for z, c in key for _ in range(c))
    t0 = time.perf_counter()
    try:
        ok = bool(is_smact_valid(_AtomicNumbersOnly(zs)))
    except Exception:
        _STATS["errors"] += 1
        ok = False
    dt = time.perf_counter() - t0
    _STATS["distinct"] += 1
    _STATS["smact_s"] += dt
    if dt > _STATS["slowest_s"]:
        _STATS["slowest_s"], _STATS["slowest"] = dt, key
    return ok


def _print_stats() -> None:
    s = _STATS
    if not s["calls"]:
        return
    print(f"  [fk-smact] {s['calls']} particles scored, {100.0 * s['valid'] / s['calls']:.1f}% valid; "
          f"{s['distinct']} distinct compositions in {s['smact_s']:.1f} s of SMACT; "
          f"slowest {1e3 * s['slowest_s']:.0f} ms {s['slowest']}; "
          f"{s['errors']} errors, {s['skipped_empty']} with no interpretable atoms", flush=True)


def smact_self_check() -> None:
    """Fail at CLI startup, not 35 selection events into a shard.

    The failure this prevents is a CONSTANT term: if SMACT cannot be imported or the evaluator's
    function stops accepting the stand-in, every composition would score 0, the same number would
    be added to every particle, and the softmax would cancel it while the logs look healthy. One
    composition that must pass and one that must fail rule that out.
    """
    _smact_valid_cached.cache_clear()
    before = _STATS["errors"]
    nacl = _smact_valid_cached(_composition_key([11, 17]))
    ti3o = _smact_valid_cached(_composition_key([22, 22, 22, 8]))
    if _STATS["errors"] != before or nacl is not True or ti3o is not False:
        raise SystemExit(
            "smact_valid reward: self-check failed (NaCl must be valid, Ti3O invalid; got "
            f"{nacl}, {ti3o}, {_STATS['errors'] - before} errors). The term would be a constant "
            "and steer nothing. Check that `smact` imports and that "
            "mattergen.evaluation.metrics.structure.is_smact_valid still reads only "
            "`structure.atomic_numbers`.")


def compute_smact_validity(atomic_numbers: torch.Tensor, num_atoms: torch.Tensor) -> torch.Tensor:
    """1.0 for each structure whose composition passes the evaluator's SMACT check, else 0.0.

    atomic_numbers: flat per-atom tensor; num_atoms: per-structure counts, summing to its length.
    Returns a float tensor on CPU of shape (len(num_atoms),).
    """
    global _REGISTERED
    if not _REGISTERED:
        atexit.register(_print_stats)
        _REGISTERED = True
    an = atomic_numbers.detach().cpu().tolist()
    counts = [int(n) for n in num_atoms.detach().cpu().tolist()]
    out = torch.zeros(len(counts), dtype=torch.float32)
    off = 0
    for i, n in enumerate(counts):
        # mask tokens and anything outside the periodic table are dropped (the reward is called on
        # the argmax-imputed composition, which holds none)
        zs = [int(z) for z in an[off:off + n] if 1 <= int(z) <= _MAX_Z]
        off += n
        _STATS["calls"] += 1
        if not zs:
            _STATS["skipped_empty"] += 1
            continue                      # no interpretable composition -> not rewarded
        if _smact_valid_cached(_composition_key(zs)):
            out[i] = 1.0
            _STATS["valid"] += 1
    return out
