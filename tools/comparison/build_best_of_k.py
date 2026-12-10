#!/usr/bin/env python3
"""Best-of-k baseline: keep the best of k candidates per prior-bank slot, as an ordinary arm.

    generate N*k structures  ->  split into N disjoint groups of k  ->  keep each group's
    winner by the same reward FK-ReMask selects on  ->  write the N winners out as an arm.

The pool is slot-major (candidate j of slot i at position i*k + j; scripts/best_of_n.sh builds
it), so each group holds the k candidates that start from the same prior-bank slot as FK's k
particles. scripts/best_of_n.sh passes the exact selection arguments used in the paper.

    python tools/comparison/build_best_of_k.py --pool POOL/combined --k 8 --target-bg 2.4 \
        --select-on relaxed --out OUT

Uniqueness is not inherited from the pool evaluation: novel_unique_stable is recomputed over the
winners (see _recount_unique), since "unique among the N*k" differs from "unique among the N".
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import ase.io


# Set once per run from the pool's gen_eval_filter.json: (kept_indices, full pool length).
# eval_property.py scores mg_relaxed.extxyz, which holds only the structures the evaluator's
# compatibility filter kept, so its arrays are short whenever the filter dropped anything. _load
# expands them back to the full pool index, so that group i still holds candidates i*k .. i*k+k-1.
_EXPAND: tuple[list[int], int] | None = None


def _load(p: Path, expand: bool = True):
    if not p.exists():
        return None
    blob = json.loads(p.read_text())
    if expand and _EXPAND is not None and isinstance(blob, dict):
        kept, n_full = _EXPAND
        for k in list(blob):
            v = blob[k]
            if isinstance(v, list) and len(v) == len(kept):
                out = [None] * n_full
                for j, i in enumerate(kept):
                    out[i] = v[j]
                blob[k] = out
    return blob


def _subset_flags(det: dict, idx: list[int]) -> dict:
    """Subset the per-structure flags to the winners, for reference only.

    Deliberately does NOT recompute uniqueness/novelty. "Unique among the 4096-structure
    pool" and "unique among the 512 you shipped" are different questions, and only the
    second is the baseline's real score -- but answering it needs the evaluator's own
    structure matcher, not a hand-rolled key. So the winners are written out as an ordinary
    arm and mattergen-evaluate is run on THEM (512 structures, the same cost as any arm),
    which recomputes stability, novelty and uniqueness correctly and overwrites this file.
    """
    n = max(idx) + 1
    return {k: [v[i] for i in idx] for k, v in det.items()
            if isinstance(v, list) and len(v) >= n}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a true best-of-k arm from a pool")
    ap.add_argument("--pool", required=True, type=Path, help="dir with N*k generated+scored structures")
    ap.add_argument("--k", required=True, type=int)
    ap.add_argument("--target-bg", type=float, default=None,
                    help="band-gap target; shorthand for --prop-model band_gap --target <v>")
    ap.add_argument("--prop-model", default="band_gap",
                    help="'band_gap' (reads band_gap_metrics_*.json) or an ALIGNN zoo id, which "
                         "reads prop_<model>_metrics_*.json as written by eval_property.py")
    ap.add_argument("--target", type=float, default=None,
                    help="target in the property's own units; with --direction min/max this is "
                         "the post beyond the support, exactly as in the FK reward")
    ap.add_argument("--direction", choices=["target", "max", "min"], default="target",
                    help="target = pick the smallest |v-target| (band gap, bulk modulus). "
                         "max/min = pick the largest/smallest v, for maximisation objectives "
                         "such as SLME where no target exists")
    ap.add_argument("--prop-band", default=None, metavar="LO:HI",
                    help="Optional band for the primary term: the loss becomes the distance "
                         "outside [LO,HI] instead of |v-T| (not used in the paper).")
    ap.add_argument("--select-on", choices=["raw", "relaxed"], default="raw")
    ap.add_argument("--gate-model", default=None,
                    help="restrict candidates to pool members whose GATE property clears "
                         "--gate-floor, BEFORE grouping. 'band_gap' or an ALIGNN zoo id. Needed "
                         "when the objective is undefined outside a domain: hole effective mass "
                         "is band curvature, so a gapless structure has no answer, and an "
                         "ungated best-of-k would select almost purely for metals. Use it to "
                         "make the rejection baseline INFORMATION-matched to an FK arm carrying "
                         "the same gate.")
    ap.add_argument("--gate-floor", type=float, default=None,
                    help="threshold for --gate-model (candidates with value >= floor are kept)")
    ap.add_argument("--gate-mode", choices=["prefilter", "penalty"], default="prefilter",
                    help="WHERE the gate acts. 'prefilter' (default) removes inadmissible "
                         "members from the pool BEFORE grouping, which shrinks the output count. "
                         "'penalty' keeps every member and instead scores inadmissible ones at "
                         "--gate-penalty, which is what the FK reward does -- so only this mode is "
                         "a like-for-like baseline against an FK arm carrying a gated reward. "
                         "Under 'prefilter' the arm's gate-pass rate is an artifact of the filter, "
                         "not a result.")
    ap.add_argument("--gate-penalty", type=float, default=-5.0,
                    help="score given to an inadmissible member under --gate-mode penalty; must sit "
                         "below the worst genuine score (FK uses -5)")
    ap.add_argument("--prop-scale", type=float, default=1.0,
                    help="sigma-rule scale s dividing the property term, so the selection score "
                         "matches the FK reward it is being compared against")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-out", type=int, default=None, help="groups to form (default: pool//k)")
    ap.add_argument("--global-top", action="store_true",
                    help="Select the n_out highest-reward members of the WHOLE pool instead of "
                         "one winner per disjoint group of k. A strictly stronger selector on "
                         "reward, and NOT compute-matched to FK, which cannot move output slots "
                         "between seed groups: use it only as a robustness check (see the "
                         "docstring). n_out defaults to pool//k so the output size still matches.")
    ap.add_argument("--term", action="append", default=None,
                    metavar="MODEL:TARGET:SCALE:LAMBDA[:GATEFLOOR:PENALTY]",
                    help="ADDITIONAL property term, summed onto the primary one, mirroring the "
                         "FK sampler's --fk-prop. Repeatable. MODEL is 'band_gap' or an "
                         "eval_property model name; SCALE is the sigma-rule scale; the optional "
                         "GATEFLOOR/PENALTY pair gates on the BAND GAP exactly as the FK reward "
                         "does.")
    a = ap.parse_args()

    # The band gap reads band_gap_metrics_{raw,relaxed}.json ("band_gaps"); any other property reads
    # prop_<model>_metrics_{raw,relaxed}.json ("values"), both written by eval_property.py.
    if a.prop_model == "band_gap":
        stem, key = "band_gap_metrics", "band_gaps"
        target = a.target if a.target is not None else a.target_bg
        if target is None:
            raise SystemExit("band gap needs --target-bg (or --target)")
    else:
        stem, key = f"prop_{a.prop_model}_metrics", "values"
        target = a.target
        if target is None and a.direction == "target":
            raise SystemExit("--direction target needs --target")

    p_lo = p_hi = None
    if a.prop_band:
        _pb = a.prop_band.split(":")
        if len(_pb) != 2:
            raise SystemExit(f"--prop-band expects LO:HI, got {a.prop_band!r}")
        p_lo, p_hi = float(_pb[0]), float(_pb[1])
        if p_lo > p_hi:
            raise SystemExit(f"--prop-band LO must be <= HI (got {p_lo} > {p_hi})")
        print(f"  [primary] {a.prop_model}: band=[{p_lo},{p_hi}] scale={a.prop_scale}")

    _filt = _load(a.pool / "gen_eval_filter.json", expand=False)
    if _filt is not None and "kept_indices" in _filt:
        import ase.io as _aseio
        _kept = list(_filt["kept_indices"])
        _n_full = len(_aseio.read(str(a.pool / "generated_crystals.extxyz"), ":"))
        if len(_kept) != _n_full:
            globals()["_EXPAND"] = (_kept, _n_full)
            print(f"  [pool] the compatibility gate dropped {_n_full - len(_kept)} of {_n_full}; "
                  f"every score array is expanded back to the full index space so the grouping "
                  f"stays aligned with the (i, j) slots")

    raw_blob = _load(a.pool / f"{stem}_raw.json")
    rlx_blob = _load(a.pool / f"{stem}_relaxed.json")
    det = _load(a.pool / "metrics_detailed.json") or {}
    sel_blob = rlx_blob if a.select_on == "relaxed" else raw_blob
    if sel_blob is None:
        raise SystemExit(f"--select-on {a.select_on} needs {stem}_{a.select_on}.json in {a.pool}"
                         f" (run tools/comparison/eval_property.py on the pool first)")
    sel_gaps = sel_blob[key]

    # --- extra terms for a MULTI-OBJECTIVE selection score ---------------------------------
    # Rejection sampling only has a fair shot at a conjunction if it SELECTS on the conjunction.
    # Each term reads the same pool files eval_property.py already wrote, so this costs no
    # generation and no relaxation -- only a re-read of scores the pool already carries.
    extra = []
    for spec in (a.term or []):
        f = spec.split(":")
        if len(f) not in (4, 6, 8):
            raise SystemExit("--term expects MODEL:TARGET:SCALE:LAMBDA[:GATEFLOOR:PENALTY][:LO:HI], "
                             f"got {spec!r}")
        t_model, t_tgt, t_scale, t_lam = f[0], float(f[1]), float(f[2]), float(f[3])
        t_floor = float(f[4]) if len(f) > 4 and f[4] != "" else None
        t_pen = float(f[5]) if len(f) > 5 and f[5] != "" else None
        # optional LO:HI band: the term becomes the distance outside [LO, HI] (unused in the paper)
        t_lo = float(f[6]) if len(f) > 7 else None
        t_hi = float(f[7]) if len(f) > 7 else None
        if t_lo is not None and t_lo > t_hi:
            raise SystemExit(f"--term LO must be <= HI (got {t_lo} > {t_hi} for {t_model})")
        if t_scale <= 0:
            raise SystemExit(f"--term SCALE must be > 0 (got {t_scale})")
        if t_pen is not None and t_pen <= 0:
            raise SystemExit(f"--term PENALTY must be > 0 (got {t_pen}); it is subtracted, "
                             f"matching the FK reward's -5 convention")
        t_stem = "band_gap_metrics" if t_model == "band_gap" else f"prop_{t_model}_metrics"
        t_key = "band_gaps" if t_model == "band_gap" else "values"
        t_blob = _load(a.pool / f"{t_stem}_{a.select_on}.json")
        if t_blob is None:
            raise SystemExit(f"--term {t_model} needs {t_stem}_{a.select_on}.json in {a.pool}")
        extra.append(dict(vals=t_blob[t_key], tgt=t_tgt, scale=t_scale, lam=t_lam,
                          floor=t_floor, pen=t_pen, model=t_model, lo=t_lo, hi=t_hi))
        print(f"  [term] {t_model}: "
              + (f"band=[{t_lo},{t_hi}]" if t_lo is not None else f"target={t_tgt}")
              + f" scale={t_scale} lambda={t_lam}"
              + (f" gate=band_gap>={t_floor} penalty={t_pen}" if t_floor is not None else ""))
    gap_for_gate = None
    if any(e["floor"] is not None for e in extra):
        _gb = _load(a.pool / f"band_gap_metrics_{a.select_on}.json")
        if _gb is None:
            raise SystemExit("a gated --term needs band_gap_metrics_"
                             f"{a.select_on}.json in {a.pool}")
        gap_for_gate = _gb["band_gaps"]

    # --- optional domain gate, applied BEFORE grouping -------------------------------------
    # Filtering first (rather than grouping first and picking the best admissible member) keeps
    # the group size honestly equal to k: every winner really did beat k-1 admissible rivals.
    # The cost is fewer groups, which is the true price of rejection sampling when most draws
    # are unusable, and is reported rather than hidden.
    pool_n = len(sel_gaps)          # winner indices are into the FULL pool, always
    keep = list(range(pool_n))
    gate_ok = None
    if a.gate_model:
        if a.gate_floor is None:
            raise SystemExit("--gate-model needs --gate-floor")
        g_stem = "band_gap_metrics" if a.gate_model == "band_gap" else f"prop_{a.gate_model}_metrics"
        g_key = "band_gaps" if a.gate_model == "band_gap" else "values"
        g_blob = _load(a.pool / f"{g_stem}_{a.select_on}.json")
        if g_blob is None:
            raise SystemExit(f"--gate-model needs {g_stem}_{a.select_on}.json in {a.pool}")
        g_vals = g_blob[g_key]
        gate_ok = [g_vals[i] is not None and g_vals[i] >= a.gate_floor for i in range(pool_n)]
        n_adm = sum(gate_ok)
        print(f"  gate {a.gate_model} >= {a.gate_floor} ({a.gate_mode}): {n_adm} of {pool_n} pool "
              f"members admissible ({100*n_adm/pool_n:.1f}%)")
        if a.gate_mode == "prefilter":
            keep = [i for i in keep if gate_ok[i]]
            if len(keep) < a.k:
                raise SystemExit(f"only {len(keep)} admissible members, fewer than k={a.k}")

    N = len(keep)
    groups = N // a.k
    if a.n_out:
        groups = min(groups, a.n_out)
    if groups == 0:
        raise SystemExit(f"pool of {N} is smaller than k={a.k}")

    # Disjoint consecutive groups of k: with a slot-major pool, group i is slot i's k candidates.
    # The selection score is a reward to maximise, so a gate penalty composes as in the FK reward.
    def reward(i):
        if gate_ok is not None and a.gate_mode == "penalty" and not gate_ok[i]:
            return a.gate_penalty
        v = sel_gaps[i]
        if v is None:
            return a.gate_penalty
        if p_lo is not None:
            r = -(max(0.0, p_lo - v) + max(0.0, v - p_hi)) / a.prop_scale
        elif a.direction == "min":
            r = -v / a.prop_scale
        elif a.direction == "max":
            r = v / a.prop_scale
        else:
            r = -abs(v - target) / a.prop_scale
        for e in extra:
            ev = e["vals"][i]
            if ev is None:
                r -= abs(e["pen"]) if e["pen"] is not None else 0.0
                continue
            if e["floor"] is not None and not (
                    gap_for_gate[i] is not None and gap_for_gate[i] >= e["floor"]):
                r -= e["lam"] * abs(e["pen"])
            else:
                lo = e["tgt"] if e.get("lo") is None else e["lo"]
                hi = e["tgt"] if e.get("hi") is None else e["hi"]
                if lo == hi:
                    loss = abs(ev - lo)                       # a single target
                else:
                    loss = max(0.0, lo - ev) + max(0.0, ev - hi)
                r += e["lam"] * (-loss / e["scale"])
        return r

    winners = []
    if a.global_top:
        # GLOBAL TOP-n. Ranks the whole admissible pool and takes the best n_out. This is the
        # "why not just generate nk and keep the best n?" variant. It is a stronger selector on
        # reward than per-group argmax (it can take several members of one strong group and none
        # of a weak one), and for exactly that reason it is NOT the compute-matched baseline: FK
        # runs n independent populations and cannot reallocate output slots across them. It also
        # changes what uniqueness measures, since members of one group share a prior seed and are
        # correlated. Kept as a robustness check, never as the headline row.
        # Ties break on pool index (sorted is stable), matching max()'s first-wins rule.
        winners = sorted(sorted(keep, key=reward, reverse=True)[:groups])
        _r = [reward(i) for i in winners]
        _grp = {i // a.k for i in winners}
        print(f"  [global-top] ranked {len(keep)} admissible members, kept the top {len(winners)}; "
              f"reward in [{min(_r):.4f}, {max(_r):.4f}]; they come from {len(_grp)} distinct "
              f"groups of {a.k} (per-group argmax would use {groups})")
    else:
        for g in range(groups):
            lo = g * a.k
            idx = keep[lo:lo + a.k]    # `keep` is identity unless a gate filtered the pool
            winners.append(max(idx, key=reward))

    a.out.mkdir(parents=True, exist_ok=True)
    for view, fname in (("raw", "generated_crystals.extxyz"), ("relaxed", "relaxed_structures.extxyz")):
        src = a.pool / fname
        if not src.exists():
            continue
        frames = ase.io.read(str(src), ":")
        if len(frames) != pool_n:
            print(f"  [warn] {fname} has {len(frames)} frames, expected {pool_n} — skipped")
            continue
        ase.io.write(str(a.out / fname), [frames[i] for i in winners])

    # Per-structure values of the winners, under the property's own file name and keys
    # ("band_gaps" for the band gap, "values" otherwise).
    for view, blob in (("raw", raw_blob), ("relaxed", rlx_blob)):
        if not blob:
            continue
        vals = [blob[key][i] for i in winners]
        # A winner can legitimately have NO score: when every candidate in a group is unusable
        # (all penalised by the domain gate, or dropped by the evaluator-compatibility filter and
        # so restored as None by _load), the argmax lands on a scoreless member. The per-structure
        # array keeps the None -- downstream scoring counts it as a failure, which is correct --
        # but the SUMMARY statistics must skip it or they raise TypeError on float + None.
        _ok = [v for v in vals if v is not None]
        _n_none = len(vals) - len(_ok)
        if _n_none:
            print(f"  [{view}] {_n_none} of {len(vals)} winners have no score (their whole group "
                  f"was unusable); summary statistics are over the remaining {len(_ok)}")
        out = dict(blob)
        out.update({key: vals, "values": vals, "n_structures": len(vals),
                    "best_of_k": a.k, "selected_on": a.select_on,
                    "n_unscored_winners": _n_none,
                    "mean": (sum(_ok) / len(_ok)) if _ok else None})
        if a.direction == "target" and target is not None and _ok:
            err = [abs(v - target) for v in _ok]
            out.update({"mae": sum(err) / len(err),
                        "mean_bg": sum(_ok) / len(_ok),
                        "frac_within_0.1_eV": sum(1 for e in err if e <= 0.1) / len(err)})
        (a.out / f"{stem}_{view}.json").write_text(json.dumps(out, indent=2))

    if det:
        # pool flags, subset for reference. Overwritten by mattergen-evaluate on the winners,
        # which is the only thing that can score uniqueness among the shipped set.
        (a.out / "metrics_detailed_POOLFLAGS.json").write_text(
            json.dumps(_subset_flags(det, winners), indent=2))

    (a.out / "best_of_k.json").write_text(json.dumps(
        {"k": a.k, "select_on": a.select_on, "pool": str(a.pool), "pool_n": pool_n,
         # "per_group" = one winner per disjoint group of k (the compute-matched baseline).
         # "global_top" = the n_out best of the whole pool (robustness check only).
         "selection": ("global_top" if a.global_top else "per_group"),
         "groups": groups, "prop_model": a.prop_model, "direction": a.direction,
         "prop_band": ([p_lo, p_hi] if p_lo is not None else None),
         "gate_model": a.gate_model, "gate_floor": a.gate_floor, "gate_mode": a.gate_mode,
         "gate_penalty": a.gate_penalty, "prop_scale": a.prop_scale,
         "n_admissible": int(sum(gate_ok)) if gate_ok else len(keep),
         "target": target,
         # the extra selection terms (values only)
         "terms": [{k: e[k] for k in ("model", "tgt", "scale", "lam", "floor", "pen")}
                   for e in extra],
         "winner_idx": winners}, indent=2))
    for extra in ("objectives.json",):
        if (a.pool / extra).exists():
            shutil.copy(a.pool / extra, a.out / extra)
    print(f"best-of-{a.k} ({a.select_on}, "
          f"{'global top' if a.global_top else 'per group'}): "
          f"{groups} winners from a pool of {N} -> {a.out}")
    print(f"  NEXT: run mattergen-evaluate on {a.out} to score stability/novelty/uniqueness "
          f"over the winners (the pool's flags count uniqueness among all N*k candidates)")


if __name__ == "__main__":
    main()
