#!/usr/bin/env python3
"""Build a results table from evaluated arm directories: mean over seeds with a 95% confidence
interval, and optionally a paired t-test of one reference method against every other row.

    python tools/make_table.py --task bandgap \
        --row "MatterGen=runs/s0/mattergen/combined,runs/s1/mattergen/combined,runs/s2/mattergen/combined" \
        --row "FK-ReMask=runs/s0/fk_bandgap/combined,runs/s1/fk_bandgap/combined,runs/s2/fk_bandgap/combined" \
        --ref FK-ReMask

Each --row is LABEL=DIR[,DIR...], one directory per seed, in the same seed order for every row
(the paired test pairs the i-th directory of each row; arms with the same seed share their
initial noise slot by slot). Every rate is over the 512 generated crystals: a crystal the
evaluator dropped counts as a failure. Columns use the relaxed view, as in the paper.

Interval: mean +/- t(0.975, n-1) * sd / sqrt(n) over the n seeds, clamped to [0, 100].
With --se, each cell is instead mean +/- sd / sqrt(n), the format of the paper's tables.
Test: paired t-test on the per-seed differences (df = n - 1).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t, ttest_rel

N = 512
GAP = "band_gap_metrics_relaxed.json"
SLME = ("prop_jv_slme_alignn_metrics_relaxed.json", lambda v, bg: (v >= 25) & (bg >= 0.5))
HOLE = ("prop_jv_avg_hole_mass_alignn_metrics_relaxed.json", lambda v, bg: (v >= 0) & (v <= 0.3) & (bg >= 0.5))
# task -> list of (column label, metrics file, on-target rule(values, band_gap))
TASKS = {
    "bandgap":  [("on-target", GAP, lambda v, bg: np.abs(v - 2.4) <= 0.1)],
    "slme":     [("on-target",) + SLME],
    "holemass": [("on-target",) + HOLE],
    "bulk":     [("on-target", "prop_jv_bulk_modulus_kv_alignn_metrics_relaxed.json",
                  lambda v, bg: np.abs(v - 150) <= 15)],
    "solar3":   [("E_g", GAP, lambda v, bg: np.abs(v - 1.3) <= 0.1), ("SLME",) + SLME, ("m*_h",) + HOLE],
    "solar4":   [("E_g", GAP, lambda v, bg: np.abs(v - 1.3) <= 0.1), ("SLME",) + SLME, ("m*_h",) + HOLE,
                 ("K", "prop_jv_bulk_modulus_kv_alignn_metrics_relaxed.json", lambda v, bg: np.abs(v - 20) <= 5)],
}


def score(d: Path, task: str) -> dict | None:
    """Column rates (%) for one evaluated arm directory, or None if it is not evaluated."""
    det_p = d / "mg_metrics_detailed.json"
    if not det_p.exists():
        return None
    det = json.load(open(det_p))
    f = d / "gen_eval_filter.json"
    keep = (np.array(json.load(open(f))["kept_indices"], int) if f.exists()
            else np.arange(len(det["stable"])))
    flag = {}
    for k in ("stable", "novel", "unique", "novel_unique_stable"):
        a = np.zeros(N, bool); a[keep] = np.asarray(det[k], bool); flag[k] = a
    valid = np.zeros(N, bool)
    valid[keep] = np.asarray(det.get("structure_comp_validity", det["comp_validity"]), bool)

    def col(name):
        p = d / name
        if not p.exists():
            raise SystemExit(f"{p} missing: run scripts/evaluate.sh on {d}")
        j = json.load(open(p))
        vals = j.get("values") or j.get("band_gaps")
        arr = np.array([np.nan if x is None else float(x) for x in vals], float)
        # values are indexed either over all N crystals or over the evaluator's kept set; the
        # length says which
        v = np.full(N, np.nan)
        if len(arr) == N:
            v = arr
        elif len(arr) == len(keep):
            v[keep] = arr
        else:
            raise SystemExit(f"{p}: {len(arr)} values match neither {N} nor the kept set ({len(keep)})")
        return v

    row = {"valid": valid, "unique": flag["unique"], "novel": flag["novel"],
           "stable": flag["stable"], "SUN": flag["novel_unique_stable"]}
    bg = col(GAP)
    allm = np.ones(N, bool)
    for label, fname, rule in TASKS[task]:
        v = bg if fname == GAP else col(fname)
        m = np.nan_to_num(rule(v, bg), nan=0).astype(bool)
        row[label] = m
        allm &= m
    tag = "on-target" if len(TASKS[task]) == 1 else "all"
    if tag == "all":
        row["all"] = allm
    row[f"stable & {tag}"] = allm & flag["stable"]
    row[f"SUN & {tag}"] = allm & flag["novel_unique_stable"]
    return {k: 100 * v.mean() for k, v in row.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--row", action="append", required=True, metavar="LABEL=DIR[,DIR...]")
    ap.add_argument("--ref", default=None, help="label of the row to test against every other row")
    ap.add_argument("--se", action="store_true",
                    help="print mean +/- standard error (as in the paper) instead of the 95%% interval")
    a = ap.parse_args()

    rows = {}
    for spec in a.row:
        label, dirs = spec.split("=", 1)
        per = [score(Path(d), a.task) for d in dirs.split(",")]
        if any(p is None for p in per):
            raise SystemExit(f"{label}: some directory is not evaluated (no mg_metrics_detailed.json)")
        rows[label] = per
    cols = list(next(iter(rows.values()))[0])

    print("| method | seeds | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for label, per in rows.items():
        cells = []
        for c in cols:
            x = np.array([p[c] for p in per])
            if len(x) == 1:
                cells.append(f"{x[0]:.1f}")
                continue
            se = x.std(ddof=1) / np.sqrt(len(x))
            if a.se:
                cells.append(f"{x.mean():.1f} ± {se:.1f}")
                continue
            h = student_t.ppf(0.975, len(x) - 1) * se
            cells.append(f"{x.mean():.1f} [{max(0, x.mean() - h):.1f}, {min(100, x.mean() + h):.1f}]")
        print(f"| {label} | {len(per)} | " + " | ".join(cells) + " |")

    if a.ref:
        ref = rows[a.ref]
        print(f"\nPaired t-test, {a.ref} minus each row (mean difference in points, p value):\n")
        print("| vs | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for label, per in rows.items():
            if label == a.ref:
                continue
            if len(per) != len(ref):
                raise SystemExit(f"{label} has {len(per)} seeds, {a.ref} has {len(ref)}")
            cells = []
            for c in cols:
                x, y = np.array([p[c] for p in ref]), np.array([p[c] for p in per])
                d = x - y
                if len(d) < 2:
                    cells.append(f"{d.mean():+.1f}")
                elif np.allclose(d, d[0]):
                    cells.append(f"{d.mean():+.1f} (constant)")
                else:
                    cells.append(f"{d.mean():+.1f} (p={ttest_rel(x, y).pvalue:.3f})")
            print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
