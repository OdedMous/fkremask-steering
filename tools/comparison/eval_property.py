#!/usr/bin/env python3
"""Generic property evaluation — the multi-objective sibling of eval_bandgap.py.

Scores generated structures with an ALIGNN model (or composition novelty or SMACT validity) and writes
    <run>/prop_<model>_metrics_{raw,relaxed}.json
with the same shape as band_gap_metrics_*.json, so a table can combine any number of
objectives without a per-property code path.

    python tools/comparison/eval_property.py \
        --structures-path ARM/mg_relaxed.extxyz \
        --prop-model jv_bulk_modulus_kv_alignn --target 150 --tol 15

TOL is the on-target window in the property's own units and is REQUIRED: "within +-0.1" is
meaningful for a band gap in eV and meaningless for a critical temperature in K. The reported
`frac_within` uses it, and it is the number that feeds the joint stable-and-on-target metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_bandgap import load_structures  # noqa: E402
from steering.predictors.convert import _structures_to_tensors  # noqa: E402


# Band-gap aliases. eval_bandgap.py is a thin wrapper around this file, so there is one evaluator.
BG_ALIASES = {"bg", "band_gap", "bandgap", "alignn"}


def predict(structures: list[Structure], model: str, chunk: int = 256) -> list[float]:
    out: list[float] = []
    predictor = None
    if model in BG_ALIASES:
        from steering.predictors.alignn import AlignNBandGapPredictor
        predictor = AlignNBandGapPredictor()
    elif model not in ("novelty", "smact_valid"):
        from steering.predictors.alignn import AlignNPropertyPredictor
        predictor = AlignNPropertyPredictor(model)
    for i in range(0, len(structures), chunk):
        pos, cell, anums, natoms = _structures_to_tensors(structures[i:i + chunk])
        with torch.no_grad():
            if model == "novelty":
                # the reduced composition is absent from the reference set (1) or present (0):
                # the same function the FK term calls. Not the evaluator's structure novelty.
                from steering.predictors.novelty import compute_composition_novelty
                preds = compute_composition_novelty(anums, natoms)
            elif model == "smact_valid":
                # SMACT composition validity (1 pass / 0 fail): the function the FK term
                # --fk-prop smact_valid:1:1:L calls, so a pick can use the same reward.
                from steering.predictors.validity import compute_smact_validity
                preds = compute_smact_validity(anums, natoms)
            else:
                preds = predictor.predict_differentiable(pos, cell, anums, natoms)
        out.extend(preds.tolist())
    return out


def compute_metrics(values: list[float], target: float, tol: float, model: str,
                    gate: np.ndarray | None = None, reject_below: float | None = None) -> dict:
    """Per-structure property metrics, with two corrections to the naive window.

    `frac_within` was |v - target| <= tol, which is right for a two-sided target (a band gap of
    2.4 +- 0.1) and WRONG for two cases we actually run:

    * A **one-sided** objective. Hole effective mass is minimised against target 0, and
      |v - 0| <= tol scores a PREDICTED NEGATIVE MASS as on-target -- physically impossible, and
      precisely the degenerate solution an unconstrained minimisation reward converges to
      (the ungated rejection baseline reaches a median of -0.010). `reject_below` excludes them.
    * A property with a **domain of definition**. Effective mass is band curvature, so it is
      undefined for a gapless structure, yet the predictor returns a small number anyway. The
      metric must therefore carry the same gate the reward carries, or a metal counts as the
      lightest-hole material in the set. `gate` is a per-structure boolean mask of admissibility.

    Without these, `frac_within` measures something the paper does not claim.
    """
    v = np.array(values, dtype=float)
    err = np.abs(v - target)
    ok = err <= tol
    if reject_below is not None:
        ok &= v >= reject_below
    if gate is not None:
        ok &= gate[: len(v)]
    out = {
        "prop_model": model,
        "target": target,
        "tol": tol,
        "n_structures": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std()),
        "mae": float(err.mean()),
        "frac_within": float(ok.mean()),
        "values": [float(x) for x in v],
    }
    if reject_below is not None:
        out["reject_below"] = reject_below
        out["frac_below_floor"] = float((v < reject_below).mean())
    if gate is not None:
        out["frac_gate_passed"] = float(gate[: len(v)].mean())
        out["frac_within_ungated"] = float((err <= tol).mean())
    return out


def load_gate(gate_json: str | None, gate_min: float | None, n: int) -> np.ndarray | None:
    """Admissibility mask from an already-scored property file (e.g. band_gap_metrics_relaxed).

    Reads a sibling JSON rather than re-running a second predictor, so the gate is exactly the
    band gap the rest of the pipeline reports.
    """
    if not gate_json or gate_min is None:
        return None
    j = json.load(open(gate_json))
    g = np.asarray(j.get("band_gaps") or j["values"], dtype=float)
    if len(g) < n:
        raise SystemExit(f"gate file has {len(g)} values, need {n}: {gate_json}")
    return g[:n] >= gate_min


def main() -> None:
    p = argparse.ArgumentParser(description="Generic property evaluation")
    p.add_argument("--structures-path", required=True, type=Path)
    p.add_argument("--prop-model", required=True,
                   help="ALIGNN model name (e.g. jv_bulk_modulus_kv_alignn), 'alignn' for the "
                        "band gap, 'novelty' or 'smact_valid'")
    p.add_argument("--target", required=True, type=float)
    p.add_argument("--tol", required=True, type=float,
                   help="on-target window in the property's own units (no default: eV tolerances "
                        "do not transfer to K or g/cm^3)")
    p.add_argument("--output", default=None, type=Path)
    p.add_argument("--gate-json", default=None,
                   help="Path to an already-scored property JSON (e.g. band_gap_metrics_relaxed.json) "
                        "used as a domain gate; pair with --gate-min. A structure failing the gate "
                        "is never on-target, matching the gate the FK reward carries.")
    p.add_argument("--gate-min", default=None, type=float,
                   help="Minimum gate value for a structure to be admissible (e.g. 0.5 eV).")
    p.add_argument("--reject-below", default=None, type=float,
                   help="Values below this are physically impossible and never on-target "
                        "(e.g. 0 for an effective mass). Use for one-sided objectives.")
    a = p.parse_args()

    structures = load_structures(a.structures_path)
    print(f"{len(structures)} structures from {a.structures_path}")
    values = predict(structures, a.prop_model)
    gate = load_gate(a.gate_json, a.gate_min, len(values))
    m = compute_metrics(values, a.target, a.tol, a.prop_model,
                        gate=gate, reject_below=a.reject_below)
    if a.prop_model in BG_ALIASES:
        # the band-gap key names (target_bg, mean_bg, ...) that band_gap_metrics_*.json carries
        m.update({"target_bg": a.target, "mean_bg": m["mean"], "median_bg": m["median"],
                  "std_bg": m["std"], f"frac_within_{a.tol}_eV": m["frac_within"],
                  "frac_within_0.1_eV": m["frac_within"] if abs(a.tol - 0.1) < 1e-9 else None,
                  "band_gaps": m["values"]})

    if a.output:
        out = a.output
    else:
        suffix = "_relaxed" if "relax" in a.structures_path.name else "_raw"
        parent = a.structures_path.parent if a.structures_path.is_file() else a.structures_path
        stem = ("band_gap_metrics" if a.prop_model in BG_ALIASES
                else f"prop_{a.prop_model}_metrics")
        out = parent / f"{stem}{suffix}.json"
    out.write_text(json.dumps(m, indent=2))
    extra = ""
    if "frac_within_ungated" in m:
        extra += f"  (ungated {100*m['frac_within_ungated']:.1f}%, gate passed "\
                 f"{100*m['frac_gate_passed']:.1f}%)"
    if "frac_below_floor" in m:
        extra += f"  (below floor {100*m['frac_below_floor']:.1f}%)"
    print(f"  {a.prop_model}: mean {m['mean']:.3f}  MAE {m['mae']:.3f}  "
          f"on-target = {100*m['frac_within']:.1f}%{extra}  ->  {out}")


if __name__ == "__main__":
    main()
