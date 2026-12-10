"""`steering-generate`: generate crystals with MatterGen, CFG, or FK-ReMask.

Every method starts from the same prior bank, so crystal i starts from the same atom count and
noise under every method:

  MatterGen       steering-generate --checkpoint mattergen_base --prior-bank BANK ...
  CFG             ... --checkpoint dft_band_gap --cfg-guidance-factor 2.0 --cfg-property dft_band_gap:2.4
  FK-ReMask       ... --fk-particles 8 --target-bg 2.4 --remask-mode remdm --remdm-sigma 0.1 ...
  CFG + FK-ReMask both sets of flags

scripts/generate.sh holds the exact argument lists of every run in the paper. Outputs, in
--output-dir: generated_crystals.extxyz (and _cif.zip), timing.json, run_manifest.json and, for
FK runs, objectives.json, fk_ess_log.json and fk_bg_traj.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ANALYTIC_PROPS = ("novelty", "smact_valid")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = p.add_argument_group("model and initial state")
    g.add_argument("--checkpoint", required=True,
                   help="MatterGen model name (mattergen_base, dft_band_gap, ml_bulk_modulus) or path")
    g.add_argument("--prior-bank", required=True, metavar="BANK.npz",
                   help="Prior bank (data/prior_bank_512x32*.npz): atom count of slot i and the "
                        "prior noise of particle j of slot i")
    g.add_argument("--prior-bank-particle", type=int, default=0, metavar="J",
                   help="Read particles J..J+k-1 of each slot. Best-of-N candidate J uses J.")
    g.add_argument("--seeds-offset", type=int, default=0, help="First prior-bank slot of this run")
    g.add_argument("--batch-size", type=int, default=8, help="Slots per batch")
    g.add_argument("--num-batches", type=int, default=1)
    g.add_argument("--seed", type=int, default=None, help="torch/numpy/python seed")
    g.add_argument("--force-denoising-steps", type=int, default=None,
                   help="Shorten the schedule to N steps (smoke tests only)")
    g.add_argument("--output-dir", default="runs/out")

    g = p.add_argument_group("classifier-free guidance")
    g.add_argument("--cfg-guidance-factor", type=float, default=None)
    g.add_argument("--cfg-property", action="append", default=None, metavar="NAME:VALUE",
                   help="Property to condition on, e.g. dft_band_gap:2.4 (needs the matching "
                        "--checkpoint)")

    g = p.add_argument_group("FK selection")
    g.add_argument("--fk-particles", type=int, default=1, help="Particles per slot k (1 = off)")
    g.add_argument("--fk-every", type=int, default=20, help="Steps between selection events")
    g.add_argument("--fk-temp", type=float, default=0.2, help="Softmax temperature τ")
    g.add_argument("--fk-t-lo", type=float, default=0.0, help="Selection window, lower end in t")
    g.add_argument("--fk-t-hi", type=float, default=0.7, help="Selection window, upper end in t")
    g.add_argument("--target-bg", type=float, default=None, help="Band-gap target (eV)")
    g.add_argument("--fk-lambda-bg", type=float, default=1.0, help="Weight of the band-gap term")
    g.add_argument("--fk-keep-all", action="store_true",
                   help="Write all k final particles of every slot (frame i*k + j is particle j of "
                        "slot i) instead of the reward winner on the unrelaxed structures, which "
                        "is recorded in fk_keep_all.json. The paper's final pick, the best "
                        "particle after relaxation, is then made by scripts/fk_pick.sh.")
    g.add_argument("--fk-prop", action="append", default=None,
                   metavar="MODEL:TARGET:SCALE:LAMBDA[:GAPFLOOR:PENALTY]",
                   help="Add the reward term -LAMBDA*|v-TARGET|/SCALE (repeatable). MODEL is an "
                        "ALIGNN model name (e.g. jv_bulk_modulus_kv_alignn) or novelty / "
                        "smact_valid. With GAPFLOOR:PENALTY the term is -PENALTY whenever the "
                        "predicted band gap is below GAPFLOOR.")

    g = p.add_argument_group("re-masking")
    g.add_argument("--remask-mode", choices=["remdm"], default=None,
                   help="remdm = ReMDM remasking kernel for atom types (default: off)")
    g.add_argument("--remdm-sigma", type=float, default=0.0, help="Remasking probability σ")
    g.add_argument("--remask-schedule", choices=["loop", "const", "linear"], default="loop",
                   help="loop = σ inside --remask-window only")
    g.add_argument("--remask-window", default="0.05,0.60", help="'LO,HI' in t")
    return p.parse_args()


def _parse_cfg_property(raw: list[str] | None, factor: float | None):
    if not raw:
        return None
    from mattergen.common.utils.globals import PROPERTY_SOURCE_IDS
    if factor is None:
        raise SystemExit("--cfg-property requires --cfg-guidance-factor")
    pairs = []
    for item in raw:
        if ":" not in item:
            raise SystemExit("--cfg-property must be NAME:VALUE, e.g. dft_band_gap:2.4")
        name, val = item.rsplit(":", 1)
        if name not in PROPERTY_SOURCE_IDS:
            raise SystemExit(f"--cfg-property: unknown property {name!r}")
        pairs.append((name, float(val)))
    return tuple(pairs)


def _parse_fk_props(raw: list[str] | None):
    """--fk-prop specs -> ([(model, target, scale, λ, gap_floor, penalty)], [predictor|None])."""
    specs, predictors = [], []
    for item in raw or []:
        parts = item.split(":")
        if len(parts) not in (4, 6):
            raise SystemExit(f"--fk-prop expects MODEL:TARGET:SCALE:LAMBDA[:GAPFLOOR:PENALTY], "
                             f"got {item!r}")
        model, tgt, scale, lam = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        floor, penalty = (float(parts[4]), float(parts[5])) if len(parts) == 6 else (None, None)
        if scale <= 0 or (penalty is not None and penalty <= 0):
            raise SystemExit(f"--fk-prop: SCALE and PENALTY must be > 0, got {item!r}")
        specs.append((model, tgt, scale, lam, floor, penalty))
        if model == "novelty":
            from steering.predictors.novelty import load_reference_formulas
            load_reference_formulas()
            predictors.append(None)
        elif model == "smact_valid":
            from steering.predictors.validity import smact_self_check
            smact_self_check()
            predictors.append(None)
        else:
            from steering.predictors.alignn import AlignNPropertyPredictor
            predictors.append(AlignNPropertyPredictor(model))
        print(f"  [fk-prop] {model}: target={tgt} scale={scale} lambda={lam}"
              + (f" gate=bg>={floor} penalty={penalty}" if floor is not None else ""))
    return specs, predictors


def _shape_batches(bank, offset: int, batch_size: int, num_batches: int, cfg_property):
    """One collated batch of empty crystals per batch, with the prior bank's atom counts (and
    the CFG condition, when there is one; the sampler carries it onto every particle)."""
    import torch
    from mattergen.common.data.chemgraph import ChemGraph
    from mattergen.common.data.collate import collate
    from mattergen.common.data.transform import SetProperty
    transforms = [SetProperty(n, v) for n, v in (cfg_property or ())]

    def shape(n_atoms):
        na = torch.tensor(n_atoms)
        g = ChemGraph(pos=torch.zeros(n_atoms, 3), cell=torch.eye(3).unsqueeze(0),
                      atomic_numbers=torch.ones(n_atoms, dtype=torch.long),
                      num_atoms=na, num_nodes=na)
        for tf in transforms:
            g = tf(g)
        return g

    return [collate([shape(bank.num_atoms(offset + b * batch_size + i)) for i in range(batch_size)])
            for b in range(num_batches)]


def main() -> None:
    args = _parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fk = args.fk_particles > 1
    if fk and args.target_bg is None:
        raise SystemExit("--fk-particles > 1 needs --target-bg")
    cfg_property = _parse_cfg_property(args.cfg_property, args.cfg_guidance_factor)
    specs, prop_predictors = _parse_fk_props(args.fk_prop)

    from steering.sampler.prior_bank import PriorBank
    bank = PriorBank(args.prior_bank)
    bank.check_checkpoint(args.checkpoint)
    n_total = args.batch_size * args.num_batches
    if args.seeds_offset + n_total > bank.n:
        raise SystemExit(f"the prior bank has {bank.n} slots; this run needs "
                         f"{args.seeds_offset + n_total}")
    if args.prior_bank_particle + args.fk_particles > bank.k_max:
        raise SystemExit(f"--prior-bank-particle + --fk-particles exceeds the bank's "
                         f"k_max={bank.k_max}")
    shape_batches = _shape_batches(bank, args.seeds_offset, args.batch_size, args.num_batches,
                                   cfg_property)

    predictor = None
    if fk:
        from steering.predictors.alignn import AlignNBandGapPredictor
        predictor = AlignNBandGapPredictor()
        objectives = [{"model": "bg", "target": float(args.target_bg), "tol": 0.1,
                       "role": "fk_reward"}]
        objectives += [{"model": s[0], "target": s[1], "tol": None, "scale": s[2], "lambda": s[3],
                        "gap_floor": s[4], "penalty": s[5], "role": "fk_reward"} for s in specs]
        (out / "objectives.json").write_text(json.dumps({"objectives": objectives}, indent=2))

    from steering.sampler.fk import patch_sampler

    def patch_fn(base):
        return patch_sampler(
            base, shape_batches=shape_batches, prior_bank=bank, bank_offset=args.seeds_offset,
            bank_j0=args.prior_bank_particle, target_bg=args.target_bg, predictor=predictor,
            fk_lambda_bg=args.fk_lambda_bg, fk_prop_specs=specs,
            fk_prop_predictors=prop_predictors, fk_particles=args.fk_particles,
            fk_every=args.fk_every, fk_temp=args.fk_temp, fk_t_lo=args.fk_t_lo,
            fk_t_hi=args.fk_t_hi, remask_mode=args.remask_mode, remdm_sigma=args.remdm_sigma,
            remask_schedule=args.remask_schedule, remask_window=args.remask_window,
            fk_keep_all=args.fk_keep_all)

    from steering.cli.run import _run_with_patched_sampler
    t0 = time.perf_counter()
    structures, sampler = _run_with_patched_sampler(
        args.checkpoint, args.batch_size, args.num_batches, out, patch_fn,
        force_denoising_steps=args.force_denoising_steps,
        cfg_guidance_factor=args.cfg_guidance_factor, cfg_property=cfg_property, seed=args.seed)
    elapsed = time.perf_counter() - t0

    if getattr(sampler, "_fk_bg_traj", None):
        with open(out / "fk_bg_traj.json", "w") as f:
            json.dump({"target_bg": args.target_bg, "events": sampler._fk_bg_traj}, f, indent=1)
    if getattr(sampler, "_fk_ess_log", None):
        with open(out / "fk_ess_log.json", "w") as f:
            json.dump({"k": args.fk_particles, "fk_temp": args.fk_temp, "selection": "multinomial",
                       "events": sampler._fk_ess_log,
                       "final": getattr(sampler, "_fk_final_log", None)}, f)
        print(f"[fk] event log ({len(sampler._fk_ess_log)} events) saved to "
              f"{out / 'fk_ess_log.json'}")

    if getattr(sampler, "_fk_keep_all", False):
        # winners as indices into this run's frames (batches are written in order)
        off, win, rew, grp = 0, [], [], []
        for b in sampler._fk_keep_all_log:
            win += [off + i for i in b["winner_local"]]
            rew += b["reward"]
            grp += b["group_sizes"]
            off += sum(b["group_sizes"])
        with open(out / "fk_keep_all.json", "w") as f:
            json.dump({"k": args.fk_particles, "n_groups": len(win), "n_frames": off,
                       "group_sizes": grp, "stock_winner_idx": win, "final_reward": rew}, f)

    n = len(structures)
    with open(out / "timing.json", "w") as f:
        json.dump({"total_gen_time_seconds": elapsed, "n_structures": n,
                   "avg_sec_per_structure": elapsed / n if n else None}, f, indent=2)
    env = {k: v for k, v in os.environ.items()
           if k in ("ALIGNN_GRAPH_TIMEOUT", "FK_NOVELTY_INDEX", "CUDA_VISIBLE_DEVICES")}
    with open(out / "run_manifest.json", "w") as f:
        json.dump({"argv": sys.argv, "env": env, "cwd": os.getcwd(), "n_structures": n,
                   "elapsed_s": elapsed}, f, indent=2)


if __name__ == "__main__":
    main()
