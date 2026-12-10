"""FK-ReMask reward, computed on the Tweedie estimate x̂0 of every particle.

    r = λ_bg · r_bg  +  Σ_props λ_p · r_p

  r_bg = -|BG(x̂0) - target| / s_bg                   (ALIGNN mp_gappbe band gap)
  r_p  = -|v_p(x̂0) - target_p| / s_p                  (--fk-prop MODEL:TARGET:SCALE:LAMBDA)

A --fk-prop spec may carry a band-gap gate (MODEL:TARGET:SCALE:LAMBDA:GAPFLOOR:PENALTY): below
the floor the term is -PENALTY. Effective mass and SLME are undefined for metals, and an ungated
minimisation reward would otherwise select for metallicity.

Masked atom sites are imputed with the argmax of the denoiser's atom-type logits before scoring.
Terms with zero weight are skipped, and the sum is formed in the order above: float addition is
not associative, so reordering it changes the selected crystals.
"""
from __future__ import annotations

import torch
from torch import Tensor

from mattergen.diffusion.data.batched_data import BatchedData
from steering.sampler.tweedie import tweedie_pos, tweedie_cell
from steering.fk.particles import MASK_TOKEN


def bg_reward(bg, target: float, scale: float = 1.0):
    """-|BG - target| / scale, written as a multiplication by the reciprocal.

    `-|d| * (1/s)` and `-|d| / s` differ in the last bit for ~16% of inputs, and one flipped
    selection event changes every crystal downstream, so the form is fixed.
    """
    return -((bg - float(target)).abs() * (1.0 / float(scale)))


def fk_rewards(sampler, batch: BatchedData, score, t) -> Tensor:
    """Per-particle FK reward, shape (n_crystals,), on CPU."""
    sde_pos = sampler._multi_corruption.sdes["pos"]
    sde_cell = sampler._multi_corruption.sdes["cell"]
    bidx = sampler._multi_corruption._get_batch_indices(batch).get("pos")
    x0_pos = tweedie_pos(batch.pos, score.pos.detach(), sde_pos, t, bidx, batch)
    x0_cell = tweedie_cell(batch.cell, score.cell.detach(), sde_cell, t, batch)
    logits = score.atomic_numbers.detach()
    anum = batch.atomic_numbers
    anum_eff = torch.where(anum == MASK_TOKEN, logits[:, :100].argmax(-1) + 1, anum)
    args = (x0_pos.cpu(), x0_cell.cpu(), anum_eff.cpu(), batch.num_atoms.cpu())

    specs = sampler._fk_prop_specs
    lam_bg = float(sampler._fk_lambda_bg)
    # the band gap is also needed when a property term is gated on it
    if lam_bg > 0 or any(len(s) > 4 and s[4] is not None for s in specs):
        with torch.no_grad():
            bg = sampler._predictor.predict_differentiable(*args).detach().cpu()
        r_bg = bg_reward(bg, sampler._target_bg)
    else:
        bg = torch.zeros(int(batch.num_atoms.shape[0]), dtype=torch.float32)
        r_bg = torch.zeros_like(bg)
    sampler._fk_last_bg = bg              # logged per selection event (fk_ess_log.json)

    terms = [(lam_bg, r_bg)]
    for spec, pred in zip(specs, sampler._fk_prop_predictors):
        model, tgt, scale, lam = spec[0], spec[1], spec[2], spec[3]
        gap_floor = spec[4] if len(spec) > 4 else None
        penalty = spec[5] if len(spec) > 5 else None
        if lam <= 0:
            continue
        with torch.no_grad():
            if model == "novelty":            # 1 if the composition is absent from the reference set
                from steering.predictors.novelty import compute_composition_novelty
                v = compute_composition_novelty(anum_eff.cpu(), batch.num_atoms.cpu())
            elif model == "smact_valid":      # 1 if the composition passes the SMACT check
                from steering.predictors.validity import compute_smact_validity
                v = compute_smact_validity(anum_eff.cpu(), batch.num_atoms.cpu())
            else:                             # an ALIGNN property model
                v = pred.predict_differentiable(*args).detach().cpu()
        r_p = -(v - float(tgt)).abs() / float(scale)
        if gap_floor is not None:
            gapped = bg.to(r_p.device) >= float(gap_floor)
            r_p = torch.where(gapped, r_p, torch.full_like(r_p, -abs(float(penalty))))
        terms.append((float(lam), r_p))

    r = torch.zeros_like(r_bg)
    for w, v in terms:
        if w > 0:
            r = r + w * v
    return r
