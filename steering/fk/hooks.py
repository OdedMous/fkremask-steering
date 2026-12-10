"""Where FK selection enters MatterGen's denoising loop.

  after_predictor   after every reverse step: run a selection event every `fk_every` steps
                    while t is inside the selection window [fk_t_lo, fk_t_hi].
  on_sample_start   before a batch: particle groups are rebuilt per batch.
  on_sample_end     after the last step: keep the highest-reward particle of every group.
"""
from __future__ import annotations

import torch

from steering.fk.particles import _fk_build_groups, _subset_batched_pg


def after_predictor(sampler, *, batch, mean_batch, score, t, t_scalar, i):
    """Run an FK selection event when one is due. Returns (batch, mean_batch, score)."""
    if sampler._fk_particles > 1 and sampler._fk_every > 0:
        n_crys = batch.num_atoms.shape[0]
        if not sampler._fk_groups or max(m for g in sampler._fk_groups for m in g) >= n_crys:
            sampler._fk_groups = _fk_build_groups(batch.num_atoms, sampler._fk_particles)
            print(f"  [fk] lazy groups (natoms-aware): {n_crys} crystals -> "
                  f"{len(sampler._fk_groups)} groups")
        if i % sampler._fk_every == 0 and sampler._fk_t_lo <= t_scalar <= sampler._fk_t_hi:
            batch, mean_batch = sampler._fk_resample_step(batch, mean_batch, score, t)
    return batch, mean_batch, score


def on_sample_start(sampler):
    """Groups are slot-keyed and slot j is a different crystal in every batch."""
    if sampler._fk_particles > 1:
        sampler._fk_groups = None


def on_sample_end(sampler, result):
    """Final selection: one winner per group (argmax reward on the final, unrelaxed structure).

    With --fk-keep-all the winners are computed and recorded exactly as above but not applied: all
    k particles are returned, group-major (frame g*k + j is particle j of crystal g), so the final
    pick can be made after relaxation instead (scripts/fk_pick.sh, the paper's rule)."""
    if sampler._fk_particles > 1 and sampler._fk_groups:
        final_batch, final_mean = result[0], result[1]
        t0 = torch.full((final_batch.num_atoms.shape[0],), 1e-3,
                        device=final_batch.pos.device)
        # the sampler's own loop runs under no_grad; this hook runs after it returns
        with torch.no_grad():
            score0 = sampler._score_fn(final_batch, t0)
            r = sampler._fk_rewards(final_batch, score0, t0)
        groups = sampler._fk_groups
        if not hasattr(sampler, "_fk_final_log"):
            sampler._fk_final_log = []
        sampler._fk_final_log.append({"reward": [[round(float(r[c]), 4) for c in g]
                                                 for g in groups],
                                      "tau": float(sampler._fk_temp)})
        keep = [g[int(r[g].argmax())] for g in groups]
        print(f"  [fk] final selection: keeping {len(keep)} winners "
              f"(mean reward {r[keep].mean():.3f} vs all {r.mean():.3f})")
        if sampler._fk_keep_all:
            sampler._fk_keep_all_log.append({
                "group_sizes": [len(g) for g in groups],
                "winner_local": [int(i) for i in keep],
                "reward": [float(x) for x in r.detach().cpu().tolist()],
            })
            print(f"  [fk] --fk-keep-all: returning all {int(final_batch.num_atoms.shape[0])} "
                  f"particles; the {len(keep)} winners are recorded, not applied")
            return result
        dev = final_batch.pos.device
        result = (_subset_batched_pg(final_batch, keep).to(dev),
                  _subset_batched_pg(final_mean, keep).to(dev))
    return result
