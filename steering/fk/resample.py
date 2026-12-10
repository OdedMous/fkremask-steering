"""FK resampling: one selection event over every particle group.

Each group holds the k particles of one prior-bank slot (same atom count). At an event the
reward r of every particle is computed on its Tweedie estimate, and the group is redrawn
multinomially from softmax(r / τ). A slot that draws itself keeps its particle; every other
slot is overwritten with a copy of the particle it drew (positions, atom types, lattice, and the
sampler's running means). The event is logged to `fk_ess_log.json`.
"""
from __future__ import annotations

import numpy as np
import torch

from mattergen.diffusion.data.batched_data import BatchedData
from steering.fk.particles import _fk_formula
from steering.fk.particles import MASK_TOKEN


def _formulas(sampler, batch):
    """Per-particle composition string, grouped like the rewards; '?n' = n masked sites."""
    na = [int(n) for n in batch.num_atoms.cpu().tolist()]
    an = batch.atomic_numbers.cpu().tolist()
    out, off = [], 0
    for n in na:
        out.append(_fk_formula(an[off:off + n], mask_token=MASK_TOKEN))
        off += n
    return [[out[c] for c in g] for g in sampler._fk_groups]


def fk_resample_step(sampler, batch: BatchedData, mean_batch, score, t):
    """Resample every group in proportion to exp(reward / τ). Returns (batch, mean_batch)."""
    r = sampler._fk_rewards(batch, score, t)
    na = batch.num_atoms.cpu().tolist()
    starts = [0]
    for n in na:
        starts.append(starts[-1] + int(n))

    pos, anum, cell = batch.pos.clone(), batch.atomic_numbers.clone(), batch.cell.clone()
    m_pos, m_anum, m_cell = (mean_batch.pos.clone(), mean_batch.atomic_numbers.clone(),
                             mean_batch.cell.clone())
    parents = list(range(len(na)))        # slot -> the slot whose particle it now holds

    tau = max(float(sampler._fk_temp), 1e-6)
    logits = torch.tensor([float(x) / tau for x in r.detach().cpu()], dtype=r.dtype,
                          device=r.device)

    ess_vals, distinct_vals = [], []
    for group in sampler._fk_groups:
        w = torch.softmax(logits[group], dim=0)
        sel = torch.multinomial(w, num_samples=len(group), replacement=True).tolist()
        p = w.to(torch.float64)
        ess_vals.append(float(1.0 / (p * p).sum().clamp_min(1e-300)))
        distinct_vals.append(len(set(sel)))
        survivors = {group[i] for i, j in enumerate(sel) if i == j}
        for dst_pos, src_pos in enumerate(sel):
            dst, src = group[dst_pos], group[src_pos]
            if dst in survivors:
                continue
            ds_, de_ = starts[dst], starts[dst + 1]
            ss_, se_ = starts[src], starts[src + 1]
            if de_ - ds_ != se_ - ss_:    # groups share an atom count; this is a safety net
                continue
            parents[dst] = src
            pos[ds_:de_] = batch.pos[ss_:se_]
            anum[ds_:de_] = batch.atomic_numbers[ss_:se_]
            cell[dst] = batch.cell[src]
            m_pos[ds_:de_] = mean_batch.pos[ss_:se_]
            m_anum[ds_:de_] = mean_batch.atomic_numbers[ss_:se_]
            m_cell[dst] = mean_batch.cell[src]

    # mean band gap of the population before and after this event (fk_bg_traj.json)
    bg = sampler._fk_last_bg
    pre = [float(bg[c]) for g in sampler._fk_groups for c in g]
    post = [float(bg[parents[c]]) for g in sampler._fk_groups for c in g]
    if not hasattr(sampler, "_fk_bg_traj"):
        sampler._fk_bg_traj = []
    sampler._fk_bg_traj.append({
        "t": round(float(t.flatten()[0]), 4),
        "bg_pre_mean": float(np.mean(pre)), "bg_pre_std": float(np.std(pre)),
        "bg_post_mean": float(np.mean(post)), "bg_post_std": float(np.std(post)),
        "sel_diff": float(np.mean(post) - np.mean(pre)),
    })

    t_ev = round(float(t.flatten()[0]), 4)
    formulas = _formulas(sampler, batch)
    if not hasattr(sampler, "_fk_ess_log"):
        sampler._fk_ess_log = []
    sampler._fk_ess_log.append({
        "t": t_ev,
        "mean_ess": sum(ess_vals) / len(ess_vals), "min_ess": min(ess_vals),
        "n_groups": len(ess_vals),
        "rewards": [[round(float(r[c]), 4) for c in g] for g in sampler._fk_groups],
        "bg": [[round(float(bg[c]), 6) for c in g] for g in sampler._fk_groups],
        "formulas": formulas,
        # distinct committed compositions per group (mask sites ignored), 1..k
        "distinct_committed": [len({f.split("?")[0] for f in g}) for g in formulas],
        "distinct": distinct_vals,                       # distinct survivors per group
        "mean_distinct": sum(distinct_vals) / len(distinct_vals),
        "parents": [[g.index(parents[c]) if parents[c] in g else pi
                     for pi, c in enumerate(g)] for g in sampler._fk_groups],
    })
    print(f"  [fk] event t={t_ev}: mean ESS {sum(ess_vals) / len(ess_vals):.2f} "
          f"(min {min(ess_vals):.2f}) over {len(ess_vals)} groups"
          f", mean distinct {sum(distinct_vals) / len(distinct_vals):.2f}")

    batch = batch.replace(pos=pos, atomic_numbers=anum, cell=cell)
    mean_batch = mean_batch.replace(pos=m_pos, atomic_numbers=m_anum, cell=m_cell)
    return batch, mean_batch
