"""Particle groups, batch subsetting, and composition strings for the FK logs."""
from __future__ import annotations

import torch
from mattergen.diffusion.data.batched_data import BatchedData

# MatterGen's D3PM atom-type channel stores the mask state as 101 (dim 101, offset 1)
MASK_TOKEN = 101


def _fk_build_groups(num_atoms, k: int) -> list:
    """Group crystal indices into FK particle groups of size ≤k with EQUAL atom counts
    (required for state copying between particles). Singletons are left ungrouped."""
    na = num_atoms.cpu().tolist()
    by_size: dict = {}
    for idx, n in enumerate(na):
        by_size.setdefault(int(n), []).append(idx)
    groups = []
    for _, idxs in sorted(by_size.items()):
        for g0 in range(0, len(idxs) - 1, k):
            chunk = idxs[g0:g0 + k]
            if len(chunk) >= 2:
                groups.append(chunk)
    return groups


def _subset_batched_pg(batch: "BatchedData", keep: list) -> "BatchedData":
    """Collate a new batch containing only the crystals in `keep` (FK final selection)."""
    from mattergen.common.data.chemgraph import ChemGraph
    from mattergen.common.data.collate import collate
    na = batch.num_atoms.cpu().tolist()
    if isinstance(na, (int, float)):
        na = [int(na)]
    starts = [0]
    for n in na:
        starts.append(starts[-1] + int(n))
    graphs = []
    for b in keep:
        n = int(na[b]); s_, e_ = starts[b], starts[b + 1]
        num = torch.tensor(n)
        graphs.append(ChemGraph(
            pos=batch.pos[s_:e_].clone(),
            cell=batch.cell[b:b+1].clone(),
            atomic_numbers=batch.atomic_numbers[s_:e_].clone(),
            num_atoms=num, num_nodes=num,
        ))
    return collate(graphs)


def _fk_z_symbol(z: int) -> str:
    from pymatgen.core.periodic_table import Element
    try:
        return Element.from_Z(z).symbol
    except Exception:
        return f"Z{z}"


def _fk_formula(anums, mask_token: int | None = None) -> str:
    """Compact formula string from atomic numbers; mask tokens rendered as '?'."""
    counts: dict = {}
    for z in anums:
        z = int(z)
        counts[z] = counts.get(z, 0) + 1
    n_mask = counts.pop(mask_token, 0) if mask_token is not None else 0
    parts = [f"{_fk_z_symbol(z)}{c if c > 1 else ''}" for z, c in sorted(counts.items())]
    if n_mask:
        parts.append(f"?{n_mask if n_mask > 1 else ''}")
    return "".join(parts)
