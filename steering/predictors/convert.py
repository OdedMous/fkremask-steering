"""Conversion of pymatgen Structures to the tensors the ALIGNN predictors take.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from pymatgen.core import Structure


def _structures_to_tensors(
    structures: list[Structure],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Convert pymatgen Structure list to fractional-coord tensors.

    Returns:
        pos          (N_atoms, 3)  fractional coordinates (all structures stacked)
        cell         (N_crystals, 3, 3)  lattice matrices
        atomic_nums  (N_atoms,)    atomic numbers
        num_atoms    (N_crystals,) atoms per crystal
    """
    pos_list, cell_list, anum_list, natom_list = [], [], [], []
    for s in structures:
        frac = torch.tensor(s.frac_coords, dtype=torch.float32)        # (n, 3)
        lat  = torch.tensor(np.array(s.lattice.matrix), dtype=torch.float32)  # (3, 3)
        anums = torch.tensor([site.specie.Z for site in s], dtype=torch.long)
        pos_list.append(frac)
        cell_list.append(lat)
        anum_list.append(anums)
        natom_list.append(len(s))

    return (
        torch.cat(pos_list, dim=0),                             # (N_atoms, 3)
        torch.stack(cell_list, dim=0),                          # (N_crys, 3, 3)
        torch.cat(anum_list, dim=0),                            # (N_atoms,)
        torch.tensor(natom_list, dtype=torch.long),             # (N_crys,)
    )
