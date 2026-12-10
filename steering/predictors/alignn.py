"""ALIGNN property predictors, applied to batches of (possibly noisy) crystals.

`predict_differentiable` builds each crystal's ALIGNN graph topology (neighbour list and
periodic images) from detached inputs, then recomputes the bond vectors and bond angles from
`pos` and `cell` so the prediction is a differentiable function of them, and runs one batched
forward pass. FK-ReMask only needs the values (it calls it under no_grad).

Crystals whose cell is degenerate, or whose graph build fails or exceeds the wall-clock
watchdog (ALIGNN_GRAPH_TIMEOUT seconds), are skipped and predicted as 0. Tweedie estimates at
high noise can be degenerate enough to make JARVIS's neighbour search recurse indefinitely.
Because the watchdog is wall-clock, heavy CPU load can change which crystals it skips.

Models: `mp_gappbe_alignn` (Materials Project PBE band gap) for the band gap, and any model of
the ALIGNN zoo by name for other properties (e.g. jv_bulk_modulus_kv_alignn, jv_slme_alignn,
jv_avg_hole_mass_alignn). Checkpoints download to $ATOMGPTLAB_CACHE (ALIGNN's default when unset).
"""
from __future__ import annotations

import os
import signal
from contextlib import contextmanager

import dgl
import torch
from torch import Tensor

from jarvis.core.atoms import Atoms as JarvisAtoms
from alignn.pretrained import get_figshare_model
from alignn.graphs import Graph

_GRAPH_TIMEOUT = float(os.environ.get("ALIGNN_GRAPH_TIMEOUT", "2.5"))

MODEL_NAME = "mp_gappbe_alignn"
CUTOFF = 8.0
MAX_NEIGHBORS = 12

_PT = {i: s for i, s in enumerate([
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
])}

# Graph topology keyed on (positions, cell, atom types): several property models scoring the
# same x̂0 at one selection event reuse the first one's graphs. Size-capped.
_TOPO_CACHE: dict = {}


@contextmanager
def _time_limit(seconds: float):
    """Wall-clock cap on a block via SIGALRM (main thread only); `seconds <= 0` disables it."""
    if seconds <= 0:
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError("alignn graph build timed out")
    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class AlignNBandGapPredictor:
    """A pretrained ALIGNN model (default: the MP PBE band gap, in eV)."""

    def __init__(self, model_name: str = MODEL_NAME, device: torch.device | None = None):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available()
                                 else torch.device("cpu"))
        self.model = get_figshare_model(model_name).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._skip_counts: dict[int, int] = {}      # position in batch -> times skipped
        self._guidance_calls: int = 0

    def reset_skip_log(self) -> None:
        self._skip_counts = {}
        self._guidance_calls = 0

    def print_skip_summary(self) -> None:
        if not self._guidance_calls:
            return
        skipped = {i: c for i, c in self._skip_counts.items() if c > 0}
        if not skipped:
            print(f"  [alignn] No degenerate-cell skips across {self._guidance_calls} calls.")
        else:
            print(f"  [alignn] Degenerate-cell skips over {self._guidance_calls} calls: "
                  f"{sum(skipped.values())} structure-calls skipped")
        if getattr(self, "_timeout_skips", 0):
            print(f"  [alignn] {self._timeout_skips} of those were watchdog timeouts at "
                  f"ALIGNN_GRAPH_TIMEOUT={_GRAPH_TIMEOUT:g}s")

    def predict_differentiable(self, pos: Tensor, cell: Tensor, atomic_numbers: Tensor,
                               num_atoms: Tensor) -> Tensor:
        """Predictions (n_crystals,) from fractional `pos` (n_atoms, 3), `cell` (n_crystals, 3, 3),
        `atomic_numbers` (n_atoms,) and `num_atoms` (n_crystals,)."""
        batch_idx = torch.repeat_interleave(
            torch.arange(num_atoms.shape[0], device=num_atoms.device), num_atoms)
        n_crystals = num_atoms.shape[0]
        pos_np = pos.detach().cpu().numpy()
        cell_np = cell.detach().cpu().numpy()
        anum_np = atomic_numbers.detach().cpu().numpy()
        structures = []
        for i in range(n_crystals):
            mask = (batch_idx.cpu() == i).numpy()
            structures.append(JarvisAtoms(
                lattice_mat=cell_np[i], coords=pos_np[mask],
                elements=[_PT[int(z)] for z in anum_np[mask]], cartesian=False))

        self._guidance_calls += 1
        atom_offset = 0
        MIN_CELL_VOL = 1.0            # Å^3
        MIN_LATTICE_A = CUTOFF / 5    # 1.6 Å; shorter edges can make JARVIS recurse
        MAX_LATTICE_A = 30.0          # Å; elongated cells trigger JARVIS cutoff doubling

        valid_indices: list[int] = []
        valid_gs: list = []
        valid_lgs: list = []
        valid_rs: list[Tensor] = []
        valid_cos: list[Tensor] = []
        skipped: dict[int, Tensor] = {}

        for i, atoms in enumerate(structures):
            n = int(num_atoms[i].item())
            atom_start = atom_offset
            pos_i = pos[atom_start: atom_start + n]
            cell_i = cell[i]
            atom_offset += n

            cell_vol = abs(torch.det(cell_i).item())
            lens = [cell_i[j].norm().item() for j in range(3)]
            if cell_vol < MIN_CELL_VOL or min(lens) < MIN_LATTICE_A or max(lens) > MAX_LATTICE_A:
                self._skip_counts[i] = self._skip_counts.get(i, 0) + 1
                skipped[i] = torch.zeros(1, dtype=pos_i.dtype, device=self.device).squeeze()
                continue

            key = (pos_i.detach().cpu().numpy().tobytes(), cell_i.detach().cpu().numpy().tobytes(),
                   anum_np[atom_start: atom_start + n].tobytes())
            cached = _TOPO_CACHE.get(key)
            try:
                if cached is not None:
                    g, lg = cached
                else:
                    with _time_limit(_GRAPH_TIMEOUT):
                        g, lg = Graph.atom_dgl_multigraph(
                            atoms, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS)
                    if len(_TOPO_CACHE) > 1024:
                        _TOPO_CACHE.clear()
                    _TOPO_CACHE[key] = (g, lg)
            except TimeoutError:
                self._timeout_skips = getattr(self, "_timeout_skips", 0) + 1
                self._skip_counts[i] = self._skip_counts.get(i, 0) + 1
                skipped[i] = torch.zeros(1, dtype=pos_i.dtype, device=self.device).squeeze()
                continue
            except Exception:
                self._skip_counts[i] = self._skip_counts.get(i, 0) + 1
                skipped[i] = torch.zeros(1, dtype=pos_i.dtype, device=self.device).squeeze()
                continue

            # ALIGNN stores edges in (forward, reverse) pairs that share one image vector, so the
            # forward bonds are recomputed and the reverse ones are their negation.
            src, dst = g.edges()
            images = g.edata['images'].float()
            n_edges = g.num_edges()
            even_idx = torch.arange(0, n_edges, 2)
            r_fwd = (pos_i[dst[even_idx]] - pos_i[src[even_idx]] + images[even_idx]) @ cell_i
            r = torch.stack([r_fwd, -r_fwd], dim=1).reshape(n_edges, 3)

            # bond angles, as ALIGNN defines them: cos = (-r_src . r_dst) / (|r_src| |r_dst|)
            lg_src, lg_dst = lg.edges()
            r_src = r[lg_src.to(r.device)]
            r_dst = r[lg_dst.to(r.device)]
            cos_angles = ((-r_src * r_dst).sum(dim=-1) / (
                r_src.norm(dim=-1).clamp(min=1e-8) * r_dst.norm(dim=-1).clamp(min=1e-8)
            )).clamp(-1, 1)

            valid_indices.append(i)
            valid_gs.append(g)
            valid_lgs.append(lg)
            valid_rs.append(r)
            valid_cos.append(cos_angles)

        if valid_gs:
            g_batch = dgl.batch(valid_gs).to(self.device)
            lg_batch = dgl.batch(valid_lgs).to(self.device)
            g_batch.edata['r'] = torch.cat(valid_rs).to(self.device)
            lg_batch.edata['h'] = torch.cat(valid_cos).to(self.device)
            batch_out = self.model([g_batch, lg_batch, torch.zeros(3, 3, device=self.device)])
            if isinstance(batch_out, dict):
                batch_out = batch_out["out"]
            batch_out = batch_out.reshape(-1)
            valid_out = {idx: batch_out[j] for j, idx in enumerate(valid_indices)}
        else:
            valid_out = {}

        return torch.stack([skipped[i] if i in skipped else valid_out[i]
                            for i in range(n_crystals)])


class AlignNPropertyPredictor(AlignNBandGapPredictor):
    """Any model of the pretrained ALIGNN zoo, by name (e.g. jv_bulk_modulus_kv_alignn).

    jv_* models are trained on JARVIS-DFT (OptB88vdW), not on the Materials Project.
    """

    def __init__(self, model_name: str, device: torch.device | None = None):
        super().__init__(model_name, device)
