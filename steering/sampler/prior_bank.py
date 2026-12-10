"""The initial condition of every crystal as a function of its index (the prior bank).

PyTorch draws from one random stream, so the noise a crystal starts from normally depends on how
many numbers were drawn before it (on k, on atom counts, on batch order). Two methods run with
the same --seed therefore do not start crystal i from the same noise. Here the draw is keyed on
the slot instead: `prior_state(i, j)` is a pure function of (base_seed, i, j). The atom count
depends on i alone, so the k particles of slot i share it (FK requires equal atom counts), and the
noise depends on (i, j). Every method in the paper reads the same bank, so crystal i of every run
starts from the same atom count and noise (particle 0 for single-sample methods, particles 0..k-1
for FK and for the k candidates of Best-of-N).

The noise is drawn with MatterGen's own `prior_sampling` under a seeded fork of the RNG, on CPU
(CUDA's RNG is not bitwise-stable across devices). The atom count is drawn by inverting the CDF of
MatterGen's NUM_ATOMS_DISTRIBUTIONS. tools/seeds/make_prior_seed_bank.py writes a bank to disk;
data/ holds the three banks used in the paper (one per seed).
"""
from __future__ import annotations

import hashlib

import torch

KEY_VERSION = 1          # bump ONLY with intent: changing it changes every slot in every bank.


def slot_key(base_seed: int, tag: str, *idx: int) -> int:
    """A 63-bit seed from (base, tag, indices). blake2b, not arithmetic mixing.

    `tag` separates the streams. Without it `key(base, i)` for the atom count and
    `key(base, i, 0)` for that slot's noise can coincide under a linear mix, silently
    correlating a structure's size with its noise.
    """
    payload = repr((KEY_VERSION, int(base_seed), tag, tuple(int(v) for v in idx))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % (2**63 - 1)


def draw_num_atoms(i: int, base_seed: int, distribution: dict[int, float]) -> int:
    """N_i by inverse CDF of P(N). Depends on i only, so a group's k particles share it."""
    counts = sorted(distribution)
    cum, total = [], 0.0
    for n in counts:
        total += distribution[n]
        cum.append(total)
    g = torch.Generator(device="cpu").manual_seed(slot_key(base_seed, "num_atoms", i))
    u = float(torch.rand((), generator=g)) * total          # total, not 1.0: tolerate rounding
    for n, c in zip(counts, cum):
        if u < c:
            return int(n)
    return int(counts[-1])


def _one_structure_batch(n_atoms: int):
    """A minimal batch of ONE crystal with n_atoms sites.

    `prior_sampling` reads num_atoms off the batch for its N-dependent scaling, so the batch has
    to carry the right count. Contents are never used: this structure is what the prior replaces.
    """
    from mattergen.common.data.chemgraph import ChemGraph
    from mattergen.common.data.collate import collate
    na = torch.tensor(n_atoms)
    return collate([ChemGraph(
        pos=torch.zeros(n_atoms, 3),
        cell=torch.eye(3).unsqueeze(0),
        atomic_numbers=torch.ones(n_atoms, dtype=torch.long),
        num_atoms=na,
        num_nodes=na,
    )])


def prior_state(i: int, j: int, base_seed: int, multi_corruption,
                distribution: dict[int, float]) -> tuple[int, torch.Tensor, torch.Tensor]:
    """(N_i, pos noise, cell noise) for slot (i, j). Pure in (base_seed, i, j). CPU tensors.

    The atom channel is not returned: at t = 1 every site is MASK, which is deterministic given N.
    """
    n_atoms = draw_num_atoms(i, base_seed, distribution)
    batch = _one_structure_batch(n_atoms)
    out = {}
    with torch.random.fork_rng(devices=[]):          # leave the ambient stream untouched
        torch.manual_seed(slot_key(base_seed, "prior", i, j))
        for field in ("pos", "cell"):
            corruption = multi_corruption.corruptions[field]
            out[field] = corruption.prior_sampling(
                shape=batch[field].shape,
                conditioning_data=batch,
                batch_idx=batch.get_batch_idx(field_name=field),
            ).cpu()
    return n_atoms, out["pos"], out["cell"]


def _as_text(compared) -> str:
    """The `compared` field of a sidecar entry (a string, or a list of strings)."""
    if compared is None:
        return "unrecorded"
    if isinstance(compared, str):
        return compared
    return ", ".join(str(x) for x in compared)


class PriorBank:
    """A materialised bank on disk, read slot by slot.

    The file is a cache of `prior_state`, not a separate source of truth: slot (i, j) here is the
    same tensor that rule would produce. Keeping both means the sampler can read an array instead
    of recomputing 16k draws per run, while a slot the file does not cover can still be derived.

    LOADING REFUSES A MISMATCH rather than warning. The noise is only valid for the corruption
    parameters that produced it -- sigma_max and the N-dependent limit distributions come from the
    checkpoint -- so a bank generated against one checkpoint and consumed against another is
    silently wrong in exactly the way this module exists to prevent.
    """

    def __init__(self, path):
        import json
        from pathlib import Path
        import numpy as np
        path = Path(path)
        self.path = path
        self._z = np.load(path)
        side = path.with_suffix(".json")
        if not side.exists():
            raise SystemExit(f"{path}: no sidecar {side.name}; refusing to use a bank with no "
                             f"provenance (base_seed, checkpoint and key version are all in it)")
        self.meta = json.loads(side.read_text())
        self.n = int(self.meta["n"])
        self.k_max = int(self.meta["k_max"])
        self.base_seed = int(self.meta["base_seed"])
        if int(self.meta.get("key_version", -1)) != KEY_VERSION:
            raise SystemExit(
                f"{path}: built with key_version={self.meta.get('key_version')}, this code is "
                f"{KEY_VERSION}. Slots would not agree; regenerate the bank or check out the "
                f"matching commit.")

    def check_checkpoint(self, checkpoint: str) -> None:
        """Refuse a checkpoint the stored noise is not valid for.

        The noise depends on the checkpoint's corruption parameters (sigma_max and the
        N-dependent limit distributions). MatterGen's CFG adapters share them with the base
        model; `equivalent_checkpoints` in the sidecar lists the checkpoints for which this was
        verified (tools/seeds/verify_bank_checkpoint.py), so CFG runs can use the same bank.
        """
        base = self.meta.get("checkpoint")
        if base == checkpoint:
            return
        eq = self.meta.get("equivalent_checkpoints", {}) or {}
        if checkpoint in eq:
            print(f"  [prior-bank] {checkpoint} is not this bank's checkpoint ({base}) but was "
                  f"VERIFIED to share its corruption parameters "
                  f"({_as_text(eq[checkpoint].get('compared'))}), so the stored noise is "
                  f"valid. Recorded in {self.path.with_suffix('.json').name}.")
            return
        raise SystemExit(
            f"{self.path}: built for checkpoint '{base}', this run uses '{checkpoint}'. The "
            f"priors depend on that checkpoint's sigma_max and limit distributions, so the "
            f"stored noise may not be valid here.\n"
            f"  If '{checkpoint}' is a fine-tune that shares those parameters (MatterGen's CFG "
            f"adapters do), measure it and record it:\n"
            f"    python tools/seeds/verify_bank_checkpoint.py --bank {self.path} "
            f"--checkpoint {checkpoint}")

    def num_atoms(self, i: int) -> int:
        return int(self._z["num_atoms"][i])

    def slot(self, i: int, j: int):
        """(pos, cell) for slot (i, j), as CPU torch tensors."""
        if not (0 <= i < self.n):
            raise IndexError(f"group {i} outside the bank's 0..{self.n - 1}")
        if not (0 <= j < self.k_max):
            raise IndexError(f"particle {j} outside the bank's 0..{self.k_max - 1}; regenerate "
                             f"with a larger --k-max (existing slots are preserved)")
        off = self._z["pos_offsets"]
        s = i * self.k_max + j
        pos = torch.from_numpy(self._z["pos"][off[s]:off[s + 1]].copy())
        cell = torch.from_numpy(self._z["cell"][i, j].copy()).unsqueeze(0)
        return pos, cell

    def fill(self, batch, group_ids: list[int], k: int, j0: int = 0):
        """Replace a replicated shape batch's pos/cell with the bank's slots.

        `batch` is group-major, matching `_replicate_batch`: group g occupies slots
        g*k .. (g+1)*k - 1, which is the same layout `_fk_groups` assumes.

        `j0` shifts which particle slots are read. Best-of-N candidate J is a k=1 run at
        j0 = J, so N candidates cover exactly the particles an FK run with k = N starts from.
        """
        if j0 + k > self.k_max:
            raise SystemExit(
                f"prior bank particle window [{j0}, {j0 + k}) exceeds k_max={self.k_max}. "
                f"Regenerate with a larger --k-max; existing slots are preserved.")
        pos_rows, cells = [], []
        for local_g, i in enumerate(group_ids):
            for j in range(j0, j0 + k):
                p, c = self.slot(i, j)
                pos_rows.append(p)
                cells.append(c)
        pos = torch.cat(pos_rows, dim=0)
        cell = torch.cat(cells, dim=0)
        if pos.shape != batch.pos.shape or cell.shape != batch.cell.shape:
            raise SystemExit(
                f"bank slots do not match the batch: pos {tuple(pos.shape)} vs "
                f"{tuple(batch.pos.shape)}, cell {tuple(cell.shape)} vs {tuple(batch.cell.shape)}. "
                f"The shape batch was almost certainly built from a different atom-count source.")
        return batch.replace(pos=pos.to(batch.pos.device), cell=cell.to(batch.cell.device))
