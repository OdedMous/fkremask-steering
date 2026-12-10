#!/usr/bin/env python3
"""Write a prior bank: the atom count N_i and the prior noise of every slot (i, j).

`steering/sampler/prior_bank.py` makes the initial condition a pure function of the slot
(base_seed, i, j); this script evaluates it over an n x k_max rectangle and writes it to disk
(.npz plus a .json sidecar with base_seed, checkpoint and key version). Any (n, k) bank agrees
with any (n', k') on the overlap. Run on CPU: CUDA's RNG is not bitwise-stable across devices.

    python tools/seeds/make_prior_seed_bank.py --n 512 --k-max 32 --out prior_bank_512x32.npz

data/ already holds the three banks used in the paper (one per seed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _corruptions(checkpoint: str):
    """The MultiCorruption from a checkpoint. Loads the model; never runs the network.

    The priors are not generic Gaussians -- sigma_max, get_limit_mean and get_limit_var all live
    in these objects and all depend on the atom count -- so there is no way to draw a correct
    prior without them.
    """
    from hydra.utils import instantiate
    from steering.cli.run import _make_checkpoint_info, _build_overrides
    from mattergen.generator import CrystalGenerator

    generator = CrystalGenerator(
        checkpoint_info=_make_checkpoint_info(checkpoint),
        batch_size=1, num_batches=1,
        sampling_config_overrides=_build_overrides(None),
    )
    generator.prepare()
    cfg = generator.load_sampling_config(batch_size=1, num_batches=1,
                                         target_compositions_dict=None)
    sampler = instantiate(cfg.sampler_partial)(pl_module=generator.model)
    return sampler._multi_corruption


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=512, help="structures (groups)")
    ap.add_argument("--k-max", type=int, default=32,
                    help="slots per group. Generous on purpose: raising it later appends, but "
                         "only if you never need to regenerate to grow.")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--checkpoint", default="mattergen_base")
    ap.add_argument("--distribution", default="ALEX_MP_20")
    ap.add_argument("--out", type=Path, default=Path("prior_bank_512x32.npz"))
    a = ap.parse_args()

    from mattergen.common.data.num_atoms_distribution import NUM_ATOMS_DISTRIBUTIONS
    from steering.sampler.prior_bank import prior_state, KEY_VERSION

    dist = NUM_ATOMS_DISTRIBUTIONS[a.distribution]
    mc = _corruptions(a.checkpoint)

    num_atoms = np.zeros(a.n, dtype=np.int16)
    pos_chunks, cells = [], np.zeros((a.n, a.k_max, 3, 3), dtype=np.float32)
    for i in range(a.n):
        for j in range(a.k_max):
            n_atoms, pos, cell = prior_state(i, j, a.base_seed, mc, dist)
            if j == 0:
                num_atoms[i] = n_atoms
            elif num_atoms[i] != n_atoms:
                raise SystemExit(f"slot ({i},{j}) disagrees on N: {n_atoms} vs {num_atoms[i]}")
            pos_chunks.append(np.asarray(pos, dtype=np.float32))
            cells[i, j] = np.asarray(cell, dtype=np.float32).reshape(3, 3)
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{a.n} groups", flush=True)

    # pos is ragged in N, so it is stored flat with per-slot offsets. Slot (i, j) is the
    # (i * k_max + j)-th chunk; offsets has one extra entry so the last chunk has an end.
    pos = np.concatenate(pos_chunks, axis=0)
    lengths = np.array([c.shape[0] for c in pos_chunks], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, num_atoms=num_atoms, pos=pos, pos_offsets=offsets, cell=cells)

    sha = lambda arr: hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]
    side = {
        "base_seed": a.base_seed, "n": a.n, "k_max": a.k_max,
        "distribution": a.distribution, "checkpoint": a.checkpoint,
        "key_fn": "blake2b-64", "key_version": KEY_VERSION,
        "mean_atoms": float(num_atoms.mean()),
        "sha16": {"num_atoms": sha(num_atoms), "pos": sha(pos), "cell": sha(cells)},
        "note": ("Slot (i,j) is a pure function of (base_seed, i, j); any (n,k) agrees with any "
                 "other on the overlap. Generated on CPU: CUDA RNG is not bitwise-stable. "
                 "Valid only for this checkpoint's corruption parameters."),
    }
    a.out.with_suffix(".json").write_text(json.dumps(side, indent=2) + "\n")
    print(f"wrote {a.out}  n={a.n} k_max={a.k_max}  mean_atoms={num_atoms.mean():.4f}")
    print(f"      sha16 num_atoms={side['sha16']['num_atoms']} pos={side['sha16']['pos']}")


if __name__ == "__main__":
    main()
