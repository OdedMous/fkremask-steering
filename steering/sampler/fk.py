"""The FK-ReMask sampler: MatterGen's predictor-corrector loop with FK selection and re-masking.

`patch_sampler` takes the stock sampler that MatterGen's CrystalGenerator builds and binds the
methods below onto it, so the rest of the upstream pipeline (checkpoint loading, classifier-free
guidance, writing structures) is unchanged. Three things differ from upstream:

  * Initial state. Atom counts and prior noise are read from a prior bank (slot i, particle j)
    instead of being drawn, so every method starts crystal i from the same noise.
  * FK selection. Each slot carries k particles. Every `fk_every` steps inside the selection
    window they are resampled by their reward (steering/evolve/resample.py), and the best
    particle of each slot is returned at the end (steering/evolve/hooks.py).
  * Re-masking. The atom-type predictor is replaced by ReMDM's remasking kernel
    (steering/sampler/remdm.py), which sends committed atom types back to the mask state with
    probability sigma inside a time window.

With --fk-particles 1 and no --remask-mode this is plain MatterGen (or CFG) from the prior bank.
"""
from __future__ import annotations

import types

import torch
from tqdm import tqdm

from mattergen.common.data.chemgraph import ChemGraph
from mattergen.common.data.collate import collate
from mattergen.common.utils.globals import PROPERTY_SOURCE_IDS
from mattergen.diffusion.corruption.multi_corruption import apply
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.sampling.pc_sampler import PredictorCorrector, _mask_replace
from steering.fk import hooks
from steering.fk.resample import fk_resample_step
from steering.fk.rewards import fk_rewards


def _replicate_batch(batch: BatchedData, k: int) -> BatchedData:
    """Replicate every crystal of a collated batch k times (adjacent copies), keeping any CFG
    conditioning fields so that guidance stays active on every particle."""
    na = batch.num_atoms.cpu().tolist()
    if isinstance(na, (int, float)):
        na = [int(na)]
    props = {p: getattr(batch, p) for p in PROPERTY_SOURCE_IDS if getattr(batch, p, None) is not None}
    graphs, off = [], 0
    for b, n in enumerate(na):
        n = int(n)
        extra = {p: (v[b].clone() if torch.is_tensor(v) else v[b]) for p, v in props.items()}
        for _ in range(k):
            num = torch.tensor(n)
            graphs.append(ChemGraph(
                pos=batch.pos[off:off + n].clone(), cell=batch.cell[b:b + 1].clone(),
                atomic_numbers=batch.atomic_numbers[off:off + n].clone(),
                num_atoms=num, num_nodes=num, **extra,
            ))
        off += n
    return collate(graphs)


class FKSampler(PredictorCorrector):
    """Methods bound onto MatterGen's PredictorCorrector by `patch_sampler`."""

    def _sample_maybe_record(self, conditioning_data, mask=None, record=False):
        """Start one batch from the prior bank: k particles per slot, then denoise."""
        if isinstance(self._diffusion_module, torch.nn.Module):
            self._diffusion_module.eval()
        mask = {k: v.to(self._device) for k, v in (mask or {}).items()}
        ordinal = self._batch_idx % len(self._shape_batches)
        shape_batch = self._shape_batches[ordinal]
        self._batch_idx += 1
        n_slots = int(shape_batch.num_atoms.numel()) if shape_batch.num_atoms.dim() else 1

        k = int(self._fk_particles)
        if k > 1:
            # replicate on CPU, before moving to the device (the rebuilt num_atoms are CPU tensors)
            shape_batch = _replicate_batch(shape_batch, k)
            self._fk_groups = [list(range(i * k, (i + 1) * k)) for i in range(n_slots)]
            cf = {p: float(getattr(shape_batch, p)[0]) for p in PROPERTY_SOURCE_IDS
                  if torch.is_tensor(getattr(shape_batch, p, None))}
            print(f"  [fk] {n_slots} shapes x {k} particles = {n_slots * k} in-flight "
                  f"(de novo); resample every {self._fk_every} steps"
                  + (f"; CFG fields on particles {cf}" if cf else ""))

        shape_batch = shape_batch.to(self._device)
        slots = list(range(self._bank_offset + ordinal * n_slots,
                           self._bank_offset + (ordinal + 1) * n_slots))
        batch = self._prior_bank.fill(shape_batch, slots, k, j0=self._bank_j0)
        print(f"  [prior-bank] groups {slots[0]}..{slots[-1]} x {k} particles "
              f"(slots j={self._bank_j0}..{self._bank_j0 + k - 1}) from {self._prior_bank.path.name}")
        for name in self._predictors:
            mask.setdefault(name, None)
        for name in self._correctors:
            mask.setdefault(name, None)
        return self._denoise(batch=batch, mask=mask, record=record)

    @torch.no_grad()
    def _denoise(self, batch: BatchedData, mask: dict, record: bool = False):
        """Upstream's predictor-corrector loop, with an FK hook after every reverse step."""
        for k in self._predictors:
            mask.setdefault(k, None)
        for k in self._correctors:
            mask.setdefault(k, None)

        mean_batch = batch.clone()
        timesteps = torch.linspace(self._max_t, self._eps_t, self.N, device=self._device)
        dt = -torch.tensor((self._max_t - self._eps_t) / (self.N - 1)).to(self._device)

        for i in tqdm(range(self.N), miniters=50, mininterval=5, desc="Denoising"):
            t = torch.full((batch.get_batch_size(),), timesteps[i].item(), device=self._device)
            t_scalar = t.mean().item()

            if self._correctors:
                for _ in range(self._n_steps_corrector):
                    score = self._score_fn(batch, t)
                    fns = {k: c.step_given_score for k, c in self._correctors.items()}
                    samples_means = apply(
                        fns=fns, broadcast={"t": t, "dt": dt}, x=batch, score=score,
                        batch_idx=self._multi_corruption._get_batch_indices(batch),
                    )
                    batch, mean_batch = _mask_replace(
                        samples_means=samples_means, batch=batch, mean_batch=mean_batch, mask=mask)

            score = self._score_fn(batch, t)
            predictor_fns = {k: p.update_given_score for k, p in self._predictors.items()}
            samples_means = apply(
                fns=predictor_fns, x=batch, score=score, broadcast=dict(t=t, batch=batch, dt=dt),
                batch_idx=self._multi_corruption._get_batch_indices(batch),
            )
            batch, mean_batch = _mask_replace(
                samples_means=samples_means, batch=batch, mean_batch=mean_batch, mask=mask)

            batch, mean_batch, score = hooks.after_predictor(
                self, batch=batch, mean_batch=mean_batch, score=score,
                t=t, t_scalar=t_scalar, i=i)

        return batch, mean_batch, None

    def _fk_rewards(self, batch: BatchedData, score, t):
        return fk_rewards(self, batch, score, t)

    def _fk_resample_step(self, batch: BatchedData, mean_batch, score, t):
        return fk_resample_step(self, batch, mean_batch, score, t)


def patch_sampler(base, *, shape_batches, prior_bank, bank_offset: int = 0, bank_j0: int = 0,
                  target_bg: float, predictor=None, fk_lambda_bg: float = 1.0,
                  fk_prop_specs=None, fk_prop_predictors=None, fk_particles: int = 1,
                  fk_every: int = 20, fk_temp: float = 0.2, fk_t_lo: float = 0.0,
                  fk_t_hi: float = 0.7,
                  remask_mode: str | None = None, remdm_sigma: float = 0.0,
                  remask_schedule: str = "loop", remask_window: str = "0.05,0.60",
                  fk_keep_all: bool = False):
    """Turn MatterGen's stock sampler into the FK-ReMask sampler (see the module docstring)."""
    sampler = base
    sampler._max_t = 1.0
    sampler._shape_batches = shape_batches       # one collated batch of atom counts per batch
    sampler._batch_idx = 0
    sampler._prior_bank = prior_bank
    sampler._bank_offset = int(bank_offset)
    sampler._bank_j0 = int(bank_j0)

    sampler._target_bg = target_bg
    sampler._predictor = predictor
    sampler._fk_lambda_bg = fk_lambda_bg
    sampler._fk_prop_specs = list(fk_prop_specs or [])          # [(model, target, scale, λ, ...)]
    sampler._fk_prop_predictors = list(fk_prop_predictors or [])
    sampler._fk_particles = fk_particles
    sampler._fk_every = fk_every
    sampler._fk_temp = fk_temp
    sampler._fk_t_lo, sampler._fk_t_hi = fk_t_lo, fk_t_hi     # selection window in t
    sampler._fk_groups = None
    sampler._fk_keep_all = bool(fk_keep_all)             # return all k final particles (hooks.py)
    sampler._fk_keep_all_log = []

    for name in ("_sample_maybe_record", "_denoise", "_fk_rewards", "_fk_resample_step"):
        setattr(sampler, name, types.MethodType(getattr(FKSampler, name), sampler))

    if remask_mode == "remdm":
        from steering.sampler.remdm import ReMDMAncestralPredictor
        window = tuple(float(v) for v in str(remask_window).split(","))
        assert len(window) == 2 and window[0] < window[1], f"--remask-window: {remask_window!r}"
        old = sampler._predictors.get("atomic_numbers")
        new = ReMDMAncestralPredictor(corruption=old.corruption, score_fn=old.score_fn,
                                      predict_x0=getattr(old, "predict_x0", True))
        new.sigma, new.schedule, new.window = float(remdm_sigma), remask_schedule, window
        sampler._predictors["atomic_numbers"] = new
        print(f"  [remdm] atom kernel = ReMDM, sigma={remdm_sigma}, schedule={remask_schedule}, "
              f"window={window}")

    _orig_sample = sampler.sample.__func__

    def _sample(self, conditioning_data, mask=None):
        hooks.on_sample_start(self)
        if self._predictor is not None:
            self._predictor.reset_skip_log()
        result = _orig_sample(self, conditioning_data, mask=mask)
        result = hooks.on_sample_end(self, result)      # FK final selection
        if self._predictor is not None:
            self._predictor.print_skip_summary()
        return result

    sampler.sample = types.MethodType(_sample, sampler)
    return sampler
