"""Tweedie denoising utilities.

Given the noisy state x_t, the score s = score(x_t, t), and the SDE,
compute the one-step Tweedie estimate of the clean state x̂_0.

For any SDE with marginal  x_t = α_t · x_0 + (1-α_t) · μ_lim + σ_t · ε,
the score is  s = -(x_t - α_t·x_0 - (1-α_t)·μ_lim) / σ_t²,
which gives:
    x̂_0 = (x_t + σ_t² · s - (1-α_t) · μ_lim) / α_t

Special cases
-------------
- pos  (NumAtomsVarianceAdjustedWrappedVESDE): α_t = 1, μ_lim = 0
      → x̂_0 = x_t + σ_t² · s
  Result is wrapped back to [0, 1) (fractional coords stay periodic).

- cell (LatticeVPSDE): α_t < 1, μ_lim = size-dependent lattice
      → x̂_0 = (x_t + σ_t² · s - (1-α_t) · μ_lim) / α_t
"""

from __future__ import annotations

from torch import Tensor

from mattergen.common.diffusion.corruption import LatticeVPSDE
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.wrapped.wrapped_sde import wrap_at_boundary


def tweedie_pos(
    x_t: Tensor,
    score: Tensor,
    sde,
    t: Tensor,
    batch_idx: Tensor,
    batch: BatchedData,
) -> Tensor:
    """Tweedie estimate for fractional coordinates (WrappedVESDE, α_t = 1).

    Args:
        x_t:       (N_atoms, 3) noisy fractional coordinates
        score:     (N_atoms, 3) score ∇_{x_t} log p_t(x_t)
        sde:       NumAtomsVarianceAdjustedWrappedVESDE instance
        t:         (N_crystals,) diffusion timesteps
        batch_idx: (N_atoms,) atom→crystal mapping
        batch:     BatchedData containing num_atoms

    Returns:
        x0_hat: (N_atoms, 3) clean estimate, wrapped to [0, 1)
    """
    alpha_t, std = sde.mean_coeff_and_std(x_t, t, batch_idx, batch)
    # For VESDE: alpha_t = 1, limit_mean = 0
    x0_hat = x_t + std ** 2 * score
    return wrap_at_boundary(x0_hat, wrapping_boundary=1.0)


def tweedie_cell(
    x_t: Tensor,
    score: Tensor,
    sde: LatticeVPSDE,
    t: Tensor,
    batch: BatchedData,
) -> Tensor:
    """Tweedie estimate for the lattice matrix (LatticeVPSDE, α_t < 1).

    Args:
        x_t:   (N_crystals, 3, 3) noisy lattice matrices
        score: (N_crystals, 3, 3) score ∇_{x_t} log p_t(x_t)
        sde:   LatticeVPSDE instance
        t:     (N_crystals,) diffusion timesteps
        batch: BatchedData containing num_atoms

    Returns:
        x0_hat: (N_crystals, 3, 3) clean lattice estimate
    """
    alpha_t, std = sde.mean_coeff_and_std(x_t, t, batch_idx=None, batch=batch)
    limit_mean = sde.get_limit_mean(x_t, batch)  # (N_crystals, 3, 3)
    x0_hat = (x_t + std ** 2 * score - (1 - alpha_t) * limit_mean) / alpha_t
    return x0_hat
