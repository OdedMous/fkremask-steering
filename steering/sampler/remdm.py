"""ReMDM's remasking kernel for MatterGen's absorbing (masked) atom-type channel.

ReMDM (Wang et al., 2025) replaces the reverse transition of a masked diffusion model (their
Eq. 6). With alpha_t the probability that a site is still committed at t and s the next, less
noisy step:

    z_t != m :  Cat(z_s; (1 - sigma_t) x + sigma_t m)
    z_t == m :  Cat(z_s; (alpha_s - (1 - sigma_t) alpha_t)/(1 - alpha_t) x
                          + (1 - alpha_s - sigma_t alpha_t)/(1 - alpha_t) m)

A committed atom type is sent back to the mask state with probability sigma, and masked sites
unmask correspondingly faster, so the masked fraction stays on the model's schedule. sigma is
capped at their Eq. 7, sigma_max = min{1, (1 - alpha_s)/alpha_t}.

Implementation: we take the posterior MatterGen already computes and reweight it (masked sites:
the non-mask block is rescaled to the compensated unmask mass; committed sites: the two-point law
above). At sigma = 0 both reweightings are identities. sigma is applied only inside the
re-masking window (`schedule="loop"`).
"""
from __future__ import annotations

from typing import Optional

import torch
from torch.distributions import Categorical

from mattergen.diffusion.d3pm.d3pm_predictors_correctors import D3PMAncestralSamplingPredictor
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.discrete_time import to_discrete_time


def sigma_at(t: float, sigma: float, schedule: str, window=(0.15, 0.25)) -> float:
    """Mirrors PeriodicGuidedSampler._do_remask's schedules so both modes share one window."""
    if sigma <= 0.0:
        return 0.0
    if schedule == "const":
        return sigma
    if schedule == "loop":
        return sigma if window[0] <= t <= window[1] else 0.0
    return sigma * t                      # "linear"


class ReMDMAncestralPredictor(D3PMAncestralSamplingPredictor):
    """Stock D3PM ancestral sampling, with ReMDM's remasking posterior layered on top."""

    sigma: float = 0.0
    schedule: str = "loop"
    window: tuple = (0.15, 0.25)

    def kernel_probs(self, *, x, t, batch_idx, score) -> torch.Tensor:
        """The categorical this kernel samples from, (n_atoms, dim). Exposed for testing."""
        corr = self.corruption
        i = to_discrete_time(t=t, N=self.N, T=corr.T).long()          # index of the OUTPUT step
        xz = corr._to_zero_based(x)                                   # 0-based; mask == dim-1
        class_probs = torch.softmax(score, dim=-1)

        post_logits, _ = corr.d3pm.sample_and_compute_posterior_q(
            x_0=class_probs, t=i[batch_idx], make_one_hot=False,
            samples=xz, return_logits=True,
        )
        p = torch.softmax(post_logits.to(class_probs.dtype), dim=-1)

        t_scalar = float(t.reshape(-1)[0])
        sig_val = sigma_at(t_scalar, self.sigma, self.schedule, self.window)
        if sig_val > 0.0:
            state = corr.d3pm.state.to(p.device)
            # mattergen's `t` is the LESS noisy step: its posterior is over x_t given x_{t+1}.
            # So in ReMDM's notation alpha_s = state[i] and alpha_t = state[i+1].
            a_s = state[i[batch_idx]]
            a_t = state[(i[batch_idx] + 1).clamp(max=state.numel() - 1)]
            sig = torch.clamp(torch.full_like(a_s, sig_val),
                              max=torch.clamp((1.0 - a_s) / a_t.clamp_min(1e-12), max=1.0))

            mcol = p.shape[-1] - 1
            is_masked = (xz == mcol).unsqueeze(-1)
            denom = (1.0 - a_t).clamp_min(1e-12)

            # masked sites: rescale the non-mask block to the COMPENSATED unmask mass
            unmask = ((a_s - (1.0 - sig) * a_t) / denom).clamp(0.0, 1.0).unsqueeze(-1)
            block = p[..., :mcol]
            p_masked = p.clone()
            p_masked[..., :mcol] = block / block.sum(-1, keepdim=True).clamp_min(1e-12) * unmask
            p_masked[..., mcol] = (1.0 - unmask).squeeze(-1)

            # committed sites: keep with probability 1 - sigma, else back to the mask state
            p_comm = torch.zeros_like(p)
            p_comm.scatter_(-1, xz.clamp(max=mcol).unsqueeze(-1), (1.0 - sig).unsqueeze(-1))
            p_comm[..., mcol] = sig

            p = torch.where(is_masked, p_masked, p_comm)

        return p

    def update_given_score(self, *, x, t, dt, batch_idx, score, batch: Optional[BatchedData]):
        p = self.kernel_probs(x=x, t=t, batch_idx=batch_idx, score=score)
        return (self.corruption._to_non_zero_based(Categorical(probs=p).sample()),
                self.corruption._to_non_zero_based(torch.argmax(p, dim=-1)))
