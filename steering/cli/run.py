"""MatterGen plumbing: checkpoint, sampler config, classifier-free guidance, and the run itself."""
from __future__ import annotations

from pathlib import Path

from mattergen.generator import CrystalGenerator
from mattergen.common.utils.data_classes import PRETRAINED_MODEL_NAME, MatterGenCheckpointInfo

_PRETRAINED_NAMES = set(PRETRAINED_MODEL_NAME.__args__)  # type: ignore[attr-defined]


def _make_checkpoint_info(checkpoint: str) -> MatterGenCheckpointInfo:
    """A pretrained model name (e.g. 'mattergen_base', 'dft_band_gap') or a local path."""
    if checkpoint in _PRETRAINED_NAMES:
        return MatterGenCheckpointInfo.from_hf_hub(checkpoint)
    return MatterGenCheckpointInfo(model_path=checkpoint)


def _build_overrides(force_denoising_steps: int | None) -> list[str]:
    """Sampler-config overrides. Used only to shorten the schedule for smoke tests."""
    if force_denoising_steps is not None:
        return [
            f"sampler_partial.N={force_denoising_steps}",
            "sampler_partial.eps_t=0.001",
            "+sampler_partial.skip_discrete_n_check=True",
        ]
    return []


def _cfg_kwargs(cfg_guidance_factor: float | None, cfg_property: tuple | None) -> dict:
    """CrystalGenerator kwargs that turn on classifier-free guidance (empty when off).

    `cfg_property` is a sequence of (name, value) pairs, e.g. (("dft_band_gap", 2.4),).
    """
    if cfg_guidance_factor is None or not cfg_property:
        return {}
    return {
        "diffusion_guidance_factor": cfg_guidance_factor,
        "properties_to_condition_on": {str(n): float(v) for n, v in cfg_property},
    }


def _run_with_patched_sampler(checkpoint: str, batch_size: int, num_batches: int,
                              output_dir: Path, patch_fn, force_denoising_steps: int | None = None,
                              cfg_guidance_factor: float | None = None,
                              cfg_property: tuple | None = None, seed: int | None = None):
    """Build MatterGen's generator and sampler, patch the sampler, and generate.

    Returns (structures, sampler); the structures are also written to `output_dir` by
    MatterGen's own writer (generated_crystals.extxyz and generated_crystals_cif.zip).
    """
    import torch
    from hydra.utils import instantiate
    from mattergen.generator import draw_samples_from_sampler

    generator = CrystalGenerator(
        checkpoint_info=_make_checkpoint_info(checkpoint),
        batch_size=batch_size,
        num_batches=num_batches,
        sampling_config_overrides=_build_overrides(force_denoising_steps),
        **_cfg_kwargs(cfg_guidance_factor, cfg_property),
    )
    generator.prepare()
    sampling_config = generator.load_sampling_config(
        batch_size=batch_size, num_batches=num_batches, target_compositions_dict=None)
    sampler_partial = instantiate(sampling_config.sampler_partial)
    sampler = patch_fn(sampler_partial(pl_module=generator.model))

    output_dir.mkdir(parents=True, exist_ok=True)
    # Seed torch, numpy and python before the condition loader is built (it draws with numpy).
    if seed is not None:
        import random
        import numpy as np
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    condition_loader = generator.get_condition_loader(sampling_config, None)

    structures = draw_samples_from_sampler(
        sampler=sampler,
        condition_loader=condition_loader,
        cfg=generator.cfg,
        output_path=output_dir,
        properties_to_condition_on=generator.properties_to_condition_on,
        record_trajectories=False,
    )
    return structures, sampler
