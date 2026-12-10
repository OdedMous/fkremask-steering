# FK-ReMask

Code for *Multi-property Feynman-Kac Steering of Crystal Diffusion Models*.

Oded Mousai, Sapir Esther Yiflach, Barak Itzchak Davidovitch, Yuval Mualem, Sarit Kraus,
Hannah-Noa Barad, Karsten Kreis, Gal Chechik

[![arXiv](https://img.shields.io/badge/arXiv-2610.24828-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.24828)
[![Project page](https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white)](https://odedmous.github.io/fkremask/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

![FK-ReMask](assets/fig_method_selection.png)

FK-ReMask steers a frozen, pretrained crystal diffusion model at inference time. It runs
k particles per crystal, periodically scores each particle's estimated clean crystal with a property
predictor, resamples the particles by reward (Feynman-Kac selection), and re-masks committed atom
sites so that compositions can still change after selection. No model weights are trained.

## Install

Requirements: Linux, an NVIDIA GPU with CUDA 11.8-compatible drivers, `git`, `git-lfs`, and
[`uv`](https://docs.astral.sh/uv/).

```bash
bash install.sh              # MatterGen at a pinned commit + patches, then the pinned environment
source .venv/bin/activate
bash scripts/smoke_test.sh   # a few minutes: generate 4 crystals, evaluate them
```

If `install.sh` fails to reach `data.dgl.ai`, download the `dgl 1.1.3+cu118` wheel for Python 3.10
elsewhere, put it in a directory and run `DGL_FIND_LINKS=<that directory> bash install.sh`.

Model weights are downloaded on first use: MatterGen checkpoints from Hugging Face
(`microsoft/mattergen`), ALIGNN predictors from the JARVIS model zoo (cached in
`$ATOMGPTLAB_CACHE`, default `~/.cache/atomgptlab`).

## Running an experiment

Every result is an *arm*: 512 crystals from one prior bank. Arms with the same `SEED` start
from the same initial noise slot by slot, which is what makes the per-seed comparisons paired.

```bash
# FK-ReMask on the band-gap target (2.4 eV), seed 0. generate.sh keeps all 8 final particles of
# each crystal; fk_pick.sh relaxes them and keeps the one with the best reward (the paper's final
# pick), writing and evaluating the arm runs/s0/fk_bandgap/relaxed_pick
scripts/generate.sh fk bandgap 0 runs/s0/fk_bandgap
scripts/fk_pick.sh bandgap runs/s0/fk_bandgap

# unsteered MatterGen and CFG
scripts/generate.sh mattergen - 0 runs/s0/mattergen
scripts/generate.sh cfg bandgap 0 runs/s0/cfg_bandgap
scripts/evaluate.sh runs/s0/mattergen/combined bandgap
scripts/evaluate.sh runs/s0/cfg_bandgap/combined bandgap

# Best-of-N (k = 8): 8 candidate slices per slot, then select. j0 is the MatterGen arm itself.
for J in 1 2 3 4 5 6 7; do scripts/generate.sh mattergen - 0 runs/s0/bon/j$J $J; done
ln -s ../mattergen runs/s0/bon/j0
scripts/best_of_n.sh mattergen bandgap 0 runs/s0/bon

# the table: mean and 95% CI over seeds (--se: mean ± standard error, as printed in the paper),
# and a paired t-test against FK-ReMask
python tools/make_table.py --task bandgap \
  --row "MatterGen=runs/s0/mattergen/combined,runs/s1/mattergen/combined,runs/s2/mattergen/combined" \
  --row "Best-of-N=runs/s0/bon/bon_bandgap_k8,runs/s1/bon/bon_bandgap_k8,runs/s2/bon/bon_bandgap_k8" \
  --row "FK-ReMask=runs/s0/fk_bandgap/relaxed_pick,runs/s1/fk_bandgap/relaxed_pick,runs/s2/fk_bandgap/relaxed_pick" \
  --ref FK-ReMask
```

`generate.sh` runs an arm's shards one after another. To spread an arm over several GPUs, run
one shard per GPU with `SHARD=<offset>` (offsets are printed by a normal run), then
`python tools/comparison/combine_shards.py <OUT>`. One FK-ReMask arm (512 crystals, k = 8) took
about 6.5 GPU-hours on an H100 in our runs.

## Paper results and the commands behind them

Use `SEED` = 0, 1, 2 for the three seeds. `TASK` names: `bandgap`, `slme`, `holemass`, `bulk`,
`solar3`, `solar4`.

Every FK-ReMask and CFG + FK-ReMask arm is `generate.sh fk|cfg_fk TASK SEED OUT` followed by
`fk_pick.sh TASK OUT`; the table row is `OUT/relaxed_pick`.

| result | arms |
|---|---|
| Table 2 (four properties) | `generate.sh fk TASK`; `generate.sh mattergen -`; `generate.sh cfg bandgap\|bulk`; `best_of_n.sh mattergen TASK`; CFG + Best-of-N: slices `generate.sh cfg TASK SEED ROOT/jJ J`, then `best_of_n.sh cfg TASK` |
| Table 3 (three objectives) | `generate.sh fk solar3`; `best_of_n.sh mattergen solar3`; MatterGen |
| Table 4 (re-masking ablation) | `generate.sh fk solar3_sigma0` against `generate.sh fk solar3` |
| Table A3 (four objectives) | `generate.sh fk solar4`; `best_of_n.sh mattergen solar4`; MatterGen |
| Table A4 (validity and novelty rewards) | `generate.sh fk bulk_val`, `generate.sh fk bulk_valnov` (and `fk_pick.sh` with the same TASK) |
| Table A5 (novelty weight, seed 0) | `generate.sh fk bulk_nov0.1` (also `0.5`, `1.0`, `2.0`) |
| Table A7 (steering a conditional model) | `generate.sh cfg_fk bandgap\|bulk`; CFG + Best-of-N as above |
| Table A11 (equal-NFE baseline) | `best_of_n.sh cfg bandgap SEED ROOT 4` |

A note on `make_table.py --task`: the four-objective task is `solar4`, and Table A4/A5 arms are
bulk-modulus arms (`--task bulk`).

Rows match the paper to the digit only when the arms are regenerated on the same hardware: sampling on a different GPU changes the floating-point results, and the ALIGNN graph watchdog is a wall-clock timeout, so machine load can change which structures it skips. Elsewhere the rows agree within seed-to-seed noise.

**The final pick.** FK-ReMask's sampler ends with 8 particles per crystal. The paper keeps the one
with the highest reward after MatterSim relaxation, the same rule as Best-of-N, using FK-ReMask's
own reward for the task. `KIND=stock scripts/fk_pick.sh TASK OUT` instead keeps the particle the
sampler picks on the unrelaxed structure (`OUT/stock_pick`); both picks come from the same 4096
particles, so they can be compared crystal by crystal.

## Citation

```bibtex
@article{mousai2026fkremask,
  title   = {Multi-property Feynman-Kac Steering of Crystal Diffusion Models},
  author  = {Mousai, Oded and Yiflach, Sapir Esther and Davidovitch, Barak Itzchak and
             Mualem, Yuval and Kraus, Sarit and Barad, Hannah-Noa and Kreis, Karsten and
             Chechik, Gal},
  journal = {arXiv preprint arXiv:2610.24828},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.24828}
}
```

## Licence

MIT, see `LICENSE`. MatterGen is MIT-licensed by its authors; `patches/` modifies it.
