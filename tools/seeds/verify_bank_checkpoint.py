#!/usr/bin/env python3
"""Record that a bank's stored noise is valid for another checkpoint, by comparing them.

PriorBank refuses a checkpoint other than the one the bank was built for, because the priors
depend on the checkpoint's corruption parameters (sigma_max and the N-dependent limit
distributions). MatterGen's CFG adapters share these with the base model. This loads both
checkpoints, compares the corruption objects field by field, and on an exact match adds the
checkpoint to the sidecar's `equivalent_checkpoints` (a mismatch writes nothing). The banks in
data/ already list the CFG checkpoints used in the paper.

    python tools/seeds/verify_bank_checkpoint.py --bank data/prior_bank_512x32.npz \
        --checkpoint dft_band_gap
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path

# EVERY scalar attribute, introspected -- not a hand-listed set. A hand-listed set missed the
# parameters that define the LATTICE prior: LatticeVPSDE stores beta_0/beta_1 (not
# beta_min/beta_max) plus limit_density and limit_var_scaling_constant, so a first version of
# this compared the cell field on its class name alone and would have passed a checkpoint whose
# limit distribution differed -- exactly the thing the noise depends on.
_SCALAR_TYPES = (int, float, bool, str, type(None))


def corruption_params(ckpt: str) -> dict:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")     # CPU: we only read parameters
    from huggingface_hub import snapshot_download
    from mattergen.common.utils.eval_utils import load_model_diffusion
    from mattergen.common.utils.data_classes import MatterGenCheckpointInfo
    # A LOCAL DIRECTORY, not only an HF name. An RL fine-tune (MatInvent writes
    # <run>/models/loop_NNNN/{config.yaml,last.ckpt}) is a checkpoint like any other and has to be
    # certifiable, or no bank-paired comparison against it is possible. Same rule as everywhere
    # else in the CLI: a path that exists is a path, otherwise it is a pretrained name.
    local = Path(ckpt)
    if local.exists():
        ci = MatterGenCheckpointInfo(model_path=local, load_epoch="last")
    else:
        p = snapshot_download("microsoft/mattergen", allow_patterns=[f"checkpoints/{ckpt}/*"])
        ci = MatterGenCheckpointInfo(model_path=Path(p) / "checkpoints" / ckpt, load_epoch="last")
    mc = load_model_diffusion(ci).diffusion_module.corruption
    def scalars(c):
        out = {}
        for k, v in sorted(vars(c).items()):
            if isinstance(v, _SCALAR_TYPES):
                out[k] = v
        for k in ("N", "sigma_max", "sigma_min"):          # properties, not in vars()
            if hasattr(c, k):
                try:
                    v = getattr(c, k)
                except Exception:
                    continue
                if isinstance(v, _SCALAR_TYPES):
                    out[k] = v
        return out
    return {f: [type(c).__name__, scalars(c)] for f, c in mc.corruptions.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    side = a.bank.with_suffix(".json")
    meta = json.loads(side.read_text())
    base = meta["checkpoint"]
    if a.checkpoint == base:
        print(f"{a.checkpoint} IS the bank's checkpoint; nothing to record"); return

    want, got = corruption_params(base), corruption_params(a.checkpoint)
    bad = [f for f in set(want) | set(got) if want.get(f) != got.get(f)]
    if bad:
        for f in bad:
            print(f"MISMATCH on {f}:\n  {base}: {want.get(f)}\n  {a.checkpoint}: {got.get(f)}")
        raise SystemExit(f"{a.checkpoint} does NOT share {base}'s corruption parameters; the "
                         f"bank's noise is not valid for it and nothing was recorded.")

    print(f"{a.checkpoint} matches {base} on every corruption parameter:")
    for f in sorted(want):
        print(f"  {f}: {want[f][0]} {want[f][1]}")
    if a.dry_run:
        print("(dry run, sidecar unchanged)"); return
    eq = meta.setdefault("equivalent_checkpoints", {})
    eq[a.checkpoint] = {"verified_against": base,
                        "compared": "class name + every scalar attribute of each corruption",
                        "params": want}
    side.write_text(json.dumps(meta, indent=2))
    print(f"recorded in {side.name}")


if __name__ == "__main__":
    main()
