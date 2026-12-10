#!/bin/bash
# Install into ./.venv: the pinned Python environment, upstream MatterGen at a fixed commit with
# our 7 patches applied, and this package. Needs: git, git-lfs, uv (https://docs.astral.sh/uv/),
# a Linux machine with CUDA 11.8-compatible drivers. If data.dgl.ai is unreachable, download the
# dgl 1.1.3+cu118 wheel elsewhere and set DGL_FIND_LINKS to the directory holding it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MATTERGEN_COMMIT=ac9ddd406171138c3f037d06b9b53fedbbb1c536

# 1. MatterGen (MIT licence), pinned. git-lfs fetches the checkpoints' config and the MP2020
#    reference set the evaluator computes energy above hull against (~0.9 GB).
if [ ! -d third_party/mattergen ]; then
  git lfs install --skip-repo
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/microsoft/mattergen.git third_party/mattergen
  git -C third_party/mattergen checkout -q $MATTERGEN_COMMIT
  git -C third_party/mattergen lfs pull --include "data-release/alex-mp/reference_MP2020correction.gz" --exclude ""   # upstream .lfsconfig excludes everything
  for p in patches/*.patch; do git -C third_party/mattergen apply "$PWD/$p"; done
  echo "MatterGen $MATTERGEN_COMMIT patched"
fi

# 2. Python 3.10 environment with the exact package versions the paper used
# reuse an existing .venv, so a run that failed part-way (e.g. on the dgl download) can simply
# be repeated; the installs below are idempotent
[ -x .venv/bin/python ] || uv venv --python 3.10 .venv
# --no-deps: install exactly the frozen versions; re-resolving would pick a different environment
uv pip install --python .venv/bin/python --no-deps -r requirements.txt \
   --extra-index-url https://download.pytorch.org/whl/cu118 \
   --find-links "${DGL_FIND_LINKS:-https://data.dgl.ai/wheels/cu118/repo.html}" \
   --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e third_party/mattergen
uv pip install --python .venv/bin/python --no-deps -e .
echo "done. Activate with: source .venv/bin/activate"
