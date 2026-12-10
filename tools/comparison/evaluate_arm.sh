#!/usr/bin/env bash
# MatterGen's evaluation of one or more arm directories (each holding generated_crystals.extxyz):
# relaxation with MatterSim, then validity, uniqueness, novelty and stability against the MP2020
# convex hull (disordered structure matcher), as in the paper.
#
#   <arm>/gen_eval.extxyz, gen_eval_filter.json   structures the evaluator can process (prep_for_evaluate.py)
#   <arm>/mg_metrics.json                         aggregate metrics
#   <arm>/mg_metrics_detailed.json                per-structure flags (needed for "SUN & on-target")
#   <arm>/mg_relaxed.extxyz                       the relaxed structures
#
#   tools/comparison/evaluate_arm.sh runs/s0/fk_bandgap/combined
#   (env: FORCE=1 re-evaluates, GPU=<id> picks the GPU, MIN_DIST=<A> pre-filter distance)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PATH="$REPO/.venv/bin:$PATH"
FORCE="${FORCE:-0}"

if [ $# -eq 0 ]; then
  echo "usage: $0 <arm_dir> [arm_dir ...]   (env: FORCE=1 to re-evaluate, GPU=<id>, MIN_DIST=<A> pre-filter, default 0.5)" >&2
  exit 2
fi

for ARM in "$@"; do
  ARM="${ARM%/}"
  NAME="$(basename "$ARM")"
  SRC="$ARM/generated_crystals.extxyz"
  if [ ! -f "$SRC" ]; then
    echo "[$NAME] SKIP: no generated_crystals.extxyz"; continue
  fi
  if [ -f "$ARM/mg_metrics_detailed.json" ] && [ "$FORCE" != "1" ]; then
    echo "[$NAME] already evaluated (FORCE=1 to redo)"; continue
  fi
  # Lock, so that two evaluations of the same arm cannot overwrite each other's files.
  LOCK="$ARM/.mg_eval.lock"
  if ! mkdir "$LOCK" 2>/dev/null; then
    echo "[$NAME] SKIP: another evaluation holds $LOCK (stale? rm -r it)"; continue
  fi
  trap 'rm -rf "$LOCK"' EXIT
  # Pick the emptiest visible GPU unless GPU is set, skipping GPUs that report uncorrected ECC
  # errors (a faulty card looks idle).
  G="${GPU:-$(nvidia-smi --query-gpu=index,memory.used,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total \
              --format=csv,noheader,nounits \
              | awk -F, '($3==0 || $3==" [N/A]" || $3=="[N/A]") && ($4==0 || $4==" [N/A]" || $4=="[N/A]")' \
              | sort -t, -k2 -n | head -1 | cut -d, -f1)}"
  N=$(grep -c Lattice "$SRC" || echo 0)
  # Filter first: structures with many distinct elements can make the hull construction hang, and
  # degenerate geometry crashes spglib. Filtered structures count as failures in every table.
  EVAL_SRC="$ARM/gen_eval.extxyz"
  # MIN_DIST (default 0.5 A) is a crash pre-filter, not a quality criterion.
  if ! python tools/comparison/prep_for_evaluate.py --in "$SRC" --out "$EVAL_SRC" \
        --max-elements "${MAX_ELEMENTS:-6}" --min-dist "${MIN_DIST:-0.5}" >> "$ARM/mg_evaluate.log" 2>&1; then
    echo "[$NAME] FAILED at prep_for_evaluate (see $ARM/mg_evaluate.log)"
    rm -rf "$LOCK"; continue
  fi
  K=$(grep -c Lattice "$EVAL_SRC" || echo 0)
  echo "[$NAME] evaluating $K of $N structures on gpu $G (filtered out $((N-K)))"
  CUDA_VISIBLE_DEVICES="$G" mattergen-evaluate \
      --structures_path="$EVAL_SRC" \
      --relax=True \
      --structure_matcher=disordered \
      --save_as="$ARM/mg_metrics.json" \
      --save_detailed_as="$ARM/mg_metrics_detailed.json" \
      --structures_output_path="$ARM/mg_relaxed.extxyz" \
      > "$ARM/mg_evaluate.log" 2>&1 \
    || { echo "[$NAME] FAILED (see $ARM/mg_evaluate.log)"; rm -rf "$LOCK"; continue; }
  # The energy metrics must exist: if the reference hull cannot be built (e.g. an element without an
  # MP2020 terminal), the evaluator omits stable / SUN / E_hull for the whole set and still exits 0.
  echo -n "[$NAME] done -> "
  if ! python - "$ARM" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]+"/mg_metrics.json"))
g=lambda k: d.get(k,{}).get("value")
need=("frac_novel_unique_stable_structures","frac_stable_structures","avg_energy_above_hull_per_atom")
missing=[k for k in need if g(k) is None]
if missing:
    print("NO ENERGY METRICS -- missing "+", ".join(missing))
    print("  usually an element with no MP2020 terminal: grep the log for 'Missing terminal")
    print("  systems', then re-filter via prep_for_evaluate.py --drop-elements")
    sys.exit(1)
print(f"SUN={g('frac_novel_unique_stable_structures'):.3f} "
      f"stable={g('frac_stable_structures'):.3f} "
      f"E_hull={g('avg_energy_above_hull_per_atom'):.3f}")
PY
  then
    echo "[$NAME] FAILED: no energy metrics (see $ARM/mg_evaluate.log)"
    rm -rf "$LOCK"; continue
  fi
  rm -rf "$LOCK"; trap - EXIT
done
