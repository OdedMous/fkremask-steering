#!/bin/bash
# Best-of-N baselines (Best-of-N and CFG + Best-of-N). For each of the 512 prior-bank slots,
# N candidates are drawn from the slot's own initial noise, every candidate is relaxed and scored
# with the same predictor(s) FK-ReMask uses as reward, and the best one is kept.
#
#   scripts/best_of_n.sh BASE TASK SEED ROOT [K]
#
#   BASE  mattergen | cfg      which sampler draws the candidates
#   TASK  bandgap slme holemass bulk solar3 solar4   (cfg: bandgap or bulk)
#   ROOT  directory holding the 8 candidate slices ROOT/j0 .. ROOT/j7, each made by
#         scripts/generate.sh BASE TASK SEED ROOT/jJ J      (J = 0..7; for BASE=mattergen pass TASK=-)
#   K     8 (default) or 4. K=4 keeps candidates 0..3 of every slot: the equal-NFE baseline of
#         Appendix I. Supported for TASK=bandgap.
#
# Writes ROOT/pool (8 x 512 = 4096 candidates, slot-major, evaluated) and ROOT/bon_<TASK>_k<K>.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE=${1:?BASE}; TASK=${2:?TASK}; SEED=${3:?SEED}; R=${4:?ROOT}; K=${5:-8}
P="$R/pool/combined"
if [ ! -f "$P/generated_crystals.extxyz" ]; then
  mkdir -p "$P"
  R="$R" python - <<'PY'
import os
from pathlib import Path
from ase.io import read, write
R = Path(os.environ["R"])
cols = [read(R / f"j{j}/combined/generated_crystals.extxyz", index=":") for j in range(8)]
assert all(len(c) == 512 for c in cols), [len(c) for c in cols]
# slot-major: position i*8 + j is candidate j of slot i, which is how build_best_of_k groups them
bad = [i for i in range(512) if len({len(cols[j][i]) for j in range(8)}) != 1]
assert not bad, f"slots whose candidates disagree on atom count: {bad[:10]}"
write(str(R / "pool/combined/generated_crystals.extxyz"), [cols[j][i] for i in range(512) for j in range(8)])
print("pool: 4096 candidates")
PY
fi
"$HERE/scripts/evaluate.sh" "$P" "$TASK"
if [ "$K" != 8 ]; then
  [ "$TASK" = bandgap ] || { echo "K=$K is supported for TASK=bandgap only" >&2; exit 2; }
  SUB="$R/pool_k$K"
  [ -f "$SUB/generated_crystals.extxyz" ] || python "$HERE/tools/comparison/subset_pool.py" --pool "$P" --k 8 --keep "$K" --out "$SUB"
  P="$SUB"
fi
# FK-ReMask's own reward for each task (scripts/generate.sh), the same rule scripts/fk_pick.sh uses
case "$TASK" in
  bandgap)  SEL="--prop-model band_gap --target 2.4 --prop-scale 1.0" ;;
  bulk)     SEL="--prop-model jv_bulk_modulus_kv_alignn --target 150 --prop-scale 1.0" ;;
  slme)     SEL="--prop-model jv_slme_alignn --direction target --target 33.7 --prop-scale 7.85 --gate-model band_gap --gate-floor 0.5 --gate-mode penalty --gate-penalty -5" ;;
  holemass) SEL="--prop-model jv_avg_hole_mass_alignn --direction target --target 0 --prop-scale 0.708 --gate-model band_gap --gate-floor 0.5 --gate-mode penalty --gate-penalty -5" ;;
  solar3)   SEL="--prop-model band_gap --target 1.3 --prop-scale 0.5001972288514624 --term jv_slme_alignn:33.7:7.85:1.0:0.5:5 --term jv_avg_hole_mass_alignn:0:0.708:1.0:0.5:5" ;;
  solar4)   SEL="--prop-model band_gap --target 1.3 --prop-scale 0.5 --term jv_slme_alignn:33.7:7.85:1.0:0.5:5 --term jv_avg_hole_mass_alignn:0:0.708:1.0:0.5:5 --term jv_bulk_modulus_kv_alignn:20:55.563:1.0" ;;
  *) echo "unknown TASK $TASK" >&2; exit 2 ;;
esac
OUT="$R/bon_${TASK}_k$K"
if [ ! -f "$OUT/generated_crystals.extxyz" ]; then
  python "$HERE/tools/comparison/build_best_of_k.py" --pool "$P" --k "$K" --select-on relaxed $SEL --out "$OUT"
  # The selection step copies the winners' property values from the pool's relaxation. Drop them so
  # the winners are scored on their own relaxation, like every other arm.
  rm -f "$OUT"/prop_*_metrics_*.json "$OUT"/band_gap_metrics_*.json "$OUT"/mg_*.json "$OUT"/mg_relaxed.extxyz
fi
"$HERE/scripts/evaluate.sh" "$OUT" "$TASK"
echo "[best-of-$K] $OUT"
