#!/bin/bash
# Canonical evaluation of one arm directory (holding generated_crystals.extxyz):
#   1. MatterGen's evaluator: MatterSim relaxation, validity, uniqueness, novelty, stability
#      (energy above the MP2020 hull) and SUN  ->  mg_metrics_detailed.json, mg_relaxed.extxyz
#   2. the property predictors on the generated (raw) and relaxed structures, both views
#      ->  band_gap_metrics_{raw,relaxed}.json, prop_<model>_metrics_{raw,relaxed}.json
# The paper's tables use the relaxed view.
#
#   scripts/evaluate.sh ARM_DIR TASK        TASK as in generate.sh (bandgap, bulk, solar3, ...)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
A=${1:?ARM_DIR}; TASK=${2:?TASK}
export ALIGNN_GRAPH_TIMEOUT=${ALIGNN_GRAPH_TIMEOUT:-600}
[ -f "$A/mg_metrics_detailed.json" ] || "$HERE/tools/comparison/evaluate_arm.sh" "$A"
BG=2.4; PROPS=""
case "$TASK" in
  bandgap)          ;;
  slme)             PROPS="jv_slme_alignn:25:0" ;;
  holemass)         PROPS="jv_avg_hole_mass_alignn:0.15:0.15" ;;
  bulk|bulk_*)      PROPS="jv_bulk_modulus_kv_alignn:150:15" ;;
  solar3*)          BG=1.3; PROPS="jv_slme_alignn:25:0 jv_avg_hole_mass_alignn:0.15:0.15" ;;
  solar4)           BG=1.3; PROPS="jv_slme_alignn:25:0 jv_avg_hole_mass_alignn:0.15:0.15 jv_bulk_modulus_kv_alignn:20:5" ;;
  *) echo "unknown TASK $TASK" >&2; exit 2 ;;
esac
# the band gap is scored for every task: it is the target of one and the gate of the others
for v in raw:generated_crystals relaxed:mg_relaxed; do
  f="$A/band_gap_metrics_${v%%:*}.json"; [ -f "$f" ] && continue
  python "$HERE/tools/comparison/eval_bandgap.py" --structures-path "$A/${v#*:}.extxyz" \
         --target-bg $BG --tol 0.1 --output "$f"
done
for p in $PROPS; do
  IFS=: read model tgt tol <<< "$p"
  for v in raw:generated_crystals relaxed:mg_relaxed; do
    f="$A/prop_${model}_metrics_${v%%:*}.json"; [ -f "$f" ] && continue
    python "$HERE/tools/comparison/eval_property.py" --structures-path "$A/${v#*:}.extxyz" \
           --prop-model $model --target $tgt --tol $tol --output "$f"
  done
done
echo "[eval] $A done"
