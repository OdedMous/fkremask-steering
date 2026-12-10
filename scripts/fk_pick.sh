#!/bin/bash
# FK-ReMask's final pick, as in the paper: relax all k = 8 final particles of every crystal and keep
# the one with the highest FK-ReMask reward on the relaxed structure (the rule Best-of-N uses, here
# applied to FK-ReMask's last population). Nothing before the final pick depends on it.
#
#   scripts/fk_pick.sh TASK OUT        TASK and OUT as given to scripts/generate.sh fk|cfg_fk
#
# For fk and cfg_fk, generate.sh writes all 8 x 512 final particles (--fk-keep-all) to OUT/combined,
# crystal-major. This script evaluates that pool (MatterSim relaxation of all 4096), picks one
# particle per crystal into OUT/relaxed_pick, and evaluates the 512 winners on their own relaxation,
# like every other arm. OUT/relaxed_pick is the FK-ReMask arm of the paper's tables.
#
# KIND=stock instead keeps the particles the sampler itself picked on the UNRELAXED structures
# (each shard's fk_keep_all.json), into OUT/stock_pick; it needs no pool evaluation.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK=${1:?TASK}; R=${2:?OUT}; KIND=${KIND:-relaxed}; K=8
P="$R/combined"
n=$(grep -c Lattice "$P/generated_crystals.extxyz" || true)
[ "$n" = $((512 * K)) ] || { echo "$P holds $n structures, expected $K x 512: run generate.sh fk|cfg_fk first" >&2; exit 2; }

if [ "$KIND" = stock ]; then
  A="$R/stock_pick"
  if [ ! -f "$A/generated_crystals.extxyz" ]; then
    R="$R" A="$A" K=$K python - <<'PY'
import json, os, re
from pathlib import Path
from ase.io import read, write
R, A, K = Path(os.environ["R"]), Path(os.environ["A"]), int(os.environ["K"])
shards = sorted((d for d in R.glob("c*") if re.fullmatch(r"c\d+", d.name)), key=lambda d: int(d.name[1:]))
frames = read(str(R / "combined/generated_crystals.extxyz"), ":")
win, start = [], 0
for d in shards:                       # combine_shards.py concatenates the shards in this order
    ka = json.loads((d / "fk_keep_all.json").read_text())
    assert ka["k"] == K and all(w // K == g for g, w in enumerate(ka["stock_winner_idx"]))
    win += [start + w for w in ka["stock_winner_idx"]]
    start += ka["n_frames"]
assert start == len(frames) and len(win) == 512, (start, len(frames), len(win))
A.mkdir(parents=True, exist_ok=True)
write(str(A / "generated_crystals.extxyz"), [frames[w] for w in win])
(A / "pick.json").write_text(json.dumps({"kind": "stock", "winner_idx": win}))
print(f"stock pick: 512 winners from {len(shards)} shards")
PY
  fi
  "$HERE/scripts/evaluate.sh" "$A" "$TASK"
  echo "[fk-pick stock] $A"; exit 0
fi
[ "$KIND" = relaxed ] || { echo "KIND must be relaxed or stock" >&2; exit 2; }

# FK-ReMask's own reward for each task (scripts/generate.sh), in build_best_of_k.py terms
GATE="--gate-model band_gap --gate-floor 0.5 --gate-mode penalty --gate-penalty -5"
SOLAR="--prop-model band_gap --target 1.3 --prop-scale 0.5001972288514624 --term jv_slme_alignn:33.7:7.85:1.0:0.5:5 --term jv_avg_hole_mass_alignn:0:0.708:1.0:0.5:5"
BULK="--prop-model jv_bulk_modulus_kv_alignn --target 150 --prop-scale 40.15"
EXTRA=""                               # reward terms evaluate.sh does not score
case "$TASK" in
  bandgap)       SEL="--prop-model band_gap --target 2.4 --prop-scale 1.0" ;;
  bulk)          SEL="--prop-model jv_bulk_modulus_kv_alignn --target 150 --prop-scale 1.0" ;;   # one term: the scale does not change the argmax
  slme)          SEL="--prop-model jv_slme_alignn --direction target --target 33.7 --prop-scale 7.85 $GATE" ;;
  holemass)      SEL="--prop-model jv_avg_hole_mass_alignn --direction target --target 0 --prop-scale 0.708 $GATE" ;;
  solar3|solar3_sigma0) SEL="$SOLAR" ;;
  solar4)        SEL="$SOLAR --term jv_bulk_modulus_kv_alignn:20:55.563:1.0" ;;
  bulk_val)      SEL="$BULK --term smact_valid:1:1:0.25"; EXTRA="smact_valid" ;;
  bulk_valnov)   SEL="$BULK --term smact_valid:1:1:0.25 --term novelty:1:1:0.1"; EXTRA="smact_valid novelty" ;;
  bulk_nov*)     SEL="$BULK --term novelty:1:1:${TASK#bulk_nov}"; EXTRA="novelty" ;;
  *) echo "unknown TASK $TASK" >&2; exit 2 ;;
esac

"$HERE/scripts/evaluate.sh" "$P" "$TASK"
for m in $EXTRA; do
  f="$P/prop_${m}_metrics_relaxed.json"; [ -f "$f" ] && continue
  python "$HERE/tools/comparison/eval_property.py" --structures-path "$P/mg_relaxed.extxyz" \
         --prop-model $m --target 1 --tol 0 --output "$f"
done
A="$R/relaxed_pick"
if [ ! -f "$A/generated_crystals.extxyz" ]; then
  python "$HERE/tools/comparison/build_best_of_k.py" --pool "$P" --k $K --select-on relaxed $SEL --out "$A"
  # the selection copies the winners' values from the pool's relaxation; drop them so the winners
  # are scored on their own relaxation, like every other arm
  rm -f "$A"/prop_*_metrics_*.json "$A"/band_gap_metrics_*.json "$A"/mg_*.json "$A"/mg_relaxed.extxyz
fi
"$HERE/scripts/evaluate.sh" "$A" "$TASK"
echo "[fk-pick relaxed] $A"
