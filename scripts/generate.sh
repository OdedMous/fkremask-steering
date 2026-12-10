#!/bin/bash
# Generate one arm: 512 crystals from one prior bank (seed), written as shards then combined.
#
#   scripts/generate.sh METHOD TASK SEED OUT [J]
#
#   METHOD  mattergen | cfg | fk | cfg_fk
#   TASK    fk:      bandgap slme holemass bulk solar3 solar4 solar3_sigma0
#                    bulk_val bulk_valnov bulk_nov0.1 bulk_nov0.5 bulk_nov1.0 bulk_nov2.0
#           cfg, cfg_fk: bandgap bulk          mattergen: ignored (use -)
#   SEED    0 | 1 | 2   (which prior bank; arms with the same SEED share initial noise slot by slot)
#   OUT     output directory; OUT/combined/generated_crystals.extxyz holds the 512 crystals.
#           fk, cfg_fk: it holds all 8 final particles of each crystal (8 x 512, --fk-keep-all);
#           then scripts/fk_pick.sh TASK OUT makes the paper's arm, OUT/relaxed_pick, by
#           relaxing the 8 and keeping the one with the best reward.
#   J       mattergen and cfg only: candidate index 0..7 for a Best-of-N pool (default 0).
#           J=0 is the plain MatterGen / CFG arm itself.
#
# SHARD=<offset> runs a single shard (to spread one arm over several GPUs); then run
# `python tools/comparison/combine_shards.py OUT` once every shard is done.
# Batch shapes are fixed per task: the ALIGNN graph-construction watchdog is a
# wall-clock timeout, so the batch shape can change which structures it skips.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METHOD=${1:?METHOD}; TASK=${2:?TASK}; SEED=${3:?SEED}; OUT=${4:?OUT}; J=${5:-0}
case "$SEED" in 0) BANK="$HERE/data/prior_bank_512x32.npz";; 1|2) BANK="$HERE/data/prior_bank_512x32_s$SEED.npz";;
  *) echo "SEED must be 0, 1 or 2" >&2; exit 2;; esac
export FK_NOVELTY_INDEX="${FK_NOVELTY_INDEX:-$HERE/data/reference_reduced_formulas.json}"
GEN=steering-generate
FK="--fk-particles 8 --fk-every 20 --fk-temp 0.2 --fk-t-hi 0.7"
REMASK="--remask-mode remdm --remdm-sigma 0.1 --remask-schedule loop --remask-window 0.05,0.60"
BULK="--fk-prop jv_bulk_modulus_kv_alignn:150:40.15:1.0"
SLME="--fk-prop jv_slme_alignn:33.7:7.85:1.0:0.5:5"
HOLE="--fk-prop jv_avg_hole_mass_alignn:0:0.708:1.0:0.5:5"
SOLAR="--target-bg 1.3 --fk-lambda-bg 1.9992113956652047 $SLME $HOLE"
pick() {  # J -> the extra flags of one Best-of-N candidate slice
  if [ "$J" = 0 ]; then echo "--seed 0"; else echo "--seed $J --prior-bank-particle $J"; fi; }
unset ALIGNN_GRAPH_TIMEOUT; TO=""
case "$METHOD" in
  mattergen) CK=mattergen_base; ARGS="$(pick)"; SHAPE="32 4" ;;
  cfg)
    case "$TASK" in bandgap) CK=dft_band_gap; P=dft_band_gap:2.4;; bulk) CK=ml_bulk_modulus; P=ml_bulk_modulus:150;;
      *) echo "cfg: TASK must be bandgap or bulk" >&2; exit 2;; esac
    ARGS="--cfg-guidance-factor 2.0 --cfg-property $P $(pick)"; SHAPE="16 8"; TO=60 ;;
  fk)
    CK=mattergen_base
    case "$TASK" in
      bandgap)       ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 1"; SHAPE="32 1" ;;
      bulk)          ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $BULK"; SHAPE="8 4"; TO=60 ;;
      slme)          ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $SLME"; SHAPE="16 2"; TO=60 ;;
      holemass)      ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $HOLE"; SHAPE="8 4"; TO=60 ;;
      solar3)        ARGS="$FK $SOLAR $REMASK"; SHAPE="16 2" ;;
      solar3_sigma0) ARGS="$FK $SOLAR"; SHAPE="16 2" ;;          # re-masking ablation (no ReMDM)
      solar4)        ARGS="$FK $SOLAR --fk-prop jv_bulk_modulus_kv_alignn:20:55.563:1.0 $REMASK"; SHAPE="16 2"; TO=60 ;;
      bulk_val)      ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $BULK --fk-prop smact_valid:1:1:0.25"; SHAPE="8 4"; TO=60 ;;
      bulk_valnov)   ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $BULK --fk-prop smact_valid:1:1:0.25 --fk-prop novelty:1:1:0.1"; SHAPE="8 4"; TO=60 ;;
      bulk_nov*)     W=${TASK#bulk_nov}; ARGS="$FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $BULK --fk-prop novelty:1:1:$W"; SHAPE="8 4"; TO=60 ;;
      *) echo "fk: unknown TASK $TASK" >&2; exit 2 ;;
    esac
    ARGS="$ARGS --seed 0 --fk-keep-all" ;;
  cfg_fk)
    TO=60; SHAPE="8 4"
    case "$TASK" in
      bandgap) CK=dft_band_gap; ARGS="--cfg-guidance-factor 2.0 --cfg-property dft_band_gap:2.4 $FK $REMASK --target-bg 2.4 --fk-lambda-bg 1" ;;
      bulk)    CK=ml_bulk_modulus; ARGS="--cfg-guidance-factor 2.0 --cfg-property ml_bulk_modulus:150 $FK $REMASK --target-bg 2.4 --fk-lambda-bg 0 $BULK" ;;
      *) echo "cfg_fk: TASK must be bandgap or bulk" >&2; exit 2 ;;
    esac
    ARGS="$ARGS --seed 0 --fk-keep-all" ;;
  *) echo "unknown METHOD $METHOD" >&2; exit 2 ;;
esac
[ -n "$TO" ] && export ALIGNN_GRAPH_TIMEOUT=$TO
read BS NB <<< "$SHAPE"; STEP=$((BS * NB))
OFFS=${SHARD:-$(seq -s ' ' 0 $STEP 511)}
for OFF in $OFFS; do
  D="$OUT/c$OFF"
  if [ -f "$D/generated_crystals.extxyz" ]; then echo "[skip] $D exists"; continue; fi
  echo "[gen] $METHOD $TASK seed=$SEED J=$J shard c$OFF ($BS x $NB)"
  $GEN --checkpoint $CK --prior-bank "$BANK" $ARGS \
       --batch-size $BS --num-batches $NB --seeds-offset $OFF --output-dir "$D"
done
if [ -z "${SHARD:-}" ]; then python "$HERE/tools/comparison/combine_shards.py" "$OUT"; fi
