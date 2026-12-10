#!/bin/bash
# A few-minute end-to-end check on one GPU: FK-ReMask generates 4 crystals with a shortened
# 100-step schedule, they are evaluated, and the band gaps are printed. The numbers are
# meaningless (4 crystals, short schedule); the test is that every stage runs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
O="${1:-$HERE/runs/smoke}"
steering-generate --checkpoint mattergen_base --prior-bank "$HERE/data/prior_bank_512x32.npz" \
  --fk-particles 4 --fk-every 5 --fk-temp 0.2 --fk-t-hi 0.7 --target-bg 2.4 --fk-lambda-bg 1 \
  --remask-mode remdm --remdm-sigma 0.1 --remask-schedule loop --remask-window 0.05,0.60 \
  --force-denoising-steps 100 --batch-size 4 --num-batches 1 --seed 0 --output-dir "$O"
python - "$O" <<'PY'
import json, sys
log = json.load(open(f"{sys.argv[1]}/fk_ess_log.json"))
print(f"FK-ReMask ran {len(log['events'])} selection events")
assert log["events"], "no selection event ran"
PY
"$HERE/scripts/evaluate.sh" "$O" bandgap
python - "$O" <<'PY'
import json, sys
d = json.load(open(f"{sys.argv[1]}/mg_metrics_detailed.json"))
g = json.load(open(f"{sys.argv[1]}/band_gap_metrics_relaxed.json"))
print(f"evaluated {len(d['stable'])} crystals; relaxed band gaps: {[round(x, 2) for x in g['values']]}")
PY
echo "SMOKE TEST PASSED"
