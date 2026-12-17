#!/usr/bin/env bash
# Greedy evaluation of the distillation run: every character solo, plus fixed mixed lineups for 2-4 seats, on the same
# seeds each time.   bash scripts/deval.sh [checkpoint]   (default: the run's ckpt/latest.pt)   SEEDS=100 by default
set -euo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"; W="$B/work"
source "$W/env.sh"
RUN="$(python -c "import json; print(json.load(open('$W/run.json'))['run_name'])")"
SEEDS="${SEEDS:-100}"
SRC="${1:-$W/spirenet/runs/$RUN/ckpt/latest.pt}"
TAG="${TAG:-$(python -c "import torch; c=torch.load('$SRC', map_location='cpu', weights_only=False)['counters']; print(f\"u{c['updates']:05d}-{c['samples_seen']//1000000}M\")")}"
OUT="$W/evals/distill/$TAG"; mkdir -p "$OUT"; CK="$OUT/ckpt.pt"; cp "$SRC" "$CK"
# PART=solo | multi | all (default): which lineups to play
python - "$OUT" "$SEEDS" "${PART:-all}" <<'PY'
import json, sys
p = json.load(open("/root/autodl-tmp/finetune-2p/panel-regent-1to4-200.json"))
p["name"] = "distill"; p["seeds"] = p["seeds"][:int(sys.argv[2])]
solo = ["DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT"]
multi = ["DEFECT+IRONCLAD", "FOOL+SILENT", "NECROBINDER+REGENT",
         "DEFECT+REGENT+SILENT", "FOOL+IRONCLAD+NECROBINDER", "DEFECT+FOOL+IRONCLAD+NECROBINDER"]
p["lineups"] = {"solo": solo, "multi": multi, "all": solo + multi}[sys.argv[3]]
json.dump(p, open(sys.argv[1] + "/panel.json", "w"))
PY
(
  while sleep 60; do
    EP="$(ls "$OUT"/*/*.episodes.jsonl 2>/dev/null | head -1 || true)"; [ -n "$EP" ] || continue
    if [ $(( $(date +%s) - $(stat -c %Y "$EP") )) -gt "${STALL_S:-900}" ]; then
      EV="$(pgrep -f "habit_eval --checkpoint $CK" | head -1 || true)"; [ -n "$EV" ] || continue
      H="$(ps -o pid= --sort=-cputime --ppid "$EV" | head -1 || true)"
      [ -n "$H" ] && { echo "watchdog: killing host $H" >&2; kill $H; touch "$EP"; }
    fi
  done
) &
WD=$!; trap 'kill $WD 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES="${EVAL_GPU:-1}" python -B -m spire.habit_eval --checkpoint "$CK" --host-config configs/hosts/linux.toml \
  --panel "$OUT/panel.json" --habit baseline --commit-select on --removal-rule configs/removal-ratings.json \
  --rules-mode free --envs "${ENVS:-16}" --device cuda:0 --gamelog-games 0 --out "$OUT" > "$OUT/log" 2>&1 || true
kill $WD 2>/dev/null || true
python "$B/scripts/analyze.py" "$OUT/games.jsonl" | grep "n=" | tee "$OUT/summary.txt"
rm -f "$CK"
echo "DEVAL-DONE $TAG $(date +%T)"
