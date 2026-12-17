#!/usr/bin/env bash
# teval.sh <checkpoint> <CHAR> <tag> <gpu>: that checkpoint plays CHAR solo on the first SEEDS seeds (A10)
set -euo pipefail
B=/root/autodl-tmp/finetune-2p; W=$B/work; source "$W/env.sh"
CK="$1"; CH="$2"; TAG="$3"; export CUDA_VISIBLE_DEVICES="${4:-1}"
OUT="$W/evals/teach/$TAG"; mkdir -p "$OUT"
python - "$CH" "$OUT" "${SEEDS:-200}" <<'PY'
import json, sys
p = json.load(open("/root/autodl-tmp/finetune-2p/panel-regent-1to4-200.json"))
p["name"] = "teach-" + sys.argv[1]; p["seeds"] = p["seeds"][:int(sys.argv[3])]; p["lineups"] = sys.argv[1].split(",")
json.dump(p, open(sys.argv[2] + "/panel.json", "w"))
PY
python -B -m spire.habit_eval --checkpoint "$CK" --host-config configs/hosts/linux.toml --panel "$OUT/panel.json" \
  --habit baseline --commit-select on --removal-rule configs/removal-ratings.json --rules-mode free --envs 16 \
  --device cuda:0 --gamelog-games 0 --out "$OUT" > "$OUT/log" 2>&1 || true
python "$B/scripts/analyze.py" "$OUT/games.jsonl" > "$OUT/summary.txt" 2>&1 || true
echo "TEVAL $TAG $(grep -m1 'n=' "$OUT/summary.txt" | cut -c1-110)"
