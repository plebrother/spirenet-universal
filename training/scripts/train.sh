#!/usr/bin/env bash
# Start (or continue) the two-seat fine-tune in the background. Log: work/train.log
#   bash scripts/train.sh            start / resume
#   bash scripts/train.sh stop       finish the current episodes, write a checkpoint, exit
# Training state is in work/spirenet/runs/<run_name>/ (ckpt/latest.pt, ckpt/u<N>.pt, metrics.jsonl, episodes.jsonl).
set -euo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"; W="$B/work"
source "$W/env.sh"
RUN="$(python -c "import json; print(json.load(open('$W/run.json'))['run_name'])")"
RD="$W/spirenet/runs/$RUN"
if [ "${1:-}" = stop ]; then touch "$RD/STOP"; echo "STOP written; the run exits after its final checkpoint (watch work/train.log)"; exit 0; fi
if pgrep -f "spire.train --config $W/run.json" >/dev/null; then echo "already running"; exit 1; fi
if [ -f "$RD/ckpt/latest.pt" ]; then ARGS=(--resume); else ARGS=(--resume --resume-from "$W/init.pt"); fi
nohup python -B -m spire.train --config "$W/run.json" "${ARGS[@]}" >>"$W/train.log" 2>&1 &
echo "started (pid $!), run dir $RD"
echo "progress:  python $B/scripts/status.py      log:  tail -f $W/train.log"
