#!/usr/bin/env bash
# Build the distillation run: teachers.json, run config, init checkpoint. Does not start training.
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
B=/root/autodl-tmp/finetune-2p; W=$B/work; T=$B/teachers/unified
CHARS="${CHARS:-DEFECT,FOOL,IRONCLAD,NECROBINDER,REGENT,SILENT}"
SRC="${SRC:-$W/spirenet/runs/FT-regent-1to4/ckpt/latest.pt}"
RUN="${RUN:-DISTILL-6char-1to4}"
python3 - "$CHARS" "$T" > $B/teachers/teachers.json <<'PY'
import json, sys
import os
d = {c: f"{sys.argv[2]}/{c}.pt" for c in sys.argv[1].split(",")}
if os.environ.get("TEACHER_DEVICE", "cuda:1"):  # the card the teachers run on ("" = the learner's)
    d["_device"] = os.environ.get("TEACHER_DEVICE", "cuda:1")
d["_compile"] = os.environ.get("TEACHER_COMPILE", "1") == "1"  # torch.compile the teachers (much less host time)
d["_solo_only"] = os.environ.get("TEACHER_SOLO_ONLY", "1") == "1"  # no teacher term on samples of multi-seat games
print(json.dumps(d, indent=1))
PY
cat $B/teachers/teachers.json
source "$W/env.sh"
python -B "$B/scripts/make_config.py" --ckpt "$SRC" --out "$W/run-distill.json" --run-name "$RUN" \
  --chars "$CHARS" --teachers "$B/teachers/teachers.json" --strict-masks --random-ban 0 \
  --hosts "${HOSTS:-480}" --hosts-per-actor 120 --max-batch 128 --micro-tokens "${MICRO:-131072}" \
  --learner-graphs "${LGRAPHS:-off}" --warmup-updates "${WARMUP:-100}" ${EXTRA:-} 2>&1 | grep -v "warn\|Warn"
python -B "$B/scripts/convert_ckpt.py" --config "$W/run-distill.json" --ckpt "$SRC" --out "$W/init-distill.pt" 2>&1 | grep -v "warn\|Warn"
