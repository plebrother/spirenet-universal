# Stop the distillation run, re-apply the patch from the pristine sources, and start again:
#   KEEP=1  continue from the run's latest checkpoint (default: delete the run and start from the init checkpoint)
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/finetune-2p
RD=work/spirenet/runs/DISTILL-6char-1to4
if pgrep -f "spire.train --config" >/dev/null; then
  touch $RD/STOP; for i in $(seq 1 90); do pgrep -f "spire.train --config" >/dev/null || break; sleep 5; done
fi
pkill -f "spire.train --config"; sleep 2; pkill -f "[s]pawn_main"; pkill -f "SpireHost.dll --serve"; sleep 2
ls work/spire.orig/kickstart.py >/dev/null || { echo "no pristine copy"; exit 1; }
for f in kickstart trainstep learner; do cp work/spire.orig/$f.py work/spirenet/py/spire/$f.py; done
( source work/env.sh; python -B /root/autodl-tmp/finetune-2p/scripts/patch_multiteacher.py; python -B -c "import spire.trainstep as t; import inspect; print('coarse buckets in bucket_micros:', 'SPIRE_KICK_BUCKETS' in inspect.getsource(t.bucket_micros))" 2>&1 | grep -v "arn" )
[ "${KEEP:-0}" = 1 ] || rm -rf $RD
rm -f $RD/STOP
cat work/train.log >> work/train.prev.log 2>/dev/null; rm -f work/train.log
bash scripts/train.sh
