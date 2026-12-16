#!/usr/bin/env bash
# Tamara (2026-12-03, user approved "Yes, defer it": run A's K400 whole-video probe deferred so Tamara can train
# tier-1 arms after the probe trust study): tier-1 arms on GPUs 0-3, world 4 x 64 (global batch 256; the NOTS
# setting, so a Tamara arm runs exactly the recipe of the same arm on NOTS, Pool's coding_sample included), one at a
# time, from the frozen tier-1 snapshot (snapshots/tier1, the NOTS copy, md5 checked, read-only). GPUs 4-7 are left
# to the wide-grid fast probes (tmux tier1_probes; this script sets its GPU list to "4 5 6 7" when it starts), so a
# probe never shares a training GPU.
# Start: once the trust queue (tmux sigreg_trust) has logged "trust queue finished" and its session has ended, and
# GPUs 0-3 have no compute process for two checks 5 minutes apart.
# Arm order: the cheap arms (cost <= 1.5) from the end of tier1_arms.py backwards; NOTS takes the list from the
# front, Fuwen from the very end (the six combined-target arms first). Claims in ~/xfer/tier1/claims/<run> (shared
# with Fuwen; the Mac controller writes NOTS claims there): created with noclobber, re-read after 30 s; an arm
# claimed by another site is skipped, one claimed by tamara is resumed (the trainer continues from
# checkpoint_last.pt). Each arm: calibration (unless it gives gamma), training compiled, stopped cleanly after e060;
# every milestone (e015, e030, e045, e060) is copied to runs/<run>/ with config.json and calibration, md5 file
# written last (tier1_probes.sh takes it from there). If a trainer ends without stopped_epoch060.json the claim
# becomes "tamara FAILED ..." and this script stops (no burning through arms).
#   tmux new -d -s tier1_tamara "bash /scratch/CLUSTER_USER/snapshots/tier1_tamara/tier1_tamara.sh >> ~/mixbuild_logs/tier1_tamara.log 2>&1"
set -uo pipefail
set -f
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 T=/scratch/CLUSTER_USER/runs C=$HOME/xfer/tier1/claims L=$HOME/mixbuild_logs
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
GPUS=0,1,2,3 PROBE_GPUS="4 5 6 7"
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPUS
export TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') $*"; }
busy03() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c -F -f <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1<4{print $2}'); }

until grep -q "trust queue finished" $L/sigreg_redo.log && ! tmux has-session -t sigreg_trust 2>/dev/null; do sleep 300; done
log "trust queue finished; fast probes now on GPUs $PROBE_GPUS"
echo "$PROBE_GPUS" > /scratch/CLUSTER_USER/snapshots/tier1_probes/gpus.tmp && mv /scratch/CLUSTER_USER/snapshots/tier1_probes/gpus.tmp /scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
until [ "$(busy03)" = 0 ] && sleep 300 && [ "$(busy03)" = 0 ]; do log "GPUs 0-3 still in use, waiting"; sleep 300; done
log "GPUs 0-3 free: tier-1 arms start"
mkdir -p "$C" "$R" "$TORCHINDUCTOR_CACHE_DIR"

handoff() {   # run: copy new milestones to runs/<run>/, md5 last
  local run=$1 ep
  for ep in 015 030 045 060; do
    local ck=checkpoint_epoch$ep.pt
    [ -f "$R/$run/$ck" ] && [ ! -f "$T/$run/$ck.md5" ] || continue
    mkdir -p "$T/$run"
    cp -a "$R/$run/$ck" "$R/$run/config.json" "$T/$run/" && { [ ! -d "$R/$run/calibration" ] || cp -a "$R/$run/calibration" "$T/$run/"; } \
      && (cd "$R/$run" && md5sum "$ck" > "$T/$run/$ck.md5.tmp") && (cd "$T/$run" && md5sum -c --quiet "$ck.md5.tmp") \
      && mv "$T/$run/$ck.md5.tmp" "$T/$run/$ck.md5" && log "$run e$ep handed off"
  done
}
claim() {     # run: 0 if this site holds (or now takes) the arm
  local f=$C/$1
  if ( set -C; echo "tamara $(date +%F_%T)" > "$f" ) 2>/dev/null; then
    sleep 30; head -1 "$f" | grep -q '^tamara' && return 0
    log "$1: claim lost to $(head -1 "$f")"; return 1
  fi
  head -1 "$f" | grep -q '^tamara' && ! head -1 "$f" | grep -q FAILED
}

cd "$SNAP"
python3 scripts/tamara/tier1_arms.py --world 4 --json > "$R/arms_world4.json"
order=$(python3 -c "
import json; a = json.load(open('$R/arms_world4.json'))
print(' '.join(str(i) for i in reversed(range(len(a))) if a[i]['cost'] <= 1.5))")
for i in $order; do
  spec=$(python3 -c "
import json; a = json.load(open('$R/arms_world4.json'))[$i]
print(a['name'], a['arm'], a['seed'], int(a['calibrate']), a['gamma'] if a['gamma'] is not None else '-', ' '.join(a['set']))")
  read -r run arm seed cal gamma sets <<< "$spec"
  [ -f "$R/$run/stopped_epoch060.json" ] && continue
  claim "$run" || continue
  log "arm $run ($arm, seed $seed): $sets"
  RUNNER="python -W ignore -m torch.distributed.run --standalone --master-port 29610 --nproc_per_node=4 scripts/natural/train_nlp.py \
    --size vit_tiny --arm $arm --data $DATA --workers 10 --batch 256 --seed $seed --compile --no-wandb"
  mkdir -p "$R/$run"
  if [ "$cal" = 1 ] && [ ! -f "$R/$run/calibration/calibration.json" ]; then
    rm -rf "$R/$run/calibration"
    $RUNNER --out "$R/$run/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $sets > "$R/$run/calibration.log" 2>&1
    if [ ! -f "$R/$run/calibration/calibration.json" ]; then
      log "$run calibration failed: $(tail -2 "$R/$run/calibration.log")"
      echo "tamara FAILED calibration $(date +%F_%T)" > "$C/$run"; log "stopping"; exit 1
    fi
  fi
  G="--gamma-file $R/$run/calibration/calibration.json"; [ "$cal" = 1 ] || G="--gamma $gamma"
  $RUNNER --out "$R/$run" --stop-epoch 60 $G --set $sets >> "$R/$run/train.log" 2>&1 &
  t=$!
  while kill -0 $t 2>/dev/null; do handoff "$run"; sleep 300; done
  wait $t; rc=$?
  handoff "$run"
  log "$run trainer exited $rc: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
  if [ ! -f "$R/$run/stopped_epoch060.json" ]; then
    echo "tamara FAILED trainer rc $rc $(date +%F_%T)" > "$C/$run"; log "$run did not reach e060: stopping"; exit 1
  fi
done
log "tier-1 arms on Tamara finished"
