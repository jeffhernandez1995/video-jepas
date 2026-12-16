#!/usr/bin/env bash
# Fuwen (2026-12-05): one extra tier-1 arm, the base recipe exactly as t1b1 (arm B, h1-2-4, Pool, seed 1) at world
# 8 x 32 under its own name t1b1w8_..., to test the GPU split (user 12-05 13:25 "Yes, add it"), as Fuwen's next arm
# after the one it trains now. The live runner (tier1_site.sh, md5 00156b67, bash pid RUNNER_PID) has a fixed
# order and its trainer shares the pane's process group, so this waits for a "<arm> trainer exited" line with the
# arm's e030 present and no new trainer started (the next take() sleeps 30 s), stops that runner by pid, puts back
# any claim it took in the gap, hands off the finished arm's milestones (the old runner's sidecar ends with it),
# runs the extra arm with the runner's own steps (frozen snapshots/tier1 code, uncompiled calibration, compiled
# training, --stop-epoch 30, milestones to ~/xfer/tier1/<run>/ md5 last), then runs tier1_site_v2.sh fuwen
# (md5 8e980c05), the successor that tmux tier1_fuwen_v2 was waiting to start. If the old runner stops by itself
# (an arm FAILED), nothing more starts. Runs in tmux tier1_fuwen_v2 in place of that waiter.
set -uo pipefail
set -f
RUNNER_PID=${RUNNER_PID:?} OLDLOG=$HOME/mixbuild_logs/tier1_fuwen2.log
SRC=t1b1_emamse_m90_h124_pool_k710_vitt RUN=t1b1w8_emamse_m90_h124_pool_k710_vitt
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 C=$HOME/xfer/tier1/claims OUT=$HOME/xfer/tier1
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
WORLD=8 PORT=29600 STOP=30 MS="015 030"
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
export LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
log() { echo "$(date +'%F %T') $*"; }
handoff() {   # as tier1_site_v2.sh
  local run=$1 ep
  for ep in $MS; do
    local ck=checkpoint_epoch$ep.pt
    [ -f "$R/$run/$ck" ] && [ ! -f "$OUT/$run/$ck.md5" ] || continue
    mkdir -p "$OUT/$run"
    cp -a "$R/$run/$ck" "$R/$run/config.json" "$OUT/$run/" && { [ ! -d "$R/$run/calibration" ] || [ -d "$OUT/$run/calibration" ] || cp -a "$R/$run/calibration" "$OUT/$run/"; } \
      && (cd "$R/$run" && md5sum "$ck" > "$OUT/$run/$ck.md5.tmp") && (cd "$OUT/$run" && md5sum -c --quiet "$ck.md5.tmp") \
      && mv "$OUT/$run/$ck.md5.tmp" "$OUT/$run/$ck.md5" && log "$run e$ep handed off"
  done
}
( set -C; echo "fuwen $(date +%F_%T) (extra base copy: t1b1's recipe at world 8x32, seed 1; user 12-05 13:25 \"Yes, add it\")" > "$C/$RUN" ) 2>/dev/null \
  || head -1 "$C/$RUN" | grep -q '^fuwen' || { log "claim $RUN held by $(head -1 "$C/$RUN"); nothing done"; exit 1; }
tr "\\0" " " < /proc/$RUNNER_PID/cmdline 2>/dev/null | grep -q -- "tier1_site.sh fuwen" || { log "runner pid $RUNNER_PID not found; nothing done"; exit 1; }
n0=$(grep -c "trainer exited" "$OLDLOG")
log "waiting for the next arm exit of the runner (pid $RUNNER_PID; $n0 exits so far)"
while :; do
  until [ "$(grep -c "trainer exited" "$OLDLOG")" -gt "$n0" ]; do
    kill -0 $RUNNER_PID 2>/dev/null || break 2
    sleep 2
  done
  line=$(grep "trainer exited" "$OLDLOG" | tail -1); n0=$(grep -c "trainer exited" "$OLDLOG")
  A=$(echo "$line" | awk '{print $3}'); TX=$(date -d "$(echo "$line" | awk '{print $1" "$2}')" +%s)
  log "seen: $line"
  [ -f "$R/$A/checkpoint_epoch030.pt" ] || { log "$A has no e030: the old runner stops itself (FAILED claim)"; continue; }
  if pgrep -P $RUNNER_PID -f train_nlp.py >/dev/null; then log "the runner already started its next trainer: waiting for the next gap"; continue; fi
  kill $RUNNER_PID && STOPPED=1 && log "old runner (pid $RUNNER_PID) stopped after $A; no trainer was running"
  sleep 3
  for f in "$C"/t1*; do      # a claim the old runner took in the gap goes back to what it was
    case $f in *.want|*.denied|*.tmp|*.taking.*|*/$RUN) continue ;; esac
    [ $(stat -c %Y "$f") -ge $((TX - 2)) ] || continue
    l=$(head -1 "$f")
    if [[ "$l" =~ ^fuwen\ [^\ ]+\ \(was:\ (.*)\)$ ]]; then
      echo "${BASH_REMATCH[1]}" > "$f.tmp" && mv "$f.tmp" "$f" && log "$(basename $f): claim restored to \"${BASH_REMATCH[1]}\""
    elif [[ "$l" =~ ^fuwen\ [0-9_:-]+$ ]]; then
      rm -f "$f" && log "$(basename $f): free claim taken in the gap removed"
    fi
  done
  sleep 150; handoff "$A"
  break
done
if kill -0 $RUNNER_PID 2>/dev/null; then log "runner still alive; stopping here"; exit 1; fi
if [ -z "${STOPPED:-}" ] && tail -2 "$OLDLOG" | grep -q "this runner stops"; then
  log "the old runner stopped on a failure: nothing more starts"; exit 1
fi
for k in $(seq 30); do tmux has-session -t =tier1_fuwen 2>/dev/null || break; sleep 2; done
cd "$SNAP"
spec=$(python3 scripts/tamara/tier1_arms.py --world $WORLD --json | python3 -c "
import json, sys; a = [x for x in json.load(sys.stdin) if x['name'] == '$SRC'][0]
print(a['arm'], a['seed'], ' '.join(a['set']))")
read -r arm seed sets <<< "$spec"
log "arm $RUN ($arm, seed $seed, world $WORLD; recipe of $SRC): $sets"
BASE="python -W ignore -m torch.distributed.run --standalone --master-port $PORT --nproc_per_node=$WORLD scripts/natural/train_nlp.py \
  --size vit_tiny --arm $arm --data $DATA --workers 10 --batch 256 --seed $seed --no-wandb"
mkdir -p "$R/$RUN" "$TORCHINDUCTOR_CACHE_DIR"
if [ ! -f "$R/$RUN/calibration/calibration.json" ]; then
  rm -rf "$R/$RUN/calibration"
  $BASE --out "$R/$RUN/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $sets > "$R/$RUN/calibration.log" 2>&1
  [ -f "$R/$RUN/calibration/calibration.json" ] || { echo "fuwen FAILED calibration $(date +%F_%T)" > "$C/$RUN"; log "$RUN calibration failed; stopping"; exit 1; }
  log "$RUN calibrated (not compiled): $(python3 -c "import json;d=json.load(open('$R/$RUN/calibration/calibration.json'));print({k:d[k] for k in d if k in ('gamma','gamma_frame')})")"
fi
rm -f "$R/$RUN/stop_requested"
$BASE --compile --out "$R/$RUN" --stop-epoch $STOP --gamma-file "$R/$RUN/calibration/calibration.json" --set $sets >> "$R/$RUN/train.log" 2>&1 &
t=$!
while kill -0 $t 2>/dev/null; do handoff "$RUN"; sleep 300; done
wait $t; rc=$?
handoff "$RUN"
log "$RUN trainer exited $rc: $(ls "$R/$RUN" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
[ -f "$R/$RUN/checkpoint_epoch030.pt" ] || { echo "fuwen FAILED trainer rc $rc before e030 $(date +%F_%T)" > "$C/$RUN"; log "stopping"; exit 1; }
log "starting tier1_site_v2.sh fuwen"
exec bash /scratch/CLUSTER_USER/snapshots/tier1_run/tier1_site_v2.sh fuwen >> $HOME/mixbuild_logs/tier1_fuwen3.log 2>&1
