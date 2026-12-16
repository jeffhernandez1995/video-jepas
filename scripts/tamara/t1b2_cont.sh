#!/usr/bin/env bash
# t1b2 (Pool, seed 2) e030 -> e060 as a third seed for the seed check (user 12-07 16:01 "Yes, continue it").
# Copy of tier1_next.sh (md5 1fce5e0d) with one lane: Tamara, world 4 (GPUs 0-3), LIST=cont:t1b2 only; exact resume
# from runs_tier1/t1b2.../checkpoint_last.pt with the frozen tier-1 snapshot, --stop-epoch 60, hand-off e045/e060.
# Fast probes are kept off the training GPUs: the probe GPU list is set to "4 5 6 7" before training and put back
# to "0 1 2 3 4 5 6 7" on every exit path (EXIT trap; TERM/INT/HUP turned into exits).
#   tmux new -d -s t1b2_cont "bash /scratch/CLUSTER_USER/snapshots/t1b2_cont/t1b2_cont.sh tamara >> ~/mixbuild_logs/t1b2_cont.log 2>&1"
set -uo pipefail
set -f
SITE=${1:?site: fuwen or tamara}
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 C=$HOME/xfer/tier1/claims
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
export TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
NOTE='third seed; user 12-07 16:01 "Yes, continue it"'
case $SITE in
  tamara) WORLD=4 PORT=29610 OUT=/scratch/CLUSTER_USER/runs
          export CUDA_VISIBLE_DEVICES=0,1,2,3
          LIST="cont:t1b2_emamse_m90_h124_pool_k710_vitt" ;;
  *) echo "unknown site $SITE"; exit 2 ;;
esac
log() { echo "$(date +'%F %T') $*"; }
PG=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
release() { echo "0 1 2 3 4 5 6 7" > $PG.tmp && mv $PG.tmp $PG && log "probe GPU list restored: $(cat $PG)"; }
trap release EXIT
trap 'exit 143' TERM INT HUP
echo "4 5 6 7" > $PG.tmp && mv $PG.tmp $PG && log "probe GPU list set to $(cat $PG) while training on $CUDA_VISIBLE_DEVICES"
handoff() {   # run "milestones": as tier1_site.sh
  local run=$1 ep
  for ep in $2; do
    local ck=checkpoint_epoch$ep.pt
    [ -f "$R/$run/$ck" ] && [ ! -f "$OUT/$run/$ck.md5" ] || continue
    mkdir -p "$OUT/$run"
    cp -a "$R/$run/$ck" "$R/$run/config.json" "$OUT/$run/" && { [ ! -d "$R/$run/calibration" ] || [ -d "$OUT/$run/calibration" ] || cp -a "$R/$run/calibration" "$OUT/$run/"; } \
      && (cd "$R/$run" && md5sum "$ck" > "$OUT/$run/$ck.md5.tmp") && (cd "$OUT/$run" && md5sum -c --quiet "$ck.md5.tmp") \
      && mv "$OUT/$run/$ck.md5.tmp" "$OUT/$run/$ck.md5" && log "$run e$ep handed off"
  done
}
fail() { echo "$SITE FAILED $2 $(date +%F_%T)" > "$C/$1"; log "$1: $2; this lane stops"; exit 1; }
cd "$SNAP"
for item in $LIST; do
  kind=${item%%:*} key=${item#*:}
  if [ "$kind" = new ]; then
    spec=$(python3 -c "
import sys; sys.path.insert(0, 'scripts/tamara'); import tier1_arms as t
a = t.arm_settings(dict(target='h1-2-4', guard='$key', loss='EMA-MSE', gate='none', teacher='EMA', straight='off', id='t1r', seed=1), $WORLD)
print(a['name'], a['arm'], a['seed'], ' '.join(a['set']))")
    STOP=30 MS="015 030"
  else
    spec=$(python3 -c "
import json, sys; sys.path.insert(0, 'scripts/tamara'); import tier1_arms as t
a = [x for x in t.all_arms($WORLD) if x['name'] == '$key'][0]
c = json.load(open('$R/$key/config.json'))
assert c['world'] == $WORLD, ('world', c['world'])
assert str(a['seed']) == c['args']['seed'], ('seed', c['args']['seed'])
assert str(a['set']) == c['args']['set'], ('set', c['args']['set'])
print(a['name'], a['arm'], a['seed'], ' '.join(a['set']))") || fail "$key" "continuation check (world/seed/settings differ from config.json)"
    STOP=60 MS="045 060"
  fi
  read -r run arm seed sets <<< "$spec"
  [ -n "$run" ] || { log "no spec for $item"; exit 1; }
  ck=$R/$run/checkpoint_epoch0$STOP.pt
  [ -f "$ck" ] && { log "$run: e0$STOP already there"; handoff "$run" "$MS"; continue; }
  pgrep -f "train_nlp.py .*--out $R/$run( |$)" >/dev/null && { log "$run: a trainer already runs; lane stops"; exit 1; }
  if [ "$kind" = new ]; then
    ( set -C; echo "$SITE $(date +%F_%T) (guard row, $key guard, seed 1, e030; $NOTE)" > "$C/$run" ) 2>/dev/null \
      || head -1 "$C/$run" | grep -q "^$SITE" || { log "$run: claimed by $(head -1 "$C/$run"); skipped"; continue; }
  else
    head -1 "$C/$run" | grep -q "^$SITE" || { log "$run: claim is \"$(head -1 "$C/$run")\", not $SITE; skipped"; continue; }
    [ -f "$R/$run/checkpoint_last.pt" ] || fail "$run" "no checkpoint_last.pt"
    echo "$SITE $(date +%F_%T) (e060 continuation, exact resume from e030; $NOTE)" > "$C/$run.tmp" && mv "$C/$run.tmp" "$C/$run"
  fi
  log "arm $run ($kind, $arm, seed $seed, world $WORLD, stop e0$STOP): $sets"
  BASE="python -W ignore -m torch.distributed.run --standalone --master-port $PORT --nproc_per_node=$WORLD scripts/natural/train_nlp.py \
    --size vit_tiny --arm $arm --data $DATA --workers 10 --batch 256 --seed $seed --no-wandb"
  mkdir -p "$R/$run"
  if [ ! -f "$R/$run/calibration/calibration.json" ]; then
    [ "$kind" = new ] || fail "$run" "continuation without calibration.json"
    rm -rf "$R/$run/calibration"
    $BASE --out "$R/$run/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $sets > "$R/$run/calibration.log" 2>&1
    [ -f "$R/$run/calibration/calibration.json" ] || fail "$run" "calibration ($(grep -m1 -o 'RuntimeError.\{0,80\}' "$R/$run/calibration.log"))"
    log "$run calibrated (not compiled): $(python3 -c "import json;d=json.load(open('$R/$run/calibration/calibration.json'));print({k:d[k] for k in d if k in ('gamma','gamma_frame','straight_weight')})")"
  fi
  rm -f "$R/$run/stop_requested"
  $BASE --compile --out "$R/$run" --stop-epoch $STOP --gamma-file "$R/$run/calibration/calibration.json" --set $sets >> "$R/$run/train.log" 2>&1 &
  t=$!
  while kill -0 $t 2>/dev/null; do handoff "$run" "$MS"; sleep 300; done
  wait $t; rc=$?
  handoff "$run" "$MS"
  log "$run trainer exited $rc: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
  [ -f "$ck" ] || fail "$run" "trainer rc $rc before e0$STOP"
done
log "t1b2 continuation on $SITE finished"
