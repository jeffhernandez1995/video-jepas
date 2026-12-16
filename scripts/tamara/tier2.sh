#!/usr/bin/env bash
# Tier 2 (2026-12-08; user 12-08 10:36 "yes start them with those choices"): the 2x2x2 block loss x guard x gate on
# the base recipe (h1-2-4, mask 0.9, EMA teacher, no straightening, clip_seeding, seed 1, ViT-T, K710-20%), all to
# e060 with fast probes at e015/e030/e045/e060. Cell EMA-MSE/Pool/no gate is t1b1 (done, not rerun); cell
# EMA-MSE/Tube/no gate is t1r_..._tube (e030 on Tamara, world 4), continued here by exact resume to e060.
# The six new cells are named by tier1_arms.arm_settings with id t2 (e.g. t2_emabins_m90_h124_tube_gch_k710_vitt).
# Copy of tier1_next.sh (md5 1fce5e0d): same frozen tier-1 snapshot (train_nlp ac2f18d0 / nlp eb347cf4 /
# tier1_arms 3556f10f), same calibration (200 uncompiled steps, scale 0.1) then compiled training, same hand-off
# and claims. One lane per site, run one at a time:
#   fuwen : 8x32, four new cells.
#   tamara: 8x32, two new cells, then the Tube continuation at its own world 4x64 on GPUs 0-3.
# Fast probes (tier2_probes.sh on Tamara) never share GPUs with Tamara training: the probe GPU list is empty while a
# world-8 run trains, all eight between Tamara's world-8 runs until nothing waits (at most 60 min, then the next
# run starts once running probes end), "4 5 6 7" during the continuation, all eight on every exit (EXIT trap).
#   tmux new -d -s tier2 "bash /scratch/CLUSTER_USER/snapshots/tier2/tier2.sh <site> >> ~/mixbuild_logs/tier2_<site>.log 2>&1"
set -uo pipefail
set -f
SITE=${1:?site: fuwen or tamara}
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 C=$HOME/xfer/tier1/claims X=$HOME/xfer/tier1 PR=/scratch/CLUSTER_USER/runs
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
PG=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
export TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
NOTE='tier 2; user 12-08 10:36 "yes start them with those choices"'
# items: new:<loss>:<guard>:<gate>  or  cont:<loss>:<guard>:<gate>:<id>:<world>
case $SITE in
  fuwen)  PORT=29600 OUT=$X
          export LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index
          LIST="new:EMA-MSE:Pool:change new:EMA-Bins:Pool:none new:EMA-Bins:Pool:change new:EMA-Bins:Tube:change" ;;
  tamara) PORT=29610 OUT=$PR
          LIST="new:EMA-MSE:Tube:change new:EMA-Bins:Tube:none cont:EMA-MSE:Tube:none:t1r:4" ;;
  *) echo "unknown site $SITE"; exit 2 ;;
esac
log() { echo "$(date +'%F %T') $*"; }
setpg() { [ "$SITE" = tamara ] || return 0; echo "$1" > $PG.tmp && mv $PG.tmp $PG && log "probe GPU list: '$(cat $PG)'"; }
claimed() ( set +f; ls "$PR"/t[12]*/evals_tier1/.claim_e0* 2>/dev/null | wc -l )
pending() (   # milestones that still wait for a probe (copied in, or Fuwen hand-offs not copied yet)
  set +f; n=0
  for m in "$PR"/t[12]*/checkpoint_epoch0*.pt.md5 "$X"/t[12]*/checkpoint_epoch0*.pt.md5; do
    [ -e "$m" ] || continue
    run=$(basename "$(dirname "$m")"); ep=$(basename "$m" .pt.md5); ep=${ep#checkpoint_epoch}; o=$PR/$run/evals_tier1
    [ -f "$o/e${ep}_full_student_k400-ssv2.json" ] && continue
    [ -e "$o/.claim_e$ep" ] && continue
    [ "$(cat "$o/.fail_e$ep" 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1))
  done; echo $n )
hold() {      # no new probes; wait (at most 45 min) for running ones to end
  setpg ""; local t0=$(date +%s)
  while [ "$(claimed)" -gt 0 ] && [ $(( $(date +%s) - t0 )) -lt 2700 ]; do sleep 60; done
  [ "$(claimed)" -eq 0 ] || log "WARNING: $(claimed) probe claim(s) still there after 45 min"
}
probe_gap() { # Tamara, between world-8 runs
  setpg "0 1 2 3 4 5 6 7"; local t0=$(date +%s)
  sleep 360   # the probe loop passes every 300 s
  while { [ "$(pending)" -gt 0 ] || [ "$(claimed)" -gt 0 ]; } && [ $(( $(date +%s) - t0 )) -lt 3600 ]; do sleep 60; done
  hold
  log "probe gap $(( ($(date +%s) - t0) / 60 )) min; $(pending) milestone(s) still waiting"
}
if [ "$SITE" = tamara ]; then
  trap 'setpg "0 1 2 3 4 5 6 7"' EXIT
  trap 'exit 143' TERM INT HUP
fi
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
trained=0
for item in $LIST; do
  IFS=: read -r kind loss guard gate id world <<< "$item"
  if [ "$kind" = new ]; then
    id=t2 WORLD=8 STOP=60 MS="015 030 045 060"
    [ "$SITE" = tamara ] && export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  else
    WORLD=$world STOP=60 MS="045 060"
    [ "$SITE" = tamara ] && export CUDA_VISIBLE_DEVICES=0,1,2,3
  fi
  spec=$(python3 -c "
import json, os, sys; sys.path.insert(0, 'scripts/tamara'); import tier1_arms as t
a = t.arm_settings(dict(target='h1-2-4', guard='$guard', loss='$loss', gate='$gate', teacher='EMA', straight='off', id='$id', seed=1), $WORLD)
if '$kind' == 'cont':
    c = json.load(open('$R/' + a['name'] + '/config.json'))
    assert c['world'] == $WORLD, ('world', c['world'])
    assert str(a['seed']) == c['args']['seed'], ('seed', c['args']['seed'])
    assert str(a['set']) == c['args']['set'], ('set', c['args']['set'])
    assert c['args']['arm'] == a['arm'], ('arm', c['args']['arm'])
print(a['name'], a['arm'], a['seed'], ' '.join(a['set']))") || fail "t2_$loss-$guard-$gate" "spec or continuation check failed"
  read -r run arm seed sets <<< "$spec"
  [ -n "$run" ] || { log "no spec for $item"; exit 1; }
  ck=$R/$run/checkpoint_epoch0$STOP.pt
  [ -f "$ck" ] && { log "$run: e0$STOP already there"; handoff "$run" "$MS"; continue; }
  pgrep -f "train_nlp.py .*--out $R/$run( |$)" >/dev/null && { log "$run: a trainer already runs; lane stops"; exit 1; }
  if [ "$kind" = new ]; then
    ( set -C; echo "$SITE $(date +%F_%T) (tier 2, $loss/$guard/gate $gate, seed 1, e060; $NOTE)" > "$C/$run" ) 2>/dev/null \
      || head -1 "$C/$run" | grep -q "^$SITE" || { log "$run: claimed by $(head -1 "$C/$run"); skipped"; continue; }
  else
    head -1 "$C/$run" | grep -q "^$SITE" || { log "$run: claim is \"$(head -1 "$C/$run")\", not $SITE; skipped"; continue; }
    [ -f "$R/$run/checkpoint_last.pt" ] || fail "$run" "no checkpoint_last.pt"
    echo "$SITE $(date +%F_%T) (e060 continuation, exact resume from e030; $NOTE)" > "$C/$run.tmp" && mv "$C/$run.tmp" "$C/$run"
  fi
  if [ "$SITE" = tamara ]; then
    if [ "$kind" = new ]; then
      if [ $trained = 1 ]; then probe_gap; else hold; fi
    else
      hold; setpg "4 5 6 7"
    fi
  fi
  log "arm $run ($kind, $arm, seed $seed, world $WORLD, GPUs ${CUDA_VISIBLE_DEVICES:-all}, stop e0$STOP): $sets"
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
  trained=1
  log "$run trainer exited $rc: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
  [ -f "$ck" ] || fail "$run" "trainer rc $rc before e0$STOP"
done
log "tier-2 lane on $SITE finished"
