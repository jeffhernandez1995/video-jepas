#!/usr/bin/env bash
# Tier 2L stage B, length-and-seeds tier (user 2026-12-14 ~05:05 via the peer: "Yes, start it"). Eight runs, seed 2 on
# Tamara and seed 3 on Fuwen, each server in this order:
#   1. base e120        (lr 1e-3, ema_start 0.996; wsd_epochs=120: constant to e096, cosine to 1e-6 at e120;
#                        stop e120; saves and probes e030/e060/e090/e120 only (--save-every 30))
#   2. lr4e3ema999 e120 (lr 4e-3, ema_start 0.999; as 1)
#   3. b512 lr1e3       (global batch 512 = 8 x 64, lr 1e-3, ema_start 0.996, wsd_epochs=60, stop e060, e015..e060)
#   4. b512 lr2e3       (as 3 with lr 2e-3)
# Names t2l_emamse_{base,lr4e3ema999}_e120_s<seed>_pool_k710_vitt, t2l_emamse_b512_{lr1e3,lr2e3}_s<seed>_pool_k710_vitt.
# All else = the t2w_emamse_m90_h124_pool_k710_vitt base (config epochs 240 for the EMA track), code snapshots/tier2w.
# Any failure (NaN/inf in train.log, non-zero exit, no final checkpoint) stops the lane. Copy of tier2l.sh (md5
# 209c94ea): items carry batch/stop/save-every, 3-digit milestones, claim/pending globs cover e090/e120; rest unchanged.
#   tmux new -d -s tier2lb "bash /scratch/CLUSTER_USER/snapshots/tier2lb_run/tier2lb.sh <site> >> ~/mixbuild_logs/tier2lb_<site>.log 2>&1"
# Stage A header follows.
# Tier 2L stage A, length-and-seeds tier (user 2026-12-13 10:39 via the peer: "Yes, start it"). Eight seed runs, e060:
# recipes base (lr 1e-3, ema_start 0.996), lr2e3ema999 (lr 0.002, ema_start 0.999), lr4e3ema999 (lr 0.004,
# ema_start 0.999); all three recipes of a seed share a server. Seed 1 base = t2w_emamse_m90_h124_pool (not rerun).
#   fuwen : s1 lr2e3ema999, s1 lr4e3ema999, s3 base, s3 lr2e3ema999, s3 lr4e3ema999
#   tamara: s2 base, s2 lr2e3ema999, s2 lr4e3ema999
# Names t2l_emamse_<recipe>_s<seed>_pool_k710_vitt. Any failure (NaN/inf in train.log, non-zero exit, no e060) stops
# the lane. Copy of tier2s.sh (md5 3c57cecd): list with seeds, NaN check, rc check; everything else unchanged.
#   tmux new -d -s tier2l "bash /scratch/CLUSTER_USER/snapshots/tier2l_run/tier2l.sh <site> >> ~/mixbuild_logs/tier2l_<site>.log 2>&1"
# Original tier 2S header follows.
# Tier 2S, second numeric search (user 2026-12-10 via the peer: "yeah lets search now for Clip length and frame rate,
# Learning rate, weight decay and EMA momentum. give more options to the LR", then "Yes, start it" ~11:19).
# Every run = the base recipe t2w_emamse_m90_h124_pool_k710_vitt (EMA-MSE arm B, EMA teacher, SIGReg-Pool
# coding_sample=4096, no gate, no straightening, mask 0.9, predictor 4+2, aux 0.15, calibrate_scale 0.1,
# horizons [1,2,4] in frame steps, clip_seeding, ViT-T, K710-20%, seed 1, 8x32, WSD lr (warmup 5 epochs, constant
# to e048, cosine to an absolute 1e-6 by e060; epochs 240 for the EMA track), stop e060, fast probes
# e015/e030/e045/e060) with ONE setting changed:
#   fuwen : lr 2e-3, 5e-4, 4e-3, 2.5e-4 (base 1e-3; Muon and AdamW together); weight_decay 0.01, 0.2 (base 0.05);
#           ema_start 0.99, 0.999 (base 0.996)
#   tamara: num_frames x frame_stride 16x1, 16x4, 8x2, 8x4, 32x1, 32x2 (base 16x2)
# Names t2s_emamse_<tag>_pool_k710_vitt. Code: snapshots/tier2w unchanged. Copy of tier2n.sh (md5 355cf6ce).
#   tmux new -d -s tier2s "bash /scratch/CLUSTER_USER/snapshots/tier2s_run/tier2s.sh <site> >> ~/mixbuild_logs/tier2s_<site>.log 2>&1"
set -uo pipefail
set -f
SITE=${1:?site: fuwen or tamara}
SNAP=/scratch/CLUSTER_USER/snapshots/tier2w E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 C=$HOME/xfer/tier1/claims X=$HOME/xfer/tier1 PR=/scratch/CLUSTER_USER/runs
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
PG=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
export TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
NOTE='tier 2L stage B; user 2026-12-14 05:05 "Yes, start it"'
hasnan() { grep -q -i -E '"(prediction|h1|h2|h4|grad_norm)": -?(nan|inf)' "$1" 2>/dev/null; }
# items: <name tag>:<seed>:<global batch>:<stop epoch>:<save every>:<key=value>[,<key=value>]
case $SITE in
  fuwen)  PORT=29600 OUT=$X SD=3
          export LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index ;;
  tamara) PORT=29610 OUT=$PR SD=2 ;;
  *) echo "unknown site $SITE"; exit 2 ;;
esac
LIST="base_e120:$SD:256:120:30:lr=0.001,ema_start=0.996 lr4e3ema999_e120:$SD:256:120:30:lr=0.004,ema_start=0.999 b512_lr1e3:$SD:512:60:15:lr=0.001,ema_start=0.996 b512_lr2e3:$SD:512:60:15:lr=0.002,ema_start=0.996"
log() { echo "$(date +'%F %T') $*"; }
setpg() { [ "$SITE" = tamara ] || return 0; echo "$1" > $PG.tmp && mv $PG.tmp $PG && log "probe GPU list: '$(cat $PG)'"; }
claimed() ( set +f; ls "$PR"/t[12]*/evals_tier1/.claim_e* 2>/dev/null | wc -l )
pending() (   # milestones that still wait for a probe (copied in, or Fuwen hand-offs not copied yet)
  set +f; n=0
  for m in "$PR"/t[12]*/checkpoint_epoch[0-9]*.pt.md5 "$X"/t[12]*/checkpoint_epoch[0-9]*.pt.md5; do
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
  IFS=: read -r tag sd GB STOP SE kv <<< "$item"
  [ -n "$tag" ] && [ -n "$sd" ] && [ -n "$GB" ] && [ -n "$STOP" ] && [ -n "$SE" ] && [ -n "$kv" ] || { log "bad item $item"; exit 1; }
  gs=0.1 WORLD=8 MS=$(seq -f %03g $SE $SE $STOP | tr '\n' ' ')
  WSD="lr_schedule=wsd wsd_epochs=$STOP wsd_decay_frac=0.2 wsd_min_lr=1e-6"
  [ "$SITE" = tamara ] && export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  spec=$(python3 -c "
import sys; sys.path.insert(0, 'scripts/tamara'); sys.path.insert(0, 'scripts/natural'); import tier1_arms as t
a = t.arm_settings(dict(target='h1-2-4', guard='Pool', loss='EMA-MSE', gate='none', teacher='EMA', straight='off', id='t2l', seed=$sd), $WORLD)
assert a['arm'] == 'B' and 'mask_ratio=0.9' in a['set'] and 'coding_sample=4096' in a['set'], a
kv = '$kv'.split(',')
keys = [x.split('=')[0] for x in kv]
assert set(keys) == {'lr', 'ema_start'}, keys
assert a['seed'] == $sd, a
assert not any(x.split('=')[0] in keys for x in a['set']), 'override clash'
s = a['set'] + kv + '$WSD'.split()
print('t2l_emamse_${tag}_s${sd}' + '_pool_k710_vitt', a['arm'], a['seed'], ' '.join(s))") || fail "t2l_${tag}_s$sd" "spec failed"
  read -r run arm seed sets <<< "$spec"
  [ -n "$run" ] || { log "no spec for $item"; exit 1; }
  STOP3=$(printf %03d $STOP); ck=$R/$run/checkpoint_epoch$STOP3.pt
  [ -f "$ck" ] && { log "$run: e$STOP3 already there"; handoff "$run" "$MS"; continue; }
  pgrep -f "train_nlp.py .*--out $R/$run( |$)" >/dev/null && { log "$run: a trainer already runs; lane stops"; exit 1; }
  ( set -C; echo "$SITE $(date +%F_%T) (tier 2L stage B, $tag ($kv), batch $GB, seed $seed, e$STOP3; $NOTE)" > "$C/$run" ) 2>/dev/null \
    || head -1 "$C/$run" | grep -q "^$SITE" || { log "$run: claimed by $(head -1 "$C/$run"); skipped"; continue; }
  if [ "$SITE" = tamara ]; then
    if [ $trained = 1 ]; then probe_gap; else hold; fi
  fi
  log "arm $run (new, $arm, seed $seed, world $WORLD, GPUs ${CUDA_VISIBLE_DEVICES:-all}, batch $GB, stop e$STOP3, save every $SE, milestones $MS, calibrate_scale $gs): $sets"
  BASE="python -W ignore -m torch.distributed.run --standalone --master-port $PORT --nproc_per_node=$WORLD scripts/natural/train_nlp.py \
    --size vit_tiny --arm $arm --data $DATA --workers 10 --batch $GB --seed $seed --no-wandb"
  mkdir -p "$R/$run"
  if [ ! -f "$R/$run/calibration/calibration.json" ]; then
    rm -rf "$R/$run/calibration"
    $BASE --out "$R/$run/calibration" --calibrate-steps 200 --calibrate-scale $gs --set $sets > "$R/$run/calibration.log" 2>&1
    [ -f "$R/$run/calibration/calibration.json" ] || fail "$run" "calibration ($(grep -m1 -o 'RuntimeError.\{0,80\}' "$R/$run/calibration.log"))"
    log "$run calibrated (not compiled): $(python3 -c "import json;d=json.load(open('$R/$run/calibration/calibration.json'));print({k:d[k] for k in d if k in ('gamma','gamma_frame','scale')})")"
  fi
  rm -f "$R/$run/stop_requested"
  $BASE --compile --out "$R/$run" --stop-epoch $STOP --save-every $SE --gamma-file "$R/$run/calibration/calibration.json" --set $sets >> "$R/$run/train.log" 2>&1 &
  t=$!
  nan=0
  while kill -0 $t 2>/dev/null; do
    if hasnan "$R/$run/train.log"; then nan=1; log "$run: NaN/inf in train.log; stopping trainer $t"; kill -TERM $t; sleep 60; break; fi
    handoff "$run" "$MS"
    sleep 300
  done
  wait $t; rc=$?
  handoff "$run" "$MS"
  trained=1
  log "$run trainer exited $rc: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
  [ $nan = 0 ] || fail "$run" "diverged (NaN/inf in train.log), trainer rc $rc"
  [ $rc = 0 ] && [ -f "$ck" ] || fail "$run" "trainer rc $rc, e$STOP3 checkpoint $( [ -f "$ck" ] && echo present || echo missing)"
done
log "tier-2L stage-B lane on $SITE finished"
