#!/usr/bin/env bash
# Seed check (2026-12-07; user ~09:15 "Yes, run both"): one arm per site, base recipe straight to e060.
#   tamara: t1s1_emamse_m90_h124_xclip_k710_vitt  t1a02's recipe (XClip) at seed 1, world 4 x 64 on GPUs 0-3
#   fuwen:  t1s0_emamse_m90_h124_pool_k710_vitt   t1b1's recipe (sampled Pool, coding_sample 32768/world) at seed 0,
#           world 8 x 32
# Code: the frozen tier-1 snapshot (snapshots/tier1), read only; settings from its tier1_arms.arm_settings (unchanged).
# Uncompiled calibration, compiled training, --stop-epoch 60, milestones e015/030/045/060 handed off as in tier 1
# (fast probes by tier1_probes.sh). Failure writes "<site> FAILED ..." to the claim.
# 12-07 09:21 (user "yes 8 on both is fine"): Tamara also runs at world 8 x 32 on all eight GPUs (this copy,
# seedcheck_w8.sh, Tamara only). Fast probes are held meanwhile (tier1_probes gpus file emptied by hand before the
# start, so no probe shares a training GPU); when this runner ends, success or failure, it sets that file to all
# eight GPUs so the held probes (t1s0 and t1s1, e015-e060) run then.
#   tmux new -d -s seedcheck "bash /scratch/CLUSTER_USER/snapshots/seedcheck_w8/seedcheck_w8.sh tamara >> ~/mixbuild_logs/seedcheck_tamara.log 2>&1"
set -uo pipefail
set -f
SITE=${1:?site: fuwen or tamara}
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 C=$HOME/xfer/tier1/claims
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
export TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
STOP=60 MS="015 030 045 060"
case $SITE in
  tamara) WORLD=8 PORT=29610 OUT=/scratch/CLUSTER_USER/runs GUARD=XClip SEED=1 PAIR="pairs with t1b1 and the t1r guard row; world 8"
          export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
  *) echo "unknown site $SITE"; exit 2 ;;
esac
log() { echo "$(date +'%F %T') $*"; }
handoff() {   # as tier1_site.sh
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
PG=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
release() { echo "0 1 2 3 4 5 6 7" > $PG.tmp && mv $PG.tmp $PG && log "fast probes released on GPUs $(cat $PG)"; }
fail() { echo "$SITE FAILED $2 $(date +%F_%T)" > "$C/$1"; log "$1: $2; stopping"; release; exit 1; }
cd "$SNAP"
spec=$(python3 -c "
import sys; sys.path.insert(0, 'scripts/tamara'); import tier1_arms as t
a = t.arm_settings(dict(target='h1-2-4', guard='$GUARD', loss='EMA-MSE', gate='none', teacher='EMA', straight='off', id='t1s$SEED', seed=$SEED), $WORLD)
print(a['name'], a['arm'], a['seed'], ' '.join(a['set']))")
read -r run arm seed sets <<< "$spec"
[ -n "$run" ] && [ "$seed" = "$SEED" ] || { log "bad spec: $spec"; exit 1; }
[ -f "$R/$run/checkpoint_epoch0$STOP.pt" ] && { log "$run: e0$STOP already there"; handoff "$run"; exit 0; }
pgrep -f "train_nlp.py .*--out $R/$run( |$)" >/dev/null && { log "$run: a trainer already runs; nothing done"; exit 1; }
( set -C; echo "$SITE $(date +%F_%T) (seed check: $GUARD at seed $SEED, base recipe, to e060; $PAIR; user 12-07 \"Yes, run both\")" > "$C/$run" ) 2>/dev/null \
  || head -1 "$C/$run" | grep -q "^$SITE" || { log "$run: claimed by $(head -1 "$C/$run"); nothing done"; exit 1; }
log "arm $run ($arm, seed $seed, world $WORLD, stop e0$STOP): $sets"
BASE="python -W ignore -m torch.distributed.run --standalone --master-port $PORT --nproc_per_node=$WORLD scripts/natural/train_nlp.py \
  --size vit_tiny --arm $arm --data $DATA --workers 10 --batch 256 --seed $seed --no-wandb"
mkdir -p "$R/$run"
if [ ! -f "$R/$run/calibration/calibration.json" ]; then
  rm -rf "$R/$run/calibration"
  $BASE --out "$R/$run/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $sets > "$R/$run/calibration.log" 2>&1
  [ -f "$R/$run/calibration/calibration.json" ] || fail "$run" "calibration ($(grep -m1 -o 'RuntimeError.\{0,80\}' "$R/$run/calibration.log"))"
  log "$run calibrated (not compiled): $(python3 -c "import json;d=json.load(open('$R/$run/calibration/calibration.json'));print({k:d[k] for k in d if k in ('gamma','gamma_frame','straight_weight')})")"
fi
rm -f "$R/$run/stop_requested"
$BASE --compile --out "$R/$run" --stop-epoch $STOP --gamma-file "$R/$run/calibration/calibration.json" --set $sets >> "$R/$run/train.log" 2>&1 &
t=$!
while kill -0 $t 2>/dev/null; do handoff "$run"; sleep 300; done
wait $t; rc=$?
handoff "$run"
log "$run trainer exited $rc: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
[ -f "$R/$run/checkpoint_epoch0$STOP.pt" ] || fail "$run" "trainer rc $rc before e0$STOP"
release
log "seed check on $SITE finished"
