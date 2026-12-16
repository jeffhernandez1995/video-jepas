#!/usr/bin/env bash
# Run 3 of the SIGReg ViT-T set (emamse_m90_shift16_sigreg_k710_vitt) on Fuwen's 8 A40s, with exactly the
# command the Tamara queue (queue_sigreg_vitt.sh, train()) would have used, then hand the probe inputs to
# Tamara through the shared NFS home: ~/xfer/<run>/ gets checkpoint_epoch240.pt, config.json, calibration/,
# code/ and an md5 file; training_finished.json is copied last and marks the hand-off as complete.
#   tmux new -d -s emamse_shift16 "bash /scratch/CLUSTER_USER/snapshots/fuwen_run3/fuwen_run3.sh >> ~/mixbuild_logs/fuwen_run3.log 2>&1"
set -uo pipefail
run=emamse_m90_shift16_sigreg_k710_vitt
SN=/scratch/CLUSTER_USER/snapshots R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs X=$HOME/xfer/$run
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
log() { echo "$(date +'%F %T') $*"; }
if [ ! -f "$R/$run/training_finished.json" ]; then
  log "train $run on $(hostname -s)"
  CODE=$SN/$run DEVICES=0,1,2,3,4,5,6,7 PORT=29520 SET="guard=sigreg horizons=[0] target_shift=16" CAL_SCALE=0.1 \
    bash "$SN/$run/scripts/tamara/run_screen.sh" "$run" "$DATA" >> "$L/fuwen_$run.log" 2>&1
  log "train $run exited $?"
fi
[ -f "$R/$run/training_finished.json" ] || { log "$run did not finish: no hand-off"; exit 1; }
mkdir -p "$X"
cp -a "$R/$run/checkpoint_epoch240.pt" "$R/$run/config.json" "$R/$run/calibration" "$R/$run/code" "$X/" \
  && (cd "$X" && md5sum checkpoint_epoch240.pt > checkpoint_epoch240.pt.md5) \
  && cp -a "$R/$run/training_finished.json" "$X/" \
  && log "handed off to $X" || { log "hand-off copy failed"; exit 1; }
