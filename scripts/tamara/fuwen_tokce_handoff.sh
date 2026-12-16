#!/usr/bin/env bash
# Fuwen (2026-12-02): when Tok-CE [tokce_next_panda_k710_vitt] training finishes (fuwen_tokce.sh, tmux tokce),
# hand its e240 checkpoint to Tamara through the shared NFS home, ~/xfer/<run>/: checkpoint_epoch240.pt,
# config.json, code/ (if present) and an md5 file; training_finished.json is copied last and marks the hand-off
# as complete. Tamara's queue_sigreg_redo.sh runs its SSv2 whole-video v2 probe after run A's training.
#   tmux new -d -s tokce_handoff "bash /scratch/CLUSTER_USER/snapshots/tokce_panda/fuwen_tokce_handoff.sh >> ~/mixbuild_logs/fuwen_tokce_handoff.log 2>&1"
set -uo pipefail
run=tokce_next_panda_k710_vitt
R=/scratch/CLUSTER_USER/runs X=$HOME/xfer/$run
log() { echo "$(date +'%F %T') $*"; }
[ -f "$X/training_finished.json" ] && { log "already handed off"; exit 0; }
until [ -f "$R/$run/training_finished.json" ] && [ -f "$R/$run/checkpoint_epoch240.pt" ]; do sleep 300; done
sleep 60   # let the trainer finish writing
mkdir -p "$X"
cp -a "$R/$run/checkpoint_epoch240.pt" "$R/$run/config.json" "$X/" \
  && { [ ! -e "$R/$run/code" ] || cp -a "$R/$run/code" "$X/"; } \
  && (cd "$X" && md5sum checkpoint_epoch240.pt > checkpoint_epoch240.pt.md5) \
  && cp -a "$R/$run/training_finished.json" "$X/" \
  && log "handed off to $X" || { log "hand-off copy failed"; exit 1; }
