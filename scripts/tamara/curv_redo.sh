#!/usr/bin/env bash
# Tamara (2026-12-02): read-only path-straightness reads (scripts/natural/diag_curvature.py, same 512 clips, GPU 0,
# niced, <= 4 GB) of the SIGReg redo runs as their checkpoints appear, appended to diag_curvature_redo.json:
# run A [emamse_m90_h124_sigregrf_k710_vitt] epoch 60 (while it trains), run A epoch 240, run B
# [emamse_m90_h1248_sigreg_k710_vitt] epoch 240 from its hand-off in ~/xfer (md5 checked).
#   tmux new -d -s curv_redo "bash /scratch/CLUSTER_USER/snapshots/diag_curv/curv_redo.sh >> /scratch/CLUSTER_USER/diag_inv/curv_redo.log 2>&1"
R=/scratch/CLUSTER_USER/runs RA=emamse_m90_h124_sigregrf_k710_vitt RB=emamse_m90_h1248_sigreg_k710_vitt
OUT=/scratch/CLUSTER_USER/diag_inv/diag_curvature_redo.json
log() { echo "$(date +'%F %T') $*"; }
curv() {   # name checkpoint
  log "curvature $1"
  EXTRA=--append OUT=$OUT MODELS="$1=nlp:$2:student" bash /scratch/CLUSTER_USER/snapshots/diag_curv/run_curv.sh 2>&1 | grep -v '^{' | tail -3
  log "curvature $1 done: $(python3 -c "import json; print('$1' in json.load(open('$OUT'))['models'])" 2>&1)"
}
until [ -f "$R/$RA/checkpoint_epoch060.pt" ]; do sleep 300; done; sleep 60
curv runA_rf_e060 "$R/$RA/checkpoint_epoch060.pt"
until [ -f "$R/$RA/training_finished.json" ]; do sleep 600; done
curv runA_rf_e240 "$R/$RA/checkpoint_epoch240.pt"
X=$HOME/xfer/$RB
until [ -f "$X/training_finished.json" ] && (cd "$X" && md5sum -c --quiet checkpoint_epoch240.pt.md5); do sleep 600; done
curv runB_h1248_e240 "$X/checkpoint_epoch240.pt"
log "curvature reads finished"
