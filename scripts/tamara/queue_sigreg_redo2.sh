#!/usr/bin/env bash
# Tamara queue, part 2 of the SIGReg redo (prepared 2026-12-03; replaces the post-training half of
# queue_sigreg_redo.sh, whose 6 h wait for the Tok-CE hand-off would idle the GPUs). Waits for run A
# (emamse_m90_h124_sigregrf_k710_vitt) to finish training, then stops the old queue (tmux sigreg_redo; by then it
# only sleeps in its Tok-CE wait, and no trainer or probe of its is running), and runs, each step as soon as
# the previous ends: run A SSv2 whole-video v2 + fast e240 side by side, run A K400 whole-video v2, run B
# (emamse_m90_h1248_sigreg_k710_vitt, from Fuwen's hand-off) SSv2 v2 + fast e240. The Tok-CE
# [tokce_next_panda_k710_vitt] SSv2 v2 probe takes the first gap after its hand-off arrives (checked before
# every step). Finished steps are skipped.
#   tmux new -d -s sigreg_redo2 "bash /scratch/CLUSTER_USER/snapshots/queue_sigreg_redo/queue_sigreg_redo2.sh >> ~/mixbuild_logs/sigreg_redo.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs SN=/scratch/CLUSTER_USER/snapshots
PROBE=${PROBE:-$SN/wv2s}
STORE=${STORE:-/scratch/CLUSTER_USER/datasets/k400_wv}
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') q2 $*"; }

fast() {   # run epoch: fast cached probes of the student at that epoch, on GPU 0, niced
  local run=$1 ep=$2
  [ -f "$R/$run/evals/e${ep}_full_student.json" ] && { log "skip fast e$ep $run (done)"; return; }
  log "fast e$ep $run"
  (cd "$PROBE" && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 nice -n 19 python scripts/natural/eval_checkpoint.py --family nlp \
    --checkpoint "$R/$run/checkpoint_epoch$(printf %03d $ep).pt" --out "$R/$run/evals" --run "$run" --epoch $ep \
    --batch 128 --workers 8 > "$L/eval_${run}_e$ep.log" 2>&1)
  log "fast e$ep $run exited $?"
}

wv2() {   # run dataset family checkpoint [extra args]
  local run=$1 ds=$2 fam=$3 ck=$4; shift 4
  [ -f "$R/$run/evals/wv2_$ds.json" ] && { log "skip wv2 $ds $run (done)"; return; }
  log "wv2 $ds $run"
  (cd "$PROBE" && python -W ignore -m torch.distributed.run --standalone --master-port 29530 --nproc_per_node=8 \
    scripts/natural/probe_wholevideo.py --dataset "$ds" --family "$fam" --checkpoint "$ck" --out "$R/$run/evals" \
    --run "$run" --frames 8 --workers 12 "$@" > "$L/wv2_${run}_$ds.log" 2>&1)
  log "wv2 $ds $run exited $?: $(tail -1 "$L/wv2_${run}_$ds.log" | cut -c1-200)"
}

after() {   # SSv2 whole-video probe and the fast e240 probes, side by side
  fast "$1" 240 & local f=$!
  wv2 "$1" ssv2 nlp "$R/$1/checkpoint_epoch240.pt"
  wait $f
}

arrived() {   # run: copy its e240 checkpoint from ~/xfer/<run>/ (md5 checked) if handed off; true once here
  local run=$1 X=$HOME/xfer/$1
  [ -f "$R/$run/training_finished.json" ] && return 0
  [ -f "$X/training_finished.json" ] || return 1
  mkdir -p "$R/$run"
  cp -a "$X/checkpoint_epoch240.pt" "$X/config.json" "$R/$run/" \
    && { [ ! -e "$X/calibration" ] || cp -a "$X/calibration" "$R/$run/"; } \
    && { [ ! -e "$X/code" ] || cp -a "$X/code" "$R/$run/"; } \
    && (cd "$R/$run" && md5sum -c --quiet "$X/checkpoint_epoch240.pt.md5") \
    && cp -a "$X/training_finished.json" "$R/$run/" && { log "$run arrived (md5 ok)"; return 0; }
  log "$run copy failed or md5 mismatch"; rm -f "$R/$run/training_finished.json"; return 1
}

TC=tokce_next_panda_k710_vitt
tc_gap() { arrived $TC && wv2 $TC ssv2 nlp "$R/$TC/checkpoint_epoch240.pt"; true; }

RA=emamse_m90_h124_sigregrf_k710_vitt RB=emamse_m90_h1248_sigreg_k710_vitt
until [ -f "$R/$RA/training_finished.json" ]; do sleep 60; done
log "run A training finished"
for i in $(seq 30); do pgrep -f "scripts/natural/train_nlp.py" >/dev/null || break; sleep 20; done   # trainer exit
if tmux has-session -t sigreg_redo 2>/dev/null; then
  if pgrep -f "scripts/natural/(probe_wholevideo|eval_checkpoint|train_nlp).py" >/dev/null; then
    log "a probe or trainer is still running: old queue left alone, this queue stops"; exit 1
  fi
  tmux kill-session -t sigreg_redo && log "old queue (tmux sigreg_redo) stopped"
fi
tc_gap; after $RA
tc_gap; wv2 $RA k400 nlp "$R/$RA/checkpoint_epoch240.pt" --store "$STORE"
until arrived $RB; do tc_gap; sleep 600; done
tc_gap; after $RB
until arrived $TC; do sleep 600; done
tc_gap
log "sigreg redo queue finished"
