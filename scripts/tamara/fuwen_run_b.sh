#!/usr/bin/env bash
# Run B of the SIGReg redo (user approved 2026-12-02) on Fuwen's 8 A40s after Tok-CE [tokce_next_panda_k710_vitt]
# training (tmux tokce): emamse_m90_h1248_sigreg_k710_vitt = run 1 (emamse_m90_h124_sigreg_k710_vitt) with
# horizons [1,2,4,8] (h8 a third 0.15 side horizon), pooled guard rows and guard_from as in run 1, same command
# as Tamara's train() otherwise (seed 0, CAL_SCALE 0.1, gamma recalibrated). Then the hand-off to Tamara through
# ~/xfer/<run>/ (training_finished.json last; Tamara runs SSv2 whole-video v2 and the fast probes), and the K400
# whole-video v2 probe here from Fuwen's frame store copy, results to ~/xfer/results/<run>/.
#   tmux new -d -s sigreg_runb "bash /scratch/CLUSTER_USER/snapshots/emamse_m90_h1248_sigreg_k710_vitt/fuwen_run_b.sh >> ~/mixbuild_logs/fuwen_run_b.log 2>&1"
set -uo pipefail
run=emamse_m90_h1248_sigreg_k710_vitt
E=/scratch/CLUSTER_USER/envs/video_next_prediction
SN=/scratch/CLUSTER_USER/snapshots R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs X=$HOME/xfer/$run
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
STORE=/scratch/CLUSTER_USER/datasets/k400_wv PROBE=$SN/wv2s
TOKCE=$R/tokce_next_panda_k710_vitt
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') $*"; }

# 2026-12-03: the user deprioritized Tok-CE; it was stopped (stop_requested, checkpoint_last.pt kept) and run B
# started right after with NO_TOKCE_WAIT=1, which waits only for the Tok-CE trainer to exit.
if [ "${NO_TOKCE_WAIT:-0}" = 1 ]; then
  while pgrep -f "scripts/vft/train_vft.py" >/dev/null; do sleep 30; done
  log "Tok-CE trainer not running; starting without waiting for its training to finish"
else
  until [ -f "$TOKCE/training_finished.json" ] && ! tmux has-session -t tokce 2>/dev/null; do sleep 300; done
  log "Tok-CE training finished"
fi
if [ ! -f "$R/$run/training_finished.json" ]; then
  log "train $run on $(hostname -s)"
  CODE=$SN/$run DEVICES=0,1,2,3,4,5,6,7 PORT=29520 SET="guard=sigreg horizons=[1,2,4,8]" CAL_SCALE=0.1 \
    bash "$SN/$run/scripts/tamara/run_screen.sh" "$run" "$DATA" >> "$L/fuwen_$run.log" 2>&1
  log "train $run exited $?"
fi
[ -f "$R/$run/training_finished.json" ] || { log "$run did not finish: no hand-off"; exit 1; }
if [ ! -f "$X/training_finished.json" ]; then
  mkdir -p "$X"
  cp -a "$R/$run/checkpoint_epoch240.pt" "$R/$run/config.json" "$R/$run/calibration" "$R/$run/code" "$X/" \
    && (cd "$X" && md5sum checkpoint_epoch240.pt > checkpoint_epoch240.pt.md5) \
    && cp -a "$R/$run/training_finished.json" "$X/" \
    && log "handed off to $X" || log "hand-off copy failed"
fi
if [ ! -f "$R/$run/evals/wv2_k400.json" ]; then
  log "wv2 k400 $run"
  (cd "$PROBE" && python -W ignore -m torch.distributed.run --standalone --master-port 29530 --nproc_per_node=8 \
    scripts/natural/probe_wholevideo.py --dataset k400 --family nlp --checkpoint "$R/$run/checkpoint_epoch240.pt" \
    --out "$R/$run/evals" --run "$run" --frames 8 --workers 12 --store "$STORE" > "$L/fuwen_wv2_${run}_k400.log" 2>&1)
  log "wv2 k400 $run exited $?: $(tail -1 "$L/fuwen_wv2_${run}_k400.log" | cut -c1-200)"
fi
[ -f "$R/$run/evals/wv2_k400.json" ] && mkdir -p "$HOME/xfer/results/$run" && cp -a "$R/$run/evals/wv2_k400.json" "$HOME/xfer/results/$run/"
log "run B queue finished"
