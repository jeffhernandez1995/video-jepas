#!/usr/bin/env bash
# Tamara queue (2026-11-30) for the EMA-MSE masked SIGReg ViT-T runs on K710-20%, all on the 8 A40s with the
# same world size and global batch, each trained from its own code snapshot (/scratch/CLUSTER_USER/snapshots/<run>):
#   1. emamse_m90_h124_sigreg_k710_vitt     horizons [1, 2, 4]           (started by hand; waited for here)
#   2. emamse_m90_h8_sigreg_k710_vitt       horizons [8], guard rows from frame burnin on (guard_from=burnin)
#   3. emamse_m90_shift16_sigreg_k710_vitt  horizons [0], teacher on the adjacent clip 16 frames later
# After each run: the whole-video v2 SSv2 probe (8 GPUs) and, at the same time on GPU 0, the fast cached
# probes (eval_checkpoint.py, all datasets). Then K400 whole-video v2 probes from the K400 frame store, once
# it exists, for the three runs, the LeVJEPA K710 ViT-T baseline and EMA-Bins masked h1-2-4 (nlpQm_k710_vitt).
# Probes run from the probe snapshot PROBE. Finished steps are skipped, so a rerun resumes the queue.
#   tmux new -d -s sigreg_queue "bash /scratch/CLUSTER_USER/snapshots/queue_sigreg/queue_sigreg_vitt.sh >> ~/mixbuild_logs/sigreg_queue.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs SN=/scratch/CLUSTER_USER/snapshots
PROBE=${PROBE:-$SN/wv2s}
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
STORE=${STORE:-/scratch/CLUSTER_USER/datasets/k400_wv}
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') $*"; }

train() {   # run "extra --set overrides"
  local run=$1 extra=$2
  [ -f "$R/$run/training_finished.json" ] && { log "skip training $run (done)"; return; }
  log "train $run ($extra)"
  CODE=$SN/$run DEVICES=0,1,2,3,4,5,6,7 PORT=29520 SET="guard=sigreg $extra" CAL_SCALE=0.1 \
    bash "$SN/$run/scripts/tamara/run_screen.sh" "$run" "$DATA" >> "$L/$run.log" 2>&1
  log "train $run exited $?"
  [ -f "$R/$run/training_finished.json" ] || { log "$run did not finish: queue stopped"; exit 1; }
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

fast() {   # run: fast cached probes of the e240 student, on GPU 0
  local run=$1
  [ -f "$R/$run/evals/e240_full_student.json" ] && { log "skip fast $run (done)"; return; }
  log "fast $run"
  (cd "$PROBE" && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python scripts/natural/eval_checkpoint.py --family nlp \
    --checkpoint "$R/$run/checkpoint_epoch240.pt" --out "$R/$run/evals" --run "$run" --epoch 240 --batch 128 --workers 8 \
    > "$L/eval_${run}_e240.log" 2>&1)
  log "fast $run exited $?"
}

after() {   # SSv2 whole-video probe and the fast probes, side by side
  fast "$1" & local f=$!
  wv2 "$1" ssv2 nlp "$R/$1/checkpoint_epoch240.pt"
  wait $f
}

R1=emamse_m90_h124_sigreg_k710_vitt R2=emamse_m90_h8_sigreg_k710_vitt R3=emamse_m90_shift16_sigreg_k710_vitt
until [ -f "$R/$R1/training_finished.json" ]; do sleep 600; done
while tmux has-session -t emamse_sigreg 2>/dev/null; do sleep 60; done
after $R1
train $R2 "horizons=[8] guard_from=burnin"
after $R2
train $R3 "horizons=[0] target_shift=16"
after $R3

until [ -f "$STORE/train.lance.stats.json" ] && [ -f "$STORE/val.lance.stats.json" ]; do sleep 900; done
log "K400 frame store found"
for run in $R1 $R2 $R3 nlpQm_k710_vitt; do wv2 $run k400 nlp "$R/$run/checkpoint_epoch240.pt" --store "$STORE"; done
EVAL_WEIGHTS=raw wv2 levjepa_k710_vitt_raw k400 levjepa \
  "$R/levjepa_k710_vitt/spt/runs/20260925/182451/22f594688131/checkpoints/epoch-0239.ckpt" --store "$STORE"
log "sigreg queue finished"
