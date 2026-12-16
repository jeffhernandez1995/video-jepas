#!/usr/bin/env bash
# Tamara queue, part 2 (2026-12-01, second version: K400 probes split with Fuwen). Takes over from
# queue_sigreg_vitt.sh, whose run-3 training moved to Fuwen (scripts/tamara/fuwen_run3.sh): the first queue
# trains run 2 and runs its SSv2 and fast probes, then fails at run 3 (its Tamara snapshot was renamed away)
# and exits. This queue then hands run 2's checkpoint to Fuwen (~/xfer/<run2>/, training_finished.json last)
# and runs, from the K400 frame store: K400 run 1, K400 EMA-Bins [nlpQm_k710_vitt], K400 LeVJEPA ViT-T raw.
# Before each probe it checks whether run 3's checkpoint has arrived from Fuwen (~/xfer/<run3>/); if so it
# copies it in (md5 checked) and runs run 3's SSv2 whole-video v2 and fast probes next. Fuwen runs the K400
# probes of runs 3 and 2 (scripts/tamara/fuwen_queue.sh). Afterwards: the Panda VideoFlexTok tokens, val split
# (K400 val mp4s, only here) and then the train split shared with Fuwen through claim files.
#   tmux new -d -s sigreg_k400 "bash /scratch/CLUSTER_USER/snapshots/queue_sigreg3/queue_sigreg_k400.sh >> ~/mixbuild_logs/sigreg_queue3.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs SN=/scratch/CLUSTER_USER/snapshots
PROBE=${PROBE:-$SN/wv2s}
STORE=${STORE:-/scratch/CLUSTER_USER/datasets/k400_wv}
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') $*"; }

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
X=$HOME/xfer/$R3

have3() {   # run 3's checkpoint is on Tamara (copying it from the hand-off if it has arrived)
  [ -f "$R/$R3/training_finished.json" ] && return 0
  [ -f "$X/training_finished.json" ] || return 1
  mkdir -p "$R/$R3"
  cp -a "$X/checkpoint_epoch240.pt" "$X/config.json" "$X/calibration" "$X/code" "$R/$R3/" \
    && (cd "$R/$R3" && md5sum -c --quiet "$X/checkpoint_epoch240.pt.md5") \
    && cp -a "$X/training_finished.json" "$R/$R3/" \
    && { log "run 3 checkpoint arrived from Fuwen (md5 ok)"; return 0; }
  log "run 3 hand-off copy failed or md5 mismatch"; rm -f "$R/$R3/training_finished.json"; return 1
}

ssv2_3() { have3 && after $R3; }

handoff2() {   # run 2's e240 checkpoint to the shared home for Fuwen's K400 probe
  local X=$HOME/xfer/$R2
  [ -f "$X/training_finished.json" ] && return
  mkdir -p "$X"
  cp -a "$R/$R2/checkpoint_epoch240.pt" "$R/$R2/config.json" "$X/" \
    && (cd "$X" && md5sum checkpoint_epoch240.pt > checkpoint_epoch240.pt.md5) \
    && cp -a "$R/$R2/training_finished.json" "$X/" && log "run 2 handed to Fuwen" || log "run 2 hand-off failed"
}

while tmux has-session -t sigreg_queue 2>/dev/null; do sleep 120; done
log "first queue ended"
[ -f "$R/$R2/training_finished.json" ] || { log "$R2 did not finish: queue stopped"; exit 1; }
handoff2
after $R2   # skipped if the first queue already ran both
until [ -f "$STORE/train.lance.stats.json" ] && [ -f "$STORE/val.lance.stats.json" ]; do sleep 900; done

ssv2_3
for run in $R1 nlpQm_k710_vitt; do
  wv2 $run k400 nlp "$R/$run/checkpoint_epoch240.pt" --store "$STORE"
  ssv2_3
done
EVAL_WEIGHTS=raw wv2 levjepa_k710_vitt_raw k400 levjepa \
  "$R/levjepa_k710_vitt/spt/runs/20260925/182451/22f594688131/checkpoints/epoch-0239.ckpt" --store "$STORE"
until have3; do sleep 600; done
after $R3
log "sigreg probes on Tamara finished"

TOKSN=$SN/vftpanda
log "Panda val tokens"
(cd "$TOKSN" && SPLIT=val bash scripts/vft/tok_panda_local.sh)
log "Panda val tokens exited $?"
log "Panda train tokens (shared claims)"
(cd "$TOKSN" && SPLIT=train CLAIM=$HOME/xfer/panda_claims bash scripts/vft/tok_panda_local.sh)
log "Panda train tokens exited $?; shards here: $(ls /scratch/CLUSTER_USER/datasets/vft_tokens_panda/train | grep -c '^train_.*npz$')"
log "tamara queue finished"
