#!/usr/bin/env bash
# Fuwen queue (2026-12-01), after run 3 trains there (scripts/tamara/fuwen_run3.sh): K400 whole-video v2
# probes from Fuwen's copy of the K400 frame store, with the same probe snapshot (wv2s) and arguments as
# Tamara, then the Panda tokenization of the train split, shared with Tamara through claim files in the
# shared home. Order: run 3 K400 (local checkpoint), run 2 K400 (checkpoint handed over by Tamara's queue in
# ~/xfer/<run2>/), Panda train tokens. Fuwen has no raw K400 videos: the probe's item list (k400_items, a
# glob of /scratch/CLUSTER_USER/datasets/k400/{train,val}/<class>/*.mp4) comes from zero-byte placeholders with
# Tamara's names; the frames come from the store (--store), which keys videos by those paths.
# Probe results are copied to ~/xfer/results/<run>/ for Tamara's run directories.
#   tmux new -d -s fuwen_queue "bash /scratch/CLUSTER_USER/snapshots/fuwen_queue/fuwen_queue.sh >> ~/mixbuild_logs/fuwen_queue.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs SN=/scratch/CLUSTER_USER/snapshots
PROBE=$SN/wv2s TOKSN=$SN/vftpanda Q=$SN/fuwen_queue
STORE=/scratch/CLUSTER_USER/datasets/k400_wv
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') fuwen $*"; }

wv2() {   # run dataset family checkpoint [extra args]
  local run=$1 ds=$2 fam=$3 ck=$4; shift 4
  [ -f "$R/$run/evals/wv2_$ds.json" ] && { log "skip wv2 $ds $run (done)"; return; }
  log "wv2 $ds $run"
  (cd "$PROBE" && python -W ignore -m torch.distributed.run --standalone --master-port 29530 --nproc_per_node=8 \
    scripts/natural/probe_wholevideo.py --dataset "$ds" --family "$fam" --checkpoint "$ck" --out "$R/$run/evals" \
    --run "$run" --frames 8 --workers 12 "$@" > "$L/fuwen_wv2_${run}_$ds.log" 2>&1)
  log "wv2 $ds $run exited $?: $(tail -1 "$L/fuwen_wv2_${run}_$ds.log" | cut -c1-200)"
  [ -f "$R/$run/evals/wv2_$ds.json" ] && mkdir -p "$HOME/xfer/results/$run" \
    && cp -a "$R/$run/evals/wv2_$ds.json" "$HOME/xfer/results/$run/"
}

R2=emamse_m90_h8_sigreg_k710_vitt R3=emamse_m90_shift16_sigreg_k710_vitt
until [ -f "$R/$R3/training_finished.json" ] && ! tmux has-session -t emamse_shift16 2>/dev/null; do sleep 300; done
until [ -f "$Q/store_verified" ]; do sleep 300; done
log "run 3 done, store verified"
wv2 $R3 k400 nlp "$R/$R3/checkpoint_epoch240.pt" --store "$STORE"

X=$HOME/xfer/$R2
until [ -f "$R/$R2/training_finished.json" ]; do
  if [ -f "$X/training_finished.json" ]; then
    mkdir -p "$R/$R2"
    cp -a "$X/checkpoint_epoch240.pt" "$X/config.json" "$R/$R2/" \
      && (cd "$R/$R2" && md5sum -c --quiet "$X/checkpoint_epoch240.pt.md5") \
      && cp -a "$X/training_finished.json" "$R/$R2/" && log "run 2 checkpoint arrived (md5 ok)" \
      || { log "run 2 copy failed or md5 mismatch"; rm -f "$R/$R2/training_finished.json"; sleep 300; }
  else
    sleep 300
  fi
done
wv2 $R2 k400 nlp "$R/$R2/checkpoint_epoch240.pt" --store "$STORE"

log "Panda train tokens (shared claims)"
(cd "$TOKSN" && SPLIT=train CLAIM=$HOME/xfer/panda_claims bash scripts/vft/tok_panda_local.sh)
log "Panda train tokens exited $?; shards here: $(ls /scratch/CLUSTER_USER/datasets/vft_tokens_panda/train | grep -c '^train_.*npz$')"
log "fuwen queue finished"
