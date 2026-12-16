#!/usr/bin/env bash
# Fuwen (2026-12-02): Panda VideoFlexTok tokens and the Tok-CE next ViT-T run (tokce_next_panda_k710_vitt),
# after Fuwen's K400 probes (fuwen_queue.sh) end, since the SIGReg numbers come first. Code from the snapshot
# S. Steps, each skipped when its output exists:
#   1. val tokens: K400 val mp4s copied from Tamara over the zero-byte placeholders (NOTS's copy was purged).
#   2. cache_val.py, checking the held-out pick against the k600 token set.
#   3. the val mp4s are truncated back to zero-byte placeholders (frees ~29 GB).
#   4. train tokens last-first (REVERSE=1) with claim files in ~/xfer/panda_claims, meeting the forward NOTS
#      jobs (3010663/4) in the middle; claims for shards NOTS has finished are added from the Mac.
#   5. waits for train/COMPLETE (written from the Mac once NOTS's shards are merged here and all are checked).
#   6. Tok-CE next on all 8 GPUs, world 8 x 32 (global batch 256, the vftN lr and schedule; vftN_k710_vitt ran
#      at 4 x 64, decided 2026-12-02: nothing in train_vft.py depends on the per-rank split), K 16, id loss; W&B online.
#   tmux new -d -s tokce "bash /scratch/CLUSTER_USER/snapshots/tokce_panda/fuwen_tokce.sh >> ~/mixbuild_logs/fuwen_tokce.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
S=/scratch/CLUSTER_USER/snapshots/tokce_panda L=$HOME/mixbuild_logs
TOK=/scratch/CLUSTER_USER/datasets/vft_tokens_panda K=/scratch/CLUSTER_USER/datasets/k400/val
RUN=tokce_next_panda_k710_vitt OUT=/scratch/CLUSTER_USER/runs/tokce_next_panda_k710_vitt
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH PYTHONUNBUFFERED=1
log() { echo "$(date +'%F %T') tokce $*"; }
cd "$S" || exit 1

while tmux has-session -t fuwen_queue 2>/dev/null; do sleep 300; done
log "fuwen K400 queue ended; df $(df -h /scratch | awk 'NR==2{print $4}') free"

nval=$(ls "$TOK/val" 2>/dev/null | grep -c '^val_[0-9]*\.npz$')
if [ "$nval" -lt 40 ] && [ ! -f "$TOK/val_frames224_4096.npy" ]; then
  n=$(find "$K" -name '*.mp4' -size +0 | wc -l)
  [ "$n" -ge 19881 ] || { log "raw K400 val mp4s missing ($n of 19881): stop"; exit 1; }
  log "val tokens"
  SPLIT=val OUT=$TOK bash scripts/vft/tok_panda_local.sh
  nval=$(ls "$TOK/val" | grep -c '^val_[0-9]*\.npz$')
  log "val tokens exited $?: $nval shards"
  [ "$nval" -eq 40 ] || { log "expected 40 val shards: stop"; exit 1; }
fi

if [ ! -f "$TOK/val_frames224_4096.npy" ]; then
  log "cache_val with check-pick"
  OMP_NUM_THREADS=1 python -W ignore scripts/vft/cache_val.py --tokens "$TOK" --check-pick "$TOK/k600_val_pick_4096.npy" \
    > "$TOK/cache_val.log" 2>&1 || { log "cache_val failed: $(tail -2 "$TOK/cache_val.log")"; exit 1; }
  log "cache_val: $(head -1 "$TOK/cache_val.log"); $(tail -1 "$TOK/cache_val.log")"
fi
find "$K" -name '*.mp4' -size +0 -exec truncate -s 0 {} +
log "K400 val back to placeholders; df $(df -h /scratch | awk 'NR==2{print $4}') free"

if [ ! -f "$TOK/train/COMPLETE" ]; then
  log "train tokens, last-first, shared claims"
  SPLIT=train OUT=$TOK CLAIM=$HOME/xfer/panda_claims REVERSE=1 bash scripts/vft/tok_panda_local.sh
  log "train tokens exited $?: $(ls "$TOK/train" | grep -c '^train_[0-9]*\.npz$') shards here"
fi
until [ -f "$TOK/train/COMPLETE" ]; do sleep 300; done
log "train tokens complete: $(cat "$TOK/train/COMPLETE")"

[ -f "$OUT/training_finished.json" ] && { log "already trained"; exit 0; }
log "train $RUN, world 8 x 32"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2 WANDB_DIR=/scratch/CLUSTER_USER/wandb LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index \
  python -W ignore -m torch.distributed.run --standalone --master-port 29510 --nproc_per_node=8 scripts/vft/train_vft.py \
  --arm next --out "$OUT" --tokens "$TOK" --tokenizer EPFL-VILAB/videoflextok_d18_d28 --loss id --K 16 --batch 256 --workers 10 \
  >> "$L/fuwen_$RUN.log" 2>&1
log "train exited $?"
