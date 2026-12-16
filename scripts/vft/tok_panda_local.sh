#!/usr/bin/env bash
# Panda VideoFlexTok tokens (EPFL-VILAB/videoflextok_d18_d28) on a non-Slurm 8-GPU server (Tamara, Fuwen):
# one vft_tokenize.py process per GPU, the same settings as slurm/vft_tokenize_nots.sbatch (256 px, batch 4,
# 10 workers), with the probe env plus the VideoFlexTok extras (vft_extras.tar.gz unpacked under
# /scratch/CLUSTER_USER/envs/vft_extras). Run from a code snapshot.
#   val  (K400 val mp4s; Tamara only):      SPLIT=val   bash scripts/vft/tok_panda_local.sh     (ranks 0-7 of 8)
#   train, shared with another machine:     SPLIT=train CLAIM=$HOME/xfer/panda_claims bash scripts/vft/tok_panda_local.sh
# With CLAIM every process runs world 1 / rank 0 and takes the next unclaimed shard (vft_tokenize.py
# --claim-dir), so two machines split the pass dynamically; each keeps its shards in its own OUT.
# REVERSE=1 takes the shards last-first (to meet a forward pass, e.g. the NOTS jobs, in the middle).
set -uo pipefail
: "${SPLIT:?}"
E=/scratch/CLUSTER_USER/envs/video_next_prediction X=/scratch/CLUSTER_USER/envs/vft_extras
CKPT=${CKPT:-/scratch/CLUSTER_USER/models/videoflextok/videoflextok_d18_d28}
OUT=${OUT:-/scratch/CLUSTER_USER/datasets/vft_tokens_panda}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
export LD_LIBRARY_PATH=$E/lib PYTHONPATH=$X/site-packages:$X/ml-videoflextok PATH=$E/bin:$PATH
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index
[ -f "$CKPT/config.json" ] || [ -d "$CKPT" ] || { echo "no tokenizer checkpoint at $CKPT"; exit 1; }
mkdir -p "$OUT/$SPLIT"
host=$(hostname -s)
IFS=, read -ra G <<< "$GPUS"
for i in "${!G[@]}"; do
  g=${G[$i]}
  if [ -n "${CLAIM:-}" ]; then sel=(--rank 0 --world 1 --claim-dir "$CLAIM"); else sel=(--rank "$i" --world "${#G[@]}"); fi
  CUDA_VISIBLE_DEVICES=$g python -W ignore scripts/vft/vft_tokenize.py --split "$SPLIT" "${sel[@]}" --out "$OUT/$SPLIT" \
    --ckpt "$CKPT" --size 256 --batch "${BATCH:-4}" --workers "${WORKERS:-10}" ${REVERSE:+--reverse} \
    > "$OUT/log_${SPLIT}_${host}_gpu$g.txt" 2>&1 &
done
rc=0; for j in $(jobs -p); do wait "$j" || rc=1; done
tail -qn 1 "$OUT"/log_"$SPLIT"_"$host"_gpu*.txt
exit $rc
