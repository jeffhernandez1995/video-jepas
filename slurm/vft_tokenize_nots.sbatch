#!/usr/bin/env bash
#SBATCH -A commons
#SBATCH -p commons
#SBATCH -J vft_tok
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --gres=gpu:lovelace:4
#SBATCH -t 24:00:00
#SBATCH -o /scratch/CLUSTER_USER/logs/%x_%j.out
# VideoFlexTok tokenization (scripts/vft/vft_tokenize.py) on one NOTS node: ranks BASE..BASE+G-1 of WORLD (G GPUs),
# so several jobs can split one pass. Shards are written atomically and skipped when present, so a
# resubmitted (or scavenge-preempted) job resumes. Code from a snapshot (SNAP); the env is the packed probe
# env (vnp.tar.gz) plus the VideoFlexTok source and its extra packages (vft_extras.tar.gz), unpacked to
# node RAM: /scratch purges files unread for 14 days.
#   sbatch --export=ALL,SPLIT=train,BASE=0,WORLD=8 slurm/vft_tokenize_nots.sbatch
set -euo pipefail
: "${SPLIT:?}" "${BASE:=0}" "${WORLD:=4}"
cd "${SNAP:-/home/CLUSTER_USER/snapshots/vftpanda}"
CKPT=${CKPT:-/scratch/CLUSTER_USER/models/videoflextok/videoflextok_d18_d28}
TOK=${TOK:-/scratch/CLUSTER_USER/datasets/vft_tokens_panda}
D=/dev/shm/vft_${SLURM_JOB_ID:-$$}
trap 'rm -rf "$D"' EXIT
DEC=$(command -v pigz || command -v gzip)
mkdir -p "$D" && "$DEC" -dc /home/CLUSTER_USER/envs/vnp.tar.gz | tar xf - -C "$D" && tar xzf /home/CLUSTER_USER/envs/vft_extras.tar.gz -C "$D"
PY=$D/video_next_prediction/bin/python
export LD_LIBRARY_PATH=$D/video_next_prediction/lib PYTHONPATH=$D/site-packages:$D/ml-videoflextok
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/datasets/k710/.lance_index
"$PY" -c "import torch, videoflextok; print('env', torch.__version__, videoflextok.__file__, torch.cuda.device_count(), 'GPUs')"
mkdir -p "$TOK/$SPLIT"
NG=${SLURM_GPUS_ON_NODE:-4}
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" -W ignore scripts/vft/vft_tokenize.py --split "$SPLIT" --rank $((BASE + g)) --world "$WORLD" \
    --out "$TOK/$SPLIT" --ckpt "$CKPT" --size 256 --batch "${BATCH:-4}" --workers "${WORKERS:-10}" ${EXTRA:-} \
    > "$TOK/log_${SPLIT}_rank$((BASE + g)).txt" 2>&1 &
done
rc=0; for j in $(jobs -p); do wait "$j" || rc=1; done
tail -n 2 "$TOK"/log_"$SPLIT"_rank*.txt
exit $rc
