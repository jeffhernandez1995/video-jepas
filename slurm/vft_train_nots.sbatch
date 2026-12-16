#!/usr/bin/env bash
#SBATCH -A commons
#SBATCH -p commons
#SBATCH -J vft_train
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --gres=gpu:lovelace:4
#SBATCH -t 24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH -o /scratch/CLUSTER_USER/logs/%x_%j.out
# One 24-hour link of a chained Tok-CE ViT-T run (scripts/vft/train_vft.py) on a 4-GPU NOTS node, global
# batch 256 (64 per rank; vftN_k710_vitt ran 4 x 64 on Tamara as well). Resumes from checkpoint_last.pt and
# exits at once when training_finished.json exists; SIGUSR1 (15 min before the limit) becomes
# $OUT/stop_requested, which rank 0 polls before saving. Chain links with --dependency=afterany.
#   sbatch --export=ALL,RUN=tokce_next_panda_k710_vitt,ARM=next slurm/vft_train_nots.sbatch
set -uo pipefail
: "${RUN:?}" "${ARM:?}"
cd "${SNAP:-/home/CLUSTER_USER/snapshots/vftpanda}"
OUT=/scratch/CLUSTER_USER/runs/$RUN
TOK=${TOK:-/scratch/CLUSTER_USER/datasets/vft_tokens_panda}
D=/dev/shm/vftt_${SLURM_JOB_ID:-$$}
trap 'rm -rf "$D"' EXIT
DEC=$(command -v pigz || command -v gzip)
mkdir -p "$D" && "$DEC" -dc /home/CLUSTER_USER/envs/vnp.tar.gz | tar xf - -C "$D"
PY=$D/video_next_prediction/bin/python
export LD_LIBRARY_PATH=$D/video_next_prediction/lib OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export WANDB_DIR=/scratch/CLUSTER_USER/wandb WANDB_MODE=${WANDB_MODE:-offline} LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/datasets/k710/.lance_index
[ -f "$OUT/training_finished.json" ] && { echo "already finished: $OUT"; exit 0; }
mkdir -p "$OUT" /scratch/CLUSTER_USER/wandb
trap 'echo "$(date +%T) USR1: requesting checkpoint"; touch "$OUT/stop_requested"' USR1
"$PY" -W ignore -m torch.distributed.run --standalone --nproc_per_node="${SLURM_GPUS_ON_NODE:-4}" scripts/vft/train_vft.py \
  --arm "$ARM" --out "$OUT" --tokens "$TOK" --tokenizer "${TOKENIZER:-EPFL-VILAB/videoflextok_d18_d28}" \
  --workers "${WORKERS:-10}" ${EXTRA:-} &
child=$!
wait "$child"; rc=$?
while [ "$rc" -gt 128 ] && kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done
echo "trainer exited with $rc"
exit "$rc"
