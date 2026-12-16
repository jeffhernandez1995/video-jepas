#!/usr/bin/env bash
#SBATCH -A SLURM_ACCT
#SBATCH -p commons
#SBATCH -J wv_probe
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:h200:4
#SBATCH -t 24:00:00
#SBATCH -o /scratch/CLUSTER_USER/logs/%x_%j.out
# Whole-video frozen probe (scripts/natural/probe_wholevideo.py, protocol whole_video_v2) of a reference
# encoder on RANGE (4 H200), run from a code snapshot (SNAP, default /home/CLUSTER_USER/snapshots/wv2: RANGE /home
# is not purged). Frames: 16 for tubelet-2 encoders, 8 for tubelet-1 and per-frame ones. The probe saves
# its state every epoch, so a resubmitted job resumes; it exits at once when the result exists.
#   sbatch -J wv2_ssv2_vjepa --export=ALL,CKPT=/scratch/CLUSTER_USER/models/vjepa_vitl16/vitl16.pth.tar,OUT=/scratch/CLUSTER_USER/runs/ref_vjepa,RUN=ref_vjepa,DATASET=ssv2,FAMILY=vjepa,FRAMES=16 slurm/probe_wv_range.sbatch
set -euo pipefail
cd "${SNAP:-/home/CLUSTER_USER/snapshots/wv2}"
: "${CKPT:?}" "${OUT:?}" "${RUN:?}" "${DATASET:?}" "${FAMILY:?}" "${FRAMES:?}"
# The env (a packed copy of Tamara's video_next_prediction, which also holds the eval packages) lives
# as one file in /home and is unpacked to node RAM per job: /scratch purges files unread for 14 days
# and wiped the scratch env twice, and /scratch writes ~26 small files/s (60k files ~ 40 min).
ENVTGZ=${ENVTGZ:-/home/CLUSTER_USER/envs/vnp.tar.gz}
ENVDIR=/dev/shm/vnp_${SLURM_JOB_ID:-$$}
trap 'rm -rf "$ENVDIR"' EXIT
DEC=$(command -v pigz || command -v gzip)
mkdir -p "$ENVDIR" && "$DEC" -dc "$ENVTGZ" | tar xf - -C "$ENVDIR"
PY=$ENVDIR/video_next_prediction/bin/python
export LD_LIBRARY_PATH=$ENVDIR/video_next_prediction/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
"$PY" -c "import torch, timm, transformers, av; print('env', torch.__version__, timm.__version__, transformers.__version__, torch.cuda.device_count(), 'GPUs')"
# RANGE is logged in to W&B, but log offline as on NOTS (same /scratch/CLUSTER_USER/wandb) and sync later.
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb WANDB_MODE=${WANDB_MODE:-offline}
tag=wv2_${DATASET}$([ "$FRAMES" != 8 ] && echo "_${FRAMES}f" || true)
if [ -f "$OUT/evals/$tag.json" ]; then echo "$(date) $OUT/evals/$tag.json exists, nothing to do"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -W ignore -m torch.distributed.run --standalone --nproc_per_node="${SLURM_GPUS_ON_NODE:-4}" scripts/natural/probe_wholevideo.py \
  --dataset "$DATASET" --family "$FAMILY" --checkpoint "$CKPT" --out "$OUT/evals" --run "$RUN" --frames "$FRAMES" \
  --workers "${WORKERS:-20}" ${EXTRA:-}
