#!/usr/bin/env bash
#SBATCH -A commons
#SBATCH -p commons
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --gres=gpu:lovelace:4
#SBATCH --signal=B:USR1@600
#SBATCH -o /scratch/CLUSTER_USER/logs/%x_%j.out
# One tier-1 arm (2026-12-03, scripts/tamara/tier1_arms.py) on a NOTS 4-GPU node, world 4 x 64 (global batch
# 256), from the frozen tier-1 snapshot: calibration (200 unregularized steps, scale 0.1) unless the arm gives
# gamma (NOT compiled, since 2026-12-04: compiled blocks refuse calibrate_gamma's retain_graph backward for
# straightening and the Split guard; this copy lives in snapshots/tier1_run, the frozen snapshot is unchanged),
# then training compiled, stopped cleanly after epoch 60 (resumable; a rerun continues from
# checkpoint_last.pt). Ten minutes before the time limit Slurm sends USR1 and the trainer is asked to stop at
# its next 50-step check, so a timed-out job also leaves an exact resume point. No W&B on NOTS (no login).
#   sbatch -J t1:<run> -t 06:00:00 --export=ALL,RUN=<run>,ARM=B,SEED=0,CAL=1,GAMMA=,SETS="k=v k=v" tier1_nots.sbatch
set -uo pipefail
set -f                                  # SETS holds brackets (horizons=[1,2,4]): no globbing
: "${RUN:?}" "${ARM:?}" "${SETS:?}" "${SEED:=0}" "${CAL:=1}" "${GAMMA:=}" "${STOP:=30}"   # STOP: the rung (30 since 2026-12-04)
SNAP=${SNAP:-/home/CLUSTER_USER/snapshots/tier1}
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
OUT=/scratch/CLUSTER_USER/runs_tier1/$RUN
cd "$SNAP"
D=/dev/shm/t1_${SLURM_JOB_ID:-$$}; trap 'rm -rf "$D"' EXIT
mkdir -p "$D" && pigz -dc /home/CLUSTER_USER/envs/vnp.tar.gz | tar xf - -C "$D"
PY=$D/video_next_prediction/bin/python
export LD_LIBRARY_PATH=$D/video_next_prediction/lib OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/datasets/k710/.lance_index TORCHINDUCTOR_CACHE_DIR=$D/inductor
mkdir -p "$OUT"
echo "$(date +'%F %T') $RUN on $(hostname -s), job ${SLURM_JOB_ID:-}, snapshot $SNAP, sets: $SETS"
RUNNER="$PY -W ignore -m torch.distributed.run --standalone --master-port 29600 --nproc_per_node=4 scripts/natural/train_nlp.py \
  --size vit_tiny --arm $ARM --data $DATA --workers 10 --batch 256 --seed $SEED --no-wandb"
child=
trap '[ -n "$child" ] && touch "$OUT/stop_requested"; echo "$(date +%T) USR1: stop requested"' USR1
if [ "$CAL" = 1 ] && [ ! -f "$OUT/calibration/calibration.json" ]; then
  rm -rf "$OUT/calibration"
  $RUNNER --out "$OUT/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $SETS > "$OUT/calibration.log" 2>&1 &
  child=$!; wait $child; rc=$?; child=
  [ -f "$OUT/calibration/calibration.json" ] || { echo "calibration failed ($rc): $(tail -3 "$OUT/calibration.log")"; exit 1; }
fi
G=(--gamma-file "$OUT/calibration/calibration.json")
[ "$CAL" = 1 ] || G=(--gamma "$GAMMA")
rm -f "$OUT/stop_requested"            # a leftover of the rung-30 stop of an old-sbatch job must not stop a resume
$RUNNER --compile --out "$OUT" --stop-epoch "$STOP" "${G[@]}" --set $SETS >> "$OUT/train.log" 2>&1 &
child=$!; rc=1
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done   # a USR1 interrupts wait: wait again
echo "$(date +'%F %T') trainer exited $rc; $(ls "$OUT" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
