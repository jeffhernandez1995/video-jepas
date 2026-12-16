#!/usr/bin/env bash
# Tamara (2026-12-04): one short v3 dev run on GPUs 6-7 from snapshots/v3_dev, under the tier-1 yield rules
# (as v3_checks.sh: NOTS runs no tier-1 job, at most two milestones wait for a fast probe; while it runs the fast
# probes use GPUs 4-5; afterwards "4 5 6 7"). Never GPUs 0-3.
#   v3dev_run.sh <tag> <args to the python command after "python">   (log /scratch/CLUSTER_USER/speed/v3dev/<tag>.log)
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction R=/scratch/CLUSTER_USER/runs SNAP=/scratch/CLUSTER_USER/snapshots/v3_dev
GF=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus O=/scratch/CLUSTER_USER/speed/v3dev
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=6,7
tag=$1; shift; mkdir -p $O
log() { echo "$(date +'%F %T') v3dev $tag: $*" | tee -a $O/v3dev.log; }
setg() { echo "$1" > $GF.tmp && mv $GF.tmp $GF; }
backlog() {
  local n=0 m run ep o
  for m in $R/t1*/checkpoint_epoch0*.pt.md5; do
    [ -e "$m" ] || continue
    run=$(basename "$(dirname "$m")"); ep=$(basename "$m" .pt.md5); ep=${ep#checkpoint_epoch}; o=$R/$run/evals_tier1
    [ -f "$o/e${ep}_full_student_k400-ssv2.json" ] || [ -e "$o/.claim_e$ep" ] && continue
    [ "$(cat "$o/.fail_e$ep" 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n + 1))
  done; echo $n
}
allowed() { local nr t; read -r nr t < ~/xfer/tier1/nots_running 2>/dev/null || return 1
  [ "$nr" = 0 ] && [ $(( $(date +%s) - t )) -lt 1800 ] && [ "$(backlog)" -le 2 ]; }
busy67() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c -F -f <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1>=6{print $2}'); }
trap 'setg "4 5 6 7"' EXIT
for i in $(seq 120); do
  if allowed; then setg "4 5"; [ "$(busy67)" = 0 ] && break; else setg "4 5 6 7"; fi
  [ $i = 120 ] && { log "GPUs 6-7 not available within 2 h: not run"; exit 3; }
  sleep 60
done
log "start: $*"
(ulimit -n 65536; cd $SNAP && exec python "$@") > $O/$tag.log 2>&1
log "exit $?"
