#!/usr/bin/env bash
# Tamara (2026-12-03): the whole-video v3 checks (approved under "Full GPU pipeline"), on GPUs 6-7 only and only
# while they are spare (coordinator's scheduling call 2026-12-03): tier-1 training (GPUs 0-3) and tier-1 fast
# probes come first; GPUs 0-3 are never used.
#   allowed = NOTS runs no tier-1 arm (~/xfer/tier1/nots_running, written by the Mac controller every pass; older
#             than 30 min counts as not allowed) and at most two tier-1 milestones wait for a fast probe
#             (runs/t1*/checkpoint_epochNNN.pt.md5 without its probe json, not claimed, not given up).
# While allowed, the tier-1 fast probes run on GPUs 4-5 (snapshots/tier1_probes/gpus = "4 5") and, once no
# process is left on GPUs 6-7, the next step runs there, world 2 (global batch stays 256 videos):
#   1-4. throughput before/after, same GPU count (2) for both sides: v2 then v3, SSv2 then K400 (store), one
#        epoch on --limit 30000 items per split; videos/s from the logs (both sides share the box with the same
#        tier-1 load). Short: never interrupted.
#   5.   run 1 [emamse_m90_h124_sigreg_k710_vitt] e240 SSv2 whole-video v3 with v2's lr grid (--lrs 1e-4 3e-4
#        1e-3 3e-3 1e-2), to compare with its v2 result (evals/wv2_ssv2.json, world 8) next to the v2 seed-1
#        repeat (evals_trust/wv2_e240_seed1). Out: <run>/evals_v3check/wv3_ssv2.json. When no longer allowed it is
#        stopped right after its next per-epoch resume save and resumed later (resumable per epoch).
# When not allowed: GPUs 6-7 go back to the fast probes ("4 5 6 7").
# Code: snapshots/v3_checks (a copy of speed_dev: probe_wholevideo.py 5985c722, gpu_video_aug.py 49d587bd).
#   tmux new -d -s v3_checks "bash /scratch/CLUSTER_USER/snapshots/v3_checks/v3_checks.sh >> /scratch/CLUSTER_USER/speed/v3_checks.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction R=/scratch/CLUSTER_USER/runs O=/scratch/CLUSTER_USER/speed/v3_tput
SNAP=/scratch/CLUSTER_USER/snapshots/v3_checks GF=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=6,7
R1=emamse_m90_h124_sigreg_k710_vitt CK=$R/$R1/checkpoint_epoch240.pt STORE=/scratch/CLUSTER_USER/datasets/k400_wv
log() { echo "$(date +'%F %T') v3 $*"; }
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
allowed() {
  local nr t; read -r nr t < ~/xfer/tier1/nots_running 2>/dev/null || return 1
  [ "$nr" = 0 ] && [ $(( $(date +%s) - t )) -lt 1800 ] && [ "$(backlog)" -le 2 ]
}
busy67() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c -F -f <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1>=6{print $2}'); }
acquire() {   # wait until allowed and GPUs 6-7 are free of fast probes
  while :; do
    if allowed; then
      [ "$(cat $GF)" = "4 5" ] || { setg "4 5"; log "fast probes on GPUs 4-5; waiting for 6-7"; }
      [ "$(busy67)" = 0 ] && return 0
    else
      [ "$(cat $GF)" = "4 5 6 7" ] || { setg "4 5 6 7"; log "not allowed (nots_running '$(cat ~/xfer/tier1/nots_running 2>/dev/null)', backlog $(backlog)): GPUs 6-7 back to the fast probes"; }
    fi
    sleep 300
  done
}
probe() {     # outdir log args...: one whole-video probe on GPUs 6-7, world 2
  local out=$1 lg=$2; shift 2; mkdir -p "$out"
  # v3 workers return lists of per-frame JPEG tensors, each shared through its own file descriptor: the soft
  # limit of 1024 gives "received 0 items of ancdata" (12-04); raise it to 65536 (hard limit 262144)
  (ulimit -n 65536; cd $SNAP && exec setsid python -W ignore -m torch.distributed.run --standalone --master-port 29620 --nproc_per_node=2 \
    scripts/natural/probe_wholevideo.py --family nlp --checkpoint $CK --out "$out" --run $R1 --frames 8 --workers 12 \
    --no-wandb "$@" >> "$lg" 2>&1) &
}

until grep -q "fast probes now on GPUs" ~/mixbuild_logs/tier1_tamara.log 2>/dev/null; do sleep 300; done
log "tier-1 training has taken GPUs 0-3; v3 checks may use GPUs 6-7 when spare"
mkdir -p $O
for spec in "v2 ssv2" "v3 ssv2" "v2 k400" "v3 k400"; do
  set -- $spec; pr=$1 ds=$2; out=$O/${pr}_$ds
  [ -f "$out/w${pr}_$ds.json" ] && continue
  acquire; log "throughput $pr $ds (world 2, --limit 30000, 1 epoch)"
  rm -f "$out"/*.resume.pt
  st=(); [ $ds = k400 ] && st=(--store $STORE)
  probe "$out" "$O/${pr}_$ds.log" --protocol $pr --dataset $ds --epochs 1 --limit 30000 "${st[@]}"; wait $!
  log "throughput $pr $ds exited $?: $(grep -o '[0-9]* videos/s' "$O/${pr}_$ds.log" | tail -1)"
done
out=$R/$R1/evals_v3check; tries=0
until [ -f $out/wv3_ssv2.json ]; do
  acquire; log "run 1 e240 SSv2 v3 (v2 lr grid) $( [ -f $out/wv3_ssv2.resume.pt ] && echo resumed || echo start)"
  probe $out $out/wv3_ssv2.log --protocol v3 --dataset ssv2 --lrs 1e-4 3e-4 1e-3 3e-3 1e-2; p=$!
  while kill -0 $p 2>/dev/null; do
    sleep 60; allowed && continue
    m0=$(stat -c %Y $out/wv3_ssv2.resume.pt 2>/dev/null || echo 0)
    log "not allowed any more: stopping after the next resume save"
    while kill -0 $p 2>/dev/null && [ "$(stat -c %Y $out/wv3_ssv2.resume.pt 2>/dev/null || echo 0)" = "$m0" ]; do sleep 10; done
    pkill -TERM -s $p    # the probe's own session (setsid): torchrun and its ranks and workers
    sleep 30; break
  done
  wait $p; log "run 1 SSv2 v3 exited $?"
  ep=$(python -c "import torch;print(torch.load('$out/wv3_ssv2.resume.pt',map_location='cpu',weights_only=False)['epoch'])" 2>/dev/null || echo 0)
  [ "$ep" = "${last_ep:-x}" ] && tries=$((tries + 1)) || tries=0; last_ep=$ep
  [ -f $out/wv3_ssv2.json ] || [ $tries -lt 3 ] || { log "three runs without progress (epoch $ep): stop; see $out/wv3_ssv2.log"; break; }
done
setg "4 5 6 7"; log "v3 checks finished; GPUs 6-7 back to the fast probes"
