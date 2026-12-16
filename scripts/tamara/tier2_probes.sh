#!/usr/bin/env bash
# Tamara (2026-12-03): wide-grid fast probes (K400 + SSv2, eval_checkpoint.py --wide-grid, snapshots/wv2t) of the
# tier-1 milestones, on the GPUs listed in $CTL/gpus (re-read every pass; the probe trust study and the whole-video
# queue keep priority, so the list starts small and grows as they finish), one probe per GPU, earliest epoch
# first. Milestones arrive as runs/<run>/checkpoint_epochNNN.pt + .md5 (NOTS arms, through the Mac) or in the
# shared home ~/xfer/tier1/<run>/ (Fuwen arms), which this loop copies in (md5 checked). Output
# runs/<run>/evals_tier1/eNNN_full_student_k400-ssv2.json. A failed probe is retried twice, then left (flag file).
# 2026-12-08 tier 2: copy of tier1_probes.sh (md5 44a6389e) that also probes runs/t2* (glob t[12]*); same GPU list
# file (snapshots/tier1_probes/gpus), same probe command and outputs. Replaces the idle tier1_probes loop.
#   tmux new -d -s tier2_probes "bash /scratch/CLUSTER_USER/snapshots/tier2_probes/tier2_probes.sh >> ~/mixbuild_logs/tier1_probes.log 2>&1"
E=/scratch/CLUSTER_USER/envs/video_next_prediction R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs
CTL=/scratch/CLUSTER_USER/snapshots/tier1_probes X=$HOME/xfer/tier1
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
log() { echo "$(date +'%F %T') $*"; }
declare -A PID
while :; do
  # Fuwen hand-offs from the shared home
  for m in "$X"/*/checkpoint_epoch0*.pt.md5; do
    [ -e "$m" ] || continue
    run=$(basename "$(dirname "$m")"); ck=$(basename "$m" .md5)
    [ -f "$R/$run/$ck.md5" ] && continue
    mkdir -p "$R/$run"
    cp -a "$X/$run/$ck" "$R/$run/" && cp -a "$X/$run/config.json" "$R/$run/" 2>/dev/null
    [ -d "$X/$run/calibration" ] && cp -a "$X/$run/calibration" "$R/$run/" 2>/dev/null
    if (cd "$R/$run" && md5sum -c --quiet "$m"); then cp "$m" "$R/$run/$ck.md5"; log "$run $ck from Fuwen (md5 ok)"
    else rm -f "$R/$run/$ck"; log "$run $ck copy md5 mismatch, retry"; fi
  done
  for g in $(cat "$CTL/gpus" 2>/dev/null || echo 7); do
    p=${PID[$g]:-}
    [ -n "$p" ] && kill -0 "$p" 2>/dev/null && continue
    PID[$g]=
    next=
    for ep in 015 030 045 060; do
      for m in "$R"/t[12]*/checkpoint_epoch$ep.pt.md5; do
        [ -e "$m" ] || continue
        run=$(basename "$(dirname "$m")"); o=$R/$run/evals_tier1
        [ -f "$o/e${ep}_full_student_k400-ssv2.json" ] && continue
        [ -e "$o/.claim_e$ep" ] && continue
        [ "$(cat "$o/.fail_e$ep" 2>/dev/null || echo 0)" -ge 3 ] && continue
        next="$run $ep"; break 2
      done
    done
    [ -z "$next" ] && break
    set -- $next; run=$1; ep=$2; o=$R/$run/evals_tier1; mkdir -p "$o"; echo "$g" > "$o/.claim_e$ep"
    log "probe $run e$ep on GPU $g"
    ( cd /scratch/CLUSTER_USER/snapshots/wv2t && CUDA_VISIBLE_DEVICES=$g nice -n 19 python scripts/natural/eval_checkpoint.py --family nlp \
        --checkpoint "$R/$run/checkpoint_epoch$ep.pt" --out "$o" --run "$run" --epoch $((10#$ep)) --batch 128 --workers 8 \
        --no-wandb --wide-grid --datasets k400 ssv2 > "$L/tier1_probe_${run}_e$ep.log" 2>&1
      rc=$?
      [ $rc = 0 ] || echo $(( $(cat "$o/.fail_e$ep" 2>/dev/null || echo 0) + 1 )) > "$o/.fail_e$ep"
      rm -f "$o/.claim_e$ep"; echo "$(date +'%F %T') probe $run e$ep exited $rc" ) &
    PID[$g]=$!
  done
  sleep 300
done
