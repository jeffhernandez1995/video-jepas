#!/usr/bin/env bash
# Put t1b2 first on Tamara right after t1a12 (user 12-05 02:44 "Yes, run it next"), without touching t1a12.
# The live runner (tmux tier1_tamara, bash pid 162943) has a fixed order and its trainer shares the pane's process
# group, so it cannot be stopped while t1a12 trains. This watcher waits for the runner's "t1a12 ... trainer exited"
# line, checks that t1a12 reached e030 and that no new trainer has started (the runner's next take() sleeps 30 s),
# stops that runner by pid, puts back any claim it took in that gap, and starts the same runner (tier1_site.sh, md5
# 8e980c05, unchanged) with FIRST=t1b2 in a new tmux tier1_tamara. t1b2's NOTS job goes through the controller's
# hand-over (claims/<run>.want, cancelled only while PENDING). If t1a12 fails, the old runner stops itself as usual
# and this watcher starts nothing.
#   tmux new -d -s t1b2_next "bash /scratch/CLUSTER_USER/snapshots/t1b2_next/t1b2_next.sh >> ~/mixbuild_logs/t1b2_next.log 2>&1"
set -uo pipefail
RUNNER_PID=162943 L=$HOME/mixbuild_logs/tier1_tamara.log C=$HOME/xfer/tier1/claims R=/scratch/CLUSTER_USER/runs_tier1
A=t1a12_emamse_m90_h1248_split_sg_st_k710_vitt B=t1b2_emamse_m90_h124_pool_k710_vitt
log() { echo "$(date +'%F %T') $*"; }
tr "\\0" " " < /proc/$RUNNER_PID/cmdline 2>/dev/null | grep -q -- "tier1_site.sh tamara" || { log "runner pid $RUNNER_PID not found; nothing done"; exit 1; }
log "waiting for $A to exit (runner pid $RUNNER_PID)"
until grep -q "$A trainer exited" "$L"; do
  kill -0 $RUNNER_PID 2>/dev/null || { log "runner ended before $A exited; nothing done"; exit 1; }
  sleep 2
done
T0=$(date +%s)
log "seen: $(grep "$A trainer exited" "$L" | tail -1)"
[ -f "$R/$A/checkpoint_epoch030.pt" ] || { log "$A has no e030: the old runner stops itself (FAILED claim); t1b2 not started"; exit 1; }
if pgrep -P $RUNNER_PID -f train_nlp.py >/dev/null; then
  log "the old runner already started a trainer: not stopped; t1b2 not moved"; exit 1
fi
kill $RUNNER_PID && log "old runner (pid $RUNNER_PID) stopped; no trainer was running"
sleep 3
pgrep -f "train_nlp.py .*--out $R/" >/dev/null && log "WARNING: a train_nlp.py is running after the stop"
for f in "$C"/t1*; do      # a claim the old runner took in the gap goes back to what it was
  case $f in *.want|*.denied|*.tmp|*.taking.*|*/$B) continue ;; esac
  [ $(stat -c %Y "$f") -ge $T0 ] || continue
  l=$(head -1 "$f")
  if [[ "$l" =~ ^tamara\ [^\ ]+\ \(was:\ (.*)\)$ ]]; then
    echo "${BASH_REMATCH[1]}" > "$f.tmp" && mv "$f.tmp" "$f" && log "$(basename $f): claim restored to \"${BASH_REMATCH[1]}\""
  elif [[ "$l" =~ ^tamara\  ]]; then
    rm -f "$f" && log "$(basename $f): free claim taken in the gap removed"
  fi
done
for k in $(seq 30); do tmux has-session -t =tier1_tamara 2>/dev/null || break; sleep 2; done
tmux has-session -t =tier1_tamara 2>/dev/null && { log "tmux tier1_tamara still exists; new runner not started"; exit 1; }
tmux new -d -s tier1_tamara "FIRST=$B bash /scratch/CLUSTER_USER/snapshots/tier1_run/tier1_site.sh tamara >> ~/mixbuild_logs/tier1_tamara.log 2>&1"
log "new runner started in tmux tier1_tamara with FIRST=$B (claim: $(head -1 $C/$B))"
