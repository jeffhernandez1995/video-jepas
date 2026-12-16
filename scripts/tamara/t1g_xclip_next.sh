#!/usr/bin/env bash
# Tamara (2026-12-05): guard-only XClip (t1g_guardonly_m90_h124_xclip) as Tamara's next arm. Its NOTS job 3060103
# hit the 5 h limit after e015 (Slurm USR1 at 4:50, exact stop at checkpoint_last.pt); the controller leaves it
# (flagged on the DataLoader-teardown traceback). Its run directory was copied NOTS -> Mac -> Tamara runs_tier1/
# (md5 checked, code identical to snapshots/tier1) and its claim moved to Tamara (user 12-04 "Yes, whoever is
# first"); the runner resumes it exactly from checkpoint_last.pt at world 4 (the NOTS split) to e030.
# The live runner (tier1_site.sh tamara, bash pid RUNNER_PID) has a fixed order and its trainer shares the pane's
# process group, so this waits for its next "<arm> trainer exited" line with that arm's e030 present and no new
# trainer started, stops it by pid, puts back any claim taken in the gap, and starts the same runner (md5 8e980c05)
# with FIRST=<this arm> in a new tmux tier1_tamara.
set -uo pipefail
RUNNER_PID=${RUNNER_PID:?} L=$HOME/mixbuild_logs/tier1_tamara.log C=$HOME/xfer/tier1/claims R=/scratch/CLUSTER_USER/runs_tier1
B=t1g_guardonly_m90_h124_xclip_k710_vitt
log() { echo "$(date +'%F %T') $*"; }
tr "\\0" " " < /proc/$RUNNER_PID/cmdline 2>/dev/null | grep -q -- "tier1_site.sh tamara" || { log "runner pid $RUNNER_PID not found; nothing done"; exit 1; }
n0=$(grep -c "trainer exited" "$L")
log "waiting for the runner's next arm exit (pid $RUNNER_PID; $n0 exits so far)"
while :; do
  until [ "$(grep -c "trainer exited" "$L")" -gt "$n0" ]; do
    kill -0 $RUNNER_PID 2>/dev/null || { log "runner ended by itself; nothing done"; exit 1; }
    sleep 2
  done
  line=$(grep "trainer exited" "$L" | tail -1); n0=$(grep -c "trainer exited" "$L")
  A=$(echo "$line" | awk '{print $3}'); TX=$(date -d "$(echo "$line" | awk '{print $1" "$2}')" +%s)
  log "seen: $line"
  [ -f "$R/$A/checkpoint_epoch030.pt" ] || { log "$A has no e030: the old runner stops itself; nothing done"; exit 1; }
  pgrep -P $RUNNER_PID -f train_nlp.py >/dev/null && { log "the runner already started its next trainer: waiting for the next gap"; continue; }
  break
done
kill $RUNNER_PID && log "old runner (pid $RUNNER_PID) stopped after $A; no trainer was running"
sleep 3
for f in "$C"/t1*; do
  case $f in *.want|*.denied|*.tmp|*.taking.*|*/$B) continue ;; esac
  [ $(stat -c %Y "$f") -ge $((TX - 2)) ] || continue
  l=$(head -1 "$f")
  if [[ "$l" =~ ^tamara\ [^\ ]+\ \(was:\ (.*)\)$ ]]; then
    echo "${BASH_REMATCH[1]}" > "$f.tmp" && mv "$f.tmp" "$f" && log "$(basename $f): claim restored to \"${BASH_REMATCH[1]}\""
  elif [[ "$l" =~ ^tamara\ [0-9_:-]+$ ]]; then
    rm -f "$f" && log "$(basename $f): free claim taken in the gap removed"
  fi
done
for k in $(seq 30); do tmux has-session -t =tier1_tamara 2>/dev/null || break; sleep 2; done
tmux has-session -t =tier1_tamara 2>/dev/null && { log "tmux tier1_tamara still exists; new runner not started"; exit 1; }
tmux new -d -s tier1_tamara "FIRST=$B bash /scratch/CLUSTER_USER/snapshots/tier1_run/tier1_site.sh tamara >> ~/mixbuild_logs/tier1_tamara.log 2>&1"
log "new runner started in tmux tier1_tamara with FIRST=$B (claim: $(head -1 $C/$B))"
