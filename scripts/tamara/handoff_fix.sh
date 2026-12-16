#!/usr/bin/env bash
# Fuwen sidecar (2026-12-04) next to the running tier1_site.sh (md5 00156b67), whose handoff copies calibration/
# (with a read-only code copy) again at every milestone and so fails from the second one on. Every 2 minutes,
# for every tier-1 run here: each milestone checkpoint without its md5 in ~/xfer/tier1/<run>/ is copied with
# config.json (calibration/ only if not there yet), md5 checked, md5 file written last. Ends with the runner.
R=/scratch/CLUSTER_USER/runs_tier1 X=$HOME/xfer/tier1
log() { echo "$(date +'%F %T') $*"; }
while tmux has-session -t =tier1_fuwen 2>/dev/null; do
  for d in $R/t1*/; do
    run=$(basename $d)
    for ck in $d/checkpoint_epoch0*.pt; do
      [ -e "$ck" ] || continue; ck=$(basename $ck)
      [ -f "$X/$run/$ck.md5" ] && continue
      [ -n "$(find $d/$ck -newermt '-30 seconds')" ] && continue      # just written: next round
      mkdir -p "$X/$run"
      cp -a "$d/$ck" "$d/config.json" "$X/$run/" && { [ ! -d "$d/calibration" ] || [ -d "$X/$run/calibration" ] || cp -a "$d/calibration" "$X/$run/"; } \
        && (cd "$d" && md5sum "$ck" > "$X/$run/$ck.md5.tmp") && (cd "$X/$run" && md5sum -c --quiet "$ck.md5.tmp") \
        && mv "$X/$run/$ck.md5.tmp" "$X/$run/$ck.md5" && log "$run $ck handed off (sidecar)"
    done
  done
  sleep 120
done
log "runner ended: sidecar stops"
