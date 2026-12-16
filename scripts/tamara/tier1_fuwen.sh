#!/usr/bin/env bash
# Fuwen (2026-12-03, user approved "Yes, use Fuwen"): tier-1 arms on all 8 A40s, world 8 x 32, one at a time,
# from the frozen tier-1 snapshot, after run B [emamse_m90_h1248_sigreg_k710_vitt] has finished training and its
# queue (tmux sigreg_runb: hand-off to Tamara; its K400 probe is deferred, the probe snapshot is parked) has
# ended. Arm order: tier1_arms.py from the end (the six combined-target arms first), skipping arms NOTS has
# started (claims in ~/xfer/tier1/claims/<run>, written by whichever site starts the arm). Each arm:
# calibration (unless it gives gamma), training compiled, stopped cleanly after e060; every milestone (e015,
# e030, e045, e060) goes to ~/xfer/tier1/<run>/ with an md5 file written last (Tamara's tier1_probes.sh takes it).
#   tmux new -d -s tier1 "bash /scratch/CLUSTER_USER/snapshots/tier1/tier1_fuwen.sh >> ~/mixbuild_logs/tier1_fuwen.log 2>&1"
set -uo pipefail
set -f
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 X=$HOME/xfer/tier1 DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') $*"; }
RB=/scratch/CLUSTER_USER/runs/emamse_m90_h1248_sigreg_k710_vitt
until [ -f "$RB/training_finished.json" ] && ! tmux has-session -t sigreg_runb 2>/dev/null; do sleep 300; done
log "run B finished and its queue ended: tier-1 arms start"
mkdir -p "$X/claims" "$R"
handoff() {   # run: copy new milestones to the shared home, md5 last
  local run=$1 ep
  for ep in 015 030 045 060; do
    local ck=checkpoint_epoch$ep.pt
    [ -f "$R/$run/$ck" ] && [ ! -f "$X/$run/$ck.md5" ] || continue
    mkdir -p "$X/$run"
    cp -a "$R/$run/$ck" "$R/$run/config.json" "$X/$run/" && { [ ! -d "$R/$run/calibration" ] || cp -a "$R/$run/calibration" "$X/$run/"; } \
      && (cd "$X/$run" && md5sum "$ck" > "$ck.md5.tmp" && mv "$ck.md5.tmp" "$ck.md5") && log "$run e$ep handed off"
  done
}
cd "$SNAP"
python3 scripts/tamara/tier1_arms.py --world 8 --json > "$R/arms_world8.json"
n=$(python3 -c "import json;print(len(json.load(open('$R/arms_world8.json'))))")
for ((i = n - 1; i >= 0; i--)); do
  spec=$(python3 -c "
import json; a = json.load(open('$R/arms_world8.json'))[$i]
print(a['name'], a['arm'], a['seed'], int(a['calibrate']), a['gamma'] if a['gamma'] is not None else '-', ' '.join(a['set']))")
  read -r run arm seed cal gamma sets <<< "$spec"
  [ -f "$R/$run/stopped_epoch060.json" ] && continue
  if [ -e "$X/claims/$run" ] && ! grep -q '^fuwen' "$X/claims/$run"; then continue; fi
  echo "fuwen $(date +%F\ %T)" > "$X/claims/$run"
  log "arm $run ($arm, seed $seed): $sets"
  RUNNER="python -W ignore -m torch.distributed.run --standalone --master-port 29600 --nproc_per_node=8 scripts/natural/train_nlp.py \
    --size vit_tiny --arm $arm --data $DATA --workers 10 --batch 256 --seed $seed --compile --no-wandb"
  mkdir -p "$R/$run"
  if [ "$cal" = 1 ] && [ ! -f "$R/$run/calibration/calibration.json" ]; then
    rm -rf "$R/$run/calibration"
    $RUNNER --out "$R/$run/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $sets > "$R/$run/calibration.log" 2>&1
    [ -f "$R/$run/calibration/calibration.json" ] || { log "$run calibration failed: $(tail -2 "$R/$run/calibration.log")"; continue; }
  fi
  G="--gamma-file $R/$run/calibration/calibration.json"; [ "$cal" = 1 ] || G="--gamma $gamma"
  $RUNNER --out "$R/$run" --stop-epoch 60 $G --set $sets >> "$R/$run/train.log" 2>&1 &
  t=$!
  while kill -0 $t 2>/dev/null; do handoff "$run"; sleep 300; done
  wait $t; log "$run trainer exited $?: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
  handoff "$run"
done
log "tier-1 arms on Fuwen finished"
