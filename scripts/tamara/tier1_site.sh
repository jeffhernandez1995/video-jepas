#!/usr/bin/env bash
# Tier-1 site runner for Fuwen and Tamara (2026-12-04), replacing tier1_fuwen.sh and tier1_tamara.sh. Code: the
# frozen tier-1 snapshot (snapshots/tier1, unchanged). Differences from those runners:
#   - calibration runs WITHOUT --compile. Compiled blocks donate their buffers to backward, and calibrate_gamma
#     takes a second gradient with retain_graph=True for straightening and for the Split guard's two terms, which
#     compiled blocks refuse ("compiled with non-empty donated buffers"; t1a23 and t1a24 failed this way on Fuwen
#     on 12-04). Training stays compiled (one backward per step), so the training path is unchanged.
#   - claims: a free arm is taken with noclobber, a "hold ..." claim is taken with an atomic rename; an arm with
#     this site's own claim (not FAILED) is resumed; every other claim is skipped. A trainer still running for
#     an arm (from the runner this one replaces) is waited for, not started twice.
#   - rung: STOP (default 30; user 2026-12-04 "Yes, epoch 30 first") via --stop-epoch; an arm is done for the rung
#     when its checkpoint_epoch<STOP>.pt exists and no trainer of it runs (an arm stopped by stop_requested just
#     after that milestone, like t1a22, counts as done; continuing past the rung needs the user's list).
#   - any failure (calibration, or a trainer that ends without the rung's milestone) writes "<site> FAILED ..."
#     to the claim and stops this runner.
# Per site:
#   fuwen   world 8 x 32 on all 8 A40s, every arm from the end of tier1_arms.py backwards; milestones to the
#           shared home ~/xfer/tier1/<run>/ (md5 last), which Tamara's tier1_probes.sh copies in. Starts once the
#           old runner (tmux tier1) has ended.
#   tamara  world 4 x 64 on GPUs 0-3 (the NOTS setting), the cheap arms (cost <= 1.5) from the end backwards;
#           milestones to runs/<run>/ (md5 last). Starts once the trust queue has logged "trust queue finished"
#           and its session has ended; then sets the fast-probe GPUs to "4 5 6 7" (v3_checks.sh may narrow them to
#           "4 5" while it runs) and waits until GPUs 0-3 have no compute process at two checks 5 min apart.
# FIRST="<run> ...": arms to take before the site's own order (Tamara: t1b1, user 12-04 "Yes, move one").
#   tmux new -d -s tier1_<site> "bash /scratch/CLUSTER_USER/snapshots/tier1_run/tier1_site.sh <site> >> ~/mixbuild_logs/tier1_<site>.log 2>&1"
set -uo pipefail
set -f
SITE=${1:?site: fuwen or tamara}
STOP=${STOP:-30}; MS=$(for e in 15 30 45 60; do [ $e -le $STOP ] && printf '%03d ' $e; done)
SNAP=/scratch/CLUSTER_USER/snapshots/tier1 E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs_tier1 C=$HOME/xfer/tier1/claims L=$HOME/mixbuild_logs
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
export LD_LIBRARY_PATH=$E/lib PATH=$E/bin:$PATH OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') $*"; }
case $SITE in
  fuwen)  WORLD=8 PORT=29600 OUT=$HOME/xfer/tier1 MAXCOST=99
          export LE_VJEPA_INDEX_CACHE=/scratch/CLUSTER_USER/cache/lance_index TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
          while tmux has-session -t =tier1 2>/dev/null; do sleep 300; done
          log "old runner (tmux tier1) has ended: $SITE runner starts" ;;
  tamara) WORLD=4 PORT=29610 OUT=/scratch/CLUSTER_USER/runs MAXCOST=1.5
          export CUDA_VISIBLE_DEVICES=0,1,2,3 TORCHINDUCTOR_CACHE_DIR=/scratch/CLUSTER_USER/cache/inductor_tier1
          busy03() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c -F -f <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1<4{print $2}'); }
          until grep -q "trust queue finished" $L/sigreg_redo.log && ! tmux has-session -t =sigreg_trust 2>/dev/null; do sleep 300; done
          G=/scratch/CLUSTER_USER/snapshots/tier1_probes/gpus
          log "trust queue finished; fast probes now on GPUs 4 5 6 7"
          echo "4 5 6 7" > $G.tmp && mv $G.tmp $G
          until [ "$(busy03)" = 0 ] && sleep 300 && [ "$(busy03)" = 0 ]; do log "GPUs 0-3 still in use, waiting"; sleep 300; done
          log "GPUs 0-3 free: tier-1 arms start" ;;
  *) echo "unknown site $SITE"; exit 2 ;;
esac
mkdir -p "$C" "$R" "$TORCHINDUCTOR_CACHE_DIR"

handoff() {   # run: copy new milestones to $OUT/<run>/, md5 checked, md5 file last
  local run=$1 ep
  for ep in $MS; do
    local ck=checkpoint_epoch$ep.pt
    [ -f "$R/$run/$ck" ] && [ ! -f "$OUT/$run/$ck.md5" ] || continue
    mkdir -p "$OUT/$run"
    # calibration/ holds a read-only code copy: copy it once, never over an earlier copy (12-04 fix)
    cp -a "$R/$run/$ck" "$R/$run/config.json" "$OUT/$run/" && { [ ! -d "$R/$run/calibration" ] || [ -d "$OUT/$run/calibration" ] || cp -a "$R/$run/calibration" "$OUT/$run/"; } \
      && (cd "$R/$run" && md5sum "$ck" > "$OUT/$run/$ck.md5.tmp") && (cd "$OUT/$run" && md5sum -c --quiet "$ck.md5.tmp") \
      && mv "$OUT/$run/$ck.md5.tmp" "$OUT/$run/$ck.md5" && log "$run e$ep handed off"
  done
}
HANDOVER=" t1b2_emamse_m90_h124_pool_k710_vitt t1g_guardonly_m90_h124_xclip_k710_vitt "   # user 12-04 "Yes, whoever is first"
take() {      # run: 0 if this site holds (or now takes) the arm
  local f=$C/$1 t k
  if ( set -C; echo "$SITE $(date +%F_%T)" > "$f" ) 2>/dev/null; then :
  elif [[ "$HANDOVER" == *" $1 "* ]] && head -1 "$f" | grep -q '^nots'; then
    # still queued on NOTS: ask the Mac controller (it cancels the job only while PENDING, checks squeue, then
    # writes this site's claim; a RUNNING job keeps the arm: <run>.denied)
    ( set -C; echo "$SITE $(date +%F_%T)" > "$f.want" ) 2>/dev/null || head -1 "$f.want" | grep -q "^$SITE" || return 1
    log "$1: queued on NOTS ($(head -1 "$f")): hand-over requested"
    for k in $(seq 72); do
      head -1 "$f" | grep -q "^$SITE" && { rm -f "$f.want"; log "$1: handed over to $SITE ($(head -1 "$f"))"; return 0; }
      [ -f "$f.denied" ] && { rm -f "$f.want"; log "$1: kept by NOTS ($(head -1 "$f.denied"))"; return 1; }
      sleep 30
    done
    rm -f "$f.want"; log "$1: no hand-over in 36 min, skipped"; return 1
  elif head -1 "$f" 2>/dev/null | grep -q '^hold'; then
    t=$f.taking.$SITE.$$
    mv "$f" "$t" 2>/dev/null && ( set -C; echo "$SITE $(date +%F_%T) (was: $(head -1 "$t"))" > "$f" ) 2>/dev/null || { rm -f "$t"; return 1; }
    rm -f "$t"
  else
    head -1 "$f" | grep -q "^$SITE" && ! head -1 "$f" | grep -q FAILED; return
  fi
  sleep 30; head -1 "$f" | grep -q "^$SITE" && return 0
  log "$1: claim lost to $(head -1 "$f")"; return 1
}
fail() {      # run reason: mark the claim and stop
  echo "$SITE FAILED $2 $(date +%F_%T)" > "$C/$1"; log "$1: $2; this runner stops"; exit 1
}

cd "$SNAP"
python3 scripts/tamara/tier1_arms.py --world $WORLD --json > "$R/arms_world$WORLD.json"
order=$(FIRST="${FIRST:-}" python3 -c "
import json, os; a = json.load(open('$R/arms_world$WORLD.json'))
first = [i for n in os.environ['FIRST'].split() for i in range(len(a)) if a[i]['name'] == n]
print(' '.join(str(i) for i in first + [i for i in reversed(range(len(a))) if a[i]['cost'] <= $MAXCOST and i not in first]))")
log "arm order: $(for i in $order; do python3 -c "import json;print(json.load(open('$R/arms_world$WORLD.json'))[$i]['name'][:5])"; done | tr '\n' ' ')"
for i in $order; do
  spec=$(python3 -c "
import json; a = json.load(open('$R/arms_world$WORLD.json'))[$i]
print(a['name'], a['arm'], a['seed'], int(a['calibrate']), a['gamma'] if a['gamma'] is not None else '-', ' '.join(a['set']))")
  read -r run arm seed cal gamma sets <<< "$spec"
  p=$(pgrep -f "train_nlp.py .*--out $R/$run( |$)" | head -1)
  ck=$R/$run/checkpoint_epoch$(printf %03d $STOP).pt
  [ -f "$ck" ] && [ -z "$p" ] && { handoff "$run"; continue; }
  take "$run" || continue
  if [ -n "$p" ]; then
    log "$run: trainer of the previous runner still running (pid $p): waiting for it"
    while kill -0 $p 2>/dev/null; do handoff "$run"; sleep 300; done
    sleep 60; handoff "$run"
    [ -f "$ck" ] && { log "$run: e$STOP reached"; continue; }
    log "$run: previous trainer ended before e$STOP; resuming"
  fi
  log "arm $run ($arm, seed $seed, world $WORLD): $sets"
  BASE="python -W ignore -m torch.distributed.run --standalone --master-port $PORT --nproc_per_node=$WORLD scripts/natural/train_nlp.py \
    --size vit_tiny --arm $arm --data $DATA --workers 10 --batch 256 --seed $seed --no-wandb"
  mkdir -p "$R/$run"
  if [ "$cal" = 1 ] && [ ! -f "$R/$run/calibration/calibration.json" ]; then
    rm -rf "$R/$run/calibration"
    $BASE --out "$R/$run/calibration" --calibrate-steps 200 --calibrate-scale 0.1 --set $sets > "$R/$run/calibration.log" 2>&1
    [ -f "$R/$run/calibration/calibration.json" ] || fail "$run" "calibration ($(grep -m1 -o 'RuntimeError.\{0,80\}' "$R/$run/calibration.log"))"
    log "$run calibrated (not compiled): $(python3 -c "import json;d=json.load(open('$R/$run/calibration/calibration.json'));print({k:d[k] for k in d if k in ('gamma','gamma_frame','straight_weight')})")"
  fi
  G="--gamma-file $R/$run/calibration/calibration.json"; [ "$cal" = 1 ] || G="--gamma $gamma"
  rm -f "$R/$run/stop_requested"        # a leftover of a rung stop must not stop a resume
  $BASE --compile --out "$R/$run" --stop-epoch $STOP $G --set $sets >> "$R/$run/train.log" 2>&1 &
  t=$!
  while kill -0 $t 2>/dev/null; do handoff "$run"; sleep 300; done
  wait $t; rc=$?
  handoff "$run"
  log "$run trainer exited $rc: $(ls "$R/$run" | grep -E 'stopped_epoch|training_finished' | tr '\n' ' ')"
  [ -f "$ck" ] || fail "$run" "trainer rc $rc before e$STOP"
done
log "tier-1 arms on $SITE finished"
