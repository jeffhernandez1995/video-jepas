#!/usr/bin/env bash
# Tamara queue for the SIGReg redo (user approved 2026-12-02), after the K400 probe queue (tmux sigreg_k400,
# queue_sigreg_k400.sh; its last probe is LeVJEPA ViT-T raw, its Panda token steps find no snapshot and exit):
#   run A  emamse_m90_h124_sigregrf_k710_vitt: run 1 (emamse_m90_h124_sigreg_k710_vitt) with
#          guard_rows=residual+frame_mean, everything else identical (seed 0, guard_from default, CAL_SCALE 0.1;
#          calibrate_gamma sets gamma and gamma_frame on the same rows). checkpoint_epoch060 gets the fast
#          cached probes on GPU 0 (niced) as soon as it exists, while training goes on.
#   then   the Tok-CE [tokce_next_panda_k710_vitt] SSv2 whole-video v2 probe, from Fuwen's hand-off in ~/xfer/<run>/
#          (scripts/tamara/fuwen_tokce_handoff.sh; waited for up to 6 h after run A ends, else it moves to the end),
#          then run A's SSv2 whole-video v2 + fast e240 probes side by side, then run A's K400 whole-video v2;
#          then run B (emamse_m90_h1248_sigreg_k710_vitt, trained on Fuwen, scripts/tamara/fuwen_run_b.sh)
#          from its hand-off in ~/xfer/<runB>/: SSv2 whole-video v2 + fast e240 (Fuwen runs its K400 probe).
# Optional extra step before run A trains: if $Q/pre_train.sh exists when the K400 queue ends, it is sourced in a
# subshell (it may call wv2/fast). Write it with a temporary name and mv it into place.
#   tmux new -d -s sigreg_redo "bash /scratch/CLUSTER_USER/snapshots/queue_sigreg_redo/queue_sigreg_redo.sh >> ~/mixbuild_logs/sigreg_redo.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs SN=/scratch/CLUSTER_USER/snapshots
PROBE=${PROBE:-$SN/wv2s}
DATA=/scratch/CLUSTER_USER/datasets/mix256/k710_20pct/train_20pct.lance
STORE=${STORE:-/scratch/CLUSTER_USER/datasets/k400_wv}
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
Q=$SN/queue_sigreg_redo
log() { echo "$(date +'%F %T') $*"; }

train() {   # run "extra --set overrides"
  local run=$1 extra=$2
  [ -f "$R/$run/training_finished.json" ] && { log "skip training $run (done)"; return; }
  log "train $run ($extra)"
  CODE=$SN/$run DEVICES=0,1,2,3,4,5,6,7 PORT=29520 SET="guard=sigreg $extra" CAL_SCALE=0.1 \
    bash "$SN/$run/scripts/tamara/run_screen.sh" "$run" "$DATA" >> "$L/$run.log" 2>&1
  log "train $run exited $?"
}

fast() {   # run epoch: fast cached probes of the student at that epoch, on GPU 0, niced
  local run=$1 ep=$2
  [ -f "$R/$run/evals/e${ep}_full_student.json" ] && { log "skip fast e$ep $run (done)"; return; }
  log "fast e$ep $run"
  (cd "$PROBE" && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 nice -n 19 python scripts/natural/eval_checkpoint.py --family nlp \
    --checkpoint "$R/$run/checkpoint_epoch$(printf %03d $ep).pt" --out "$R/$run/evals" --run "$run" --epoch $ep \
    --batch 128 --workers 8 > "$L/eval_${run}_e$ep.log" 2>&1)
  log "fast e$ep $run exited $?"
}

wv2() {   # run dataset family checkpoint [extra args]
  local run=$1 ds=$2 fam=$3 ck=$4; shift 4
  [ -f "$R/$run/evals/wv2_$ds.json" ] && { log "skip wv2 $ds $run (done)"; return; }
  log "wv2 $ds $run"
  (cd "$PROBE" && python -W ignore -m torch.distributed.run --standalone --master-port 29530 --nproc_per_node=8 \
    scripts/natural/probe_wholevideo.py --dataset "$ds" --family "$fam" --checkpoint "$ck" --out "$R/$run/evals" \
    --run "$run" --frames 8 --workers 12 "$@" > "$L/wv2_${run}_$ds.log" 2>&1)
  log "wv2 $ds $run exited $?: $(tail -1 "$L/wv2_${run}_$ds.log" | cut -c1-200)"
}

after() {   # SSv2 whole-video probe and the fast e240 probes, side by side
  fast "$1" 240 & local f=$!
  wv2 "$1" ssv2 nlp "$R/$1/checkpoint_epoch240.pt"
  wait $f
}

RA=emamse_m90_h124_sigregrf_k710_vitt RB=emamse_m90_h1248_sigreg_k710_vitt
while tmux has-session -t sigreg_k400 2>/dev/null; do sleep 120; done
log "K400 probe queue ended"
if [ -f "$Q/pre_train.sh" ]; then
  log "pre_train.sh: $(head -c 300 "$Q/pre_train.sh" | grep -v '^#' | tr '\n' ' ' | cut -c1-200)"
  ( . "$Q/pre_train.sh" ); log "pre_train.sh exited $?"
fi

train $RA "guard_rows=residual+frame_mean" & tp=$!
while kill -0 $tp 2>/dev/null && [ ! -f "$R/$RA/checkpoint_epoch060.pt" ]; do sleep 120; done
[ -f "$R/$RA/checkpoint_epoch060.pt" ] && fast $RA 60
wait $tp
[ -f "$R/$RA/training_finished.json" ] || { log "$RA did not finish: queue stopped"; exit 1; }

TC=tokce_next_panda_k710_vitt
have_tc() {   # Tok-CE's e240 checkpoint is on Tamara (copying it from Fuwen's hand-off if it has arrived)
  [ -f "$R/$TC/training_finished.json" ] && return 0
  local X=$HOME/xfer/$TC
  [ -f "$X/training_finished.json" ] || return 1
  mkdir -p "$R/$TC"
  cp -a "$X/checkpoint_epoch240.pt" "$X/config.json" "$R/$TC/" && { [ ! -e "$X/code" ] || cp -a "$X/code" "$R/$TC/"; } \
    && (cd "$R/$TC" && md5sum -c --quiet "$X/checkpoint_epoch240.pt.md5") \
    && cp -a "$X/training_finished.json" "$R/$TC/" && { log "Tok-CE checkpoint arrived from Fuwen (md5 ok)"; return 0; }
  log "Tok-CE copy failed or md5 mismatch"; rm -f "$R/$TC/training_finished.json"; return 1
}
for i in $(seq 36); do have_tc && break; sleep 600; done
if have_tc; then wv2 $TC ssv2 nlp "$R/$TC/checkpoint_epoch240.pt"; else log "Tok-CE not here 6 h after run A: probed at the end"; fi
after $RA
wv2 $RA k400 nlp "$R/$RA/checkpoint_epoch240.pt" --store "$STORE"

X=$HOME/xfer/$RB
until [ -f "$R/$RB/training_finished.json" ]; do
  if [ -f "$X/training_finished.json" ]; then
    mkdir -p "$R/$RB"
    cp -a "$X/checkpoint_epoch240.pt" "$X/config.json" "$X/calibration" "$X/code" "$R/$RB/" \
      && (cd "$R/$RB" && md5sum -c --quiet "$X/checkpoint_epoch240.pt.md5") \
      && cp -a "$X/training_finished.json" "$R/$RB/" && log "run B checkpoint arrived from Fuwen (md5 ok)" \
      || { log "run B copy failed or md5 mismatch"; rm -f "$R/$RB/training_finished.json"; sleep 600; }
  else
    sleep 600
  fi
done
after $RB
until have_tc; do sleep 600; done
wv2 $TC ssv2 nlp "$R/$TC/checkpoint_epoch240.pt"   # skipped if done above
log "sigreg redo queue finished"
