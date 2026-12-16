#!/usr/bin/env bash
# Tamara queue after run A's training (2026-12-03; replaces queue_sigreg_redo2.sh): run A's probes, the probe
# trust study (user approved 2026-12-03, old probe protocol and lr grids, only a probe seed option added), run B's
# probes. Probes run from snapshots/wv2t (wv2s plus the --seed / --probe-seeds options, defaults unchanged).
# Two tracks once run A [emamse_m90_h124_sigregrf_k710_vitt] has finished training (the old queue, tmux
# sigreg_redo, is stopped then; it only sleeps in its Tok-CE wait by that time):
#   8 GPUs, one after the other: run A SSv2 whole-video v2 (+ fast e240 on GPU 0); trust D: run 1 SSv2 v2 at
#     e060, e120, e180; trust E: run 1 e240 SSv2 v2 with probe seed 1; run B SSv2 v2 (+ fast e240 on GPU 0);
#     (run A K400 v2: deferred 2026-12-03). Run B's probes jump ahead of D/E as soon as its hand-off has arrived (the running
#     probe finishes first).
#   GPU 1, niced, the fast cached probes of the study, K400 and SSv2 only (eval_checkpoint.py --datasets):
#     run 2 e060, run 3 e060 (from Fuwen through ~/xfer), EMA-Bins e060 SSv2, run 1 e120 and e180, run 1 e240
#     refit with probe seeds 0-3 on one extraction (seed 0 = the protocol, a check that extraction repeats),
#     run B e060 as soon as it has arrived.
#   GPUs 2, 3, 4 (study extension approved 2026-12-03, the 15/30/45 ladder): fast probes, K400 and SSv2, at e015
#     (GPU 2), e030 (GPU 3) and e045 (GPU 4) for run 1, run 2, EMA-Bins, run A, run 3 and run B (run 3's and run
#     B's early checkpoints come from Fuwen through ~/xfer, md5 checked).
# Fast probes fit the union of the old and the wide lr grid on one extraction (--wide-grid, decided 2026-12-03):
# scores/details are exactly the old-grid result, scores_wide/details_wide the wide-grid picks.
# Study outputs go to <run>/evals_trust/ (whole-video: evals_trust/<tag>/wv2_ssv2.json), never to evals/; no W&B.
#   tmux new -d -s sigreg_trust "bash /scratch/CLUSTER_USER/snapshots/queue_sigreg_redo/queue_trust.sh >> ~/mixbuild_logs/sigreg_redo.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs SN=/scratch/CLUSTER_USER/snapshots
PROBE=$SN/wv2s TRUST=$SN/wv2t
STORE=/scratch/CLUSTER_USER/datasets/k400_wv
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
log() { echo "$(date +'%F %T') trust $*"; }

RA=emamse_m90_h124_sigregrf_k710_vitt RB=emamse_m90_h1248_sigreg_k710_vitt
R1=emamse_m90_h124_sigreg_k710_vitt R2=emamse_m90_h8_sigreg_k710_vitt R3=emamse_m90_shift16_sigreg_k710_vitt
Q=nlpQm_k710_vitt

fast240() {   # run: protocol fast probes of the e240 student into evals/, GPU 0, niced
  local run=$1
  [ -f "$R/$run/evals/e240_full_student.json" ] && { log "skip fast e240 $run (done)"; return; }
  log "fast e240 $run"
  (cd "$PROBE" && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 nice -n 19 python scripts/natural/eval_checkpoint.py --family nlp \
    --checkpoint "$R/$run/checkpoint_epoch240.pt" --out "$R/$run/evals" --run "$run" --epoch 240 --batch 128 --workers 8 \
    > "$L/eval_${run}_e240.log" 2>&1)
  log "fast e240 $run exited $?"
}

wv2() {   # run dataset checkpoint outdir [extra args]: whole-video v2, 8 GPUs
  local run=$1 ds=$2 ck=$3 out=$4; shift 4
  [ -f "$out/wv2_$ds.json" ] && { log "skip wv2 $ds $out (done)"; return; }
  log "wv2 $ds $run -> $out $*"
  local lg="$L/wv2_${run}_$ds$(echo "$out" | sed -n 's#.*/evals_trust/#_trust_#p' | tr / _).log"
  (cd "$TRUST" && python -W ignore -m torch.distributed.run --standalone --master-port 29530 --nproc_per_node=8 \
    scripts/natural/probe_wholevideo.py --dataset "$ds" --family nlp --checkpoint "$ck" --out "$out" \
    --run "$run" --frames 8 --workers 12 "$@" > "$lg" 2>&1)
  log "wv2 $ds $run -> $out exited $?: $(tail -1 "$lg" | cut -c1-200)"
}

ftrust() {   # run epoch datasets...: study fast probes into evals_trust/, GPU 1, niced
  local run=$1 ep=$2; shift 2
  local ck="$R/$run/checkpoint_epoch$(printf %03d $ep).pt" tag="e$(printf %03d $ep)_full_student_$(echo "$@" | tr ' ' -)"
  [ -f "$R/$run/evals_trust/$tag.json" ] && { log "skip fast trust $run $tag (done)"; return; }
  log "fast trust $run $tag"
  (cd "$TRUST" && CUDA_VISIBLE_DEVICES=${FT_GPU:-1} OMP_NUM_THREADS=4 nice -n 19 python scripts/natural/eval_checkpoint.py --family nlp \
    --checkpoint "$ck" --out "$R/$run/evals_trust" --run "$run" --epoch $ep --batch 128 --workers 8 --no-wandb \
    --wide-grid --datasets "$@" > "$L/trust_${run}_$tag.log" 2>&1)
  log "fast trust $run $tag exited $?"
}

arrived() {   # run [epoch]: copy a checkpoint handed off in ~/xfer/<run>/ (md5 checked); true once here
  local run=$1 ep=${2:-240} X=$HOME/xfer/$1
  local f=checkpoint_epoch$(printf %03d $ep).pt
  if [ "$ep" = 240 ]; then
    [ -f "$R/$run/training_finished.json" ] && return 0
    [ -f "$X/training_finished.json" ] || return 1
  else
    [ -f "$R/$run/$f" ] && return 0
    [ -f "$X/$f.md5" ] || return 1
  fi
  mkdir -p "$R/$run"
  cp -a "$X/$f" "$X/config.json" "$R/$run/" \
    && { [ ! -e "$X/calibration" ] || cp -a "$X/calibration" "$R/$run/"; } \
    && { [ ! -e "$X/code" ] || cp -a "$X/code" "$R/$run/"; } \
    && (cd "$R/$run" && md5sum -c --quiet "$X/$f.md5") || { log "$run $f copy failed or md5 mismatch"; rm -f "$R/$run/$f"; return 1; }
  [ "$ep" = 240 ] && cp -a "$X/training_finished.json" "$R/$run/"
  log "$run $f arrived (md5 ok)"; return 0
}

runB() {   # run B's SSv2 whole-video v2 + fast e240, once
  [ -f "$R/$RB/evals/wv2_ssv2.json" ] && [ -f "$R/$RB/evals/e240_full_student.json" ] && return
  fast240 $RB & local f=$!
  wv2 $RB ssv2 "$R/$RB/checkpoint_epoch240.pt" "$R/$RB/evals"
  wait $f
}
b_first() { arrived $RB && runB; true; }

until [ -f "$R/$RA/training_finished.json" ]; do sleep 60; done
log "run A training finished"
for i in $(seq 30); do pgrep -f "scripts/natural/train_nlp.py" >/dev/null || break; sleep 20; done
if tmux has-session -t sigreg_redo 2>/dev/null; then
  if pgrep -f "scripts/natural/(probe_wholevideo|eval_checkpoint|train_nlp).py" >/dev/null; then
    log "a probe or trainer is still running: old queue left alone, this queue stops"; exit 1
  fi
  tmux kill-session -t sigreg_redo && log "old queue (tmux sigreg_redo) stopped"
fi

(   # fast track, GPU 1 (first run 1 e060: its narrow-grid picks must equal evals/e060_full_student.json)
  ftrust $R1 60 k400 ssv2
  ftrust $R2 60 k400 ssv2
  arrived $R3 60 && ftrust $R3 60 k400 ssv2
  ftrust $Q 60 ssv2
  ftrust $R1 120 k400 ssv2
  ftrust $R1 180 k400 ssv2
  tag=e240_full_student_k400-ssv2_seeds0-1-2-3
  if [ ! -f "$R/$R1/evals_trust/$tag.json" ]; then
    log "fast trust $R1 $tag"
    (cd "$TRUST" && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 nice -n 19 python scripts/natural/eval_checkpoint.py --family nlp \
      --checkpoint "$R/$R1/checkpoint_epoch240.pt" --out "$R/$R1/evals_trust" --run "$R1" --epoch 240 --batch 128 --workers 8 \
      --no-wandb --wide-grid --datasets k400 ssv2 --probe-seeds 0 1 2 3 > "$L/trust_${R1}_$tag.log" 2>&1)
    log "fast trust $R1 $tag exited $?"
  fi
  [ -f "$R/$R3/checkpoint_epoch060.pt" ] || { until arrived $R3 60; do sleep 600; done; ftrust $R3 60 k400 ssv2; }
  until arrived $RB 60; do sleep 600; done
  ftrust $RB 60 k400 ssv2
  log "fast track finished"
) &
ft=$!
ladder() {   # gpu epoch: the early-checkpoint fast probes of the six runs on one GPU
  local g=$1 ep=$2
  FT_GPU=$g ftrust $R1 $ep k400 ssv2
  FT_GPU=$g ftrust $R2 $ep k400 ssv2
  FT_GPU=$g ftrust $Q $ep k400 ssv2
  FT_GPU=$g ftrust $RA $ep k400 ssv2
  until arrived $R3 $ep; do sleep 600; done; FT_GPU=$g ftrust $R3 $ep k400 ssv2
  until arrived $RB $ep; do sleep 600; done; FT_GPU=$g ftrust $RB $ep k400 ssv2
  log "ladder e$ep finished"
}
ladder 2 15 & l15=$!
ladder 3 30 & l30=$!
ladder 4 45 & l45=$!

fast240 $RA & f=$!
wv2 $RA ssv2 "$R/$RA/checkpoint_epoch240.pt" "$R/$RA/evals"
wait $f
for ep in 60 120 180; do
  b_first
  wv2 $R1 ssv2 "$R/$R1/checkpoint_epoch$(printf %03d $ep).pt" "$R/$R1/evals_trust/wv2_e$(printf %03d $ep)" --no-wandb
done
b_first
wv2 $R1 ssv2 "$R/$R1/checkpoint_epoch240.pt" "$R/$R1/evals_trust/wv2_e240_seed1" --seed 1 --no-wandb
until arrived $RB; do sleep 600; done
runB
# run A's K400 whole-video v2 probe: deferred, not cancelled (user 2026-12-03 "Yes, defer it", so Tamara can train
# tier-1 arms once this queue has finished); run it later with:
#   wv2 $RA k400 "$R/$RA/checkpoint_epoch240.pt" "$R/$RA/evals" --store "$STORE"
log "run A K400 whole-video probe deferred (not run by this queue)"
wait $ft $l15 $l30 $l45
log "trust queue finished"
