#!/usr/bin/env bash
# Whole-video SSv2 probes, protocol whole_video_v2 (scripts/natural/probe_wholevideo.py: separate clipping
# of the attentive and linear parts, lr grid up to 1e-2), of the ViT-T checkpoints on Tamara's 8 A40s, one
# after the other, from a code snapshot taken by the caller (SNAP). Finished results are skipped.
#   tmux new -d -s wv2_tamara "SNAP=/scratch/CLUSTER_USER/snapshots/wv2 bash /scratch/CLUSTER_USER/snapshots/wv2/scripts/vft/wv2_tamara.sh \
#       >> ~/mixbuild_logs/wv2_tamara.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs
: "${SNAP:?}"
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
cd "$SNAP"
probe() {   # run family frames checkpoint
  local run=$1 fam=$2 fr=$3 ck=$4
  local out=$R/$run/evals tag=wv2_ssv2$([ "$fr" != 8 ] && echo "_${fr}f")
  [ -f "$out/$tag.json" ] && { echo "$(date +'%F %T') skip $run (done)"; return; }
  [ -f "$ck" ] || { echo "$(date +'%F %T') missing $ck: skip $run"; return; }
  echo "$(date +'%F %T') start $run ($fam, $fr frames)"
  "$E/bin/python" -W ignore -m torch.distributed.run --standalone --nproc_per_node=8 scripts/natural/probe_wholevideo.py \
    --dataset ssv2 --family "$fam" --checkpoint "$ck" --out "$out" --run "$run" --frames "$fr" --workers 12 \
    > "$L/wv2_${run}_ssv2.log" 2>&1
  echo "$(date +'%F %T') $run exited $?: $(tail -1 "$L/wv2_${run}_ssv2.log" | cut -c1-200)"
}
ours() { probe "$1" nlp 8 "$R/$1/checkpoint_epoch240.pt"; }
for r in vftN vftS vftM nlpBm0 nlpBm1 nlpBm nlpQm nlpQfm nlpB; do ours ${r}_k710_vitt; done
# LeVJEPA K710 ViT-T baseline, training (student) weights as in v1 (RANGE run levjepa_k710_vitt_raw).
EVAL_WEIGHTS=raw probe levjepa_k710_vitt_raw levjepa 8 \
  $R/levjepa_k710_vitt/spt/runs/20260925/182451/22f594688131/checkpoints/epoch-0239.ckpt
echo "$(date +'%F %T') wv2 tamara queue finished"
