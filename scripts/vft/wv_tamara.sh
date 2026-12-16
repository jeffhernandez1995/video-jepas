#!/usr/bin/env bash
# Whole-video SSv2 probes (scripts/natural/probe_wholevideo.py, protocol whole_video_v1) of our
# checkpoints on Tamara's 8 A40s, one after the other, run from a code snapshot taken by the caller
# (SNAP). vftN and vftS go first; the rest waits for $SNAP/GO, created once the first 16-frame
# baseline on NOTS has been checked against its old number. Finished results are skipped.
#   tmux new -d -s wv_tamara "SNAP=/scratch/CLUSTER_USER/snapshots/wv1 bash /scratch/CLUSTER_USER/snapshots/wv1/scripts/vft/wv_tamara.sh \
#       >> ~/mixbuild_logs/wv_tamara.log 2>&1"
set -uo pipefail
E=/scratch/CLUSTER_USER/envs/video_next_prediction
R=/scratch/CLUSTER_USER/runs L=$HOME/mixbuild_logs
: "${SNAP:?}"
export LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PATH=$E/bin:$PATH WANDB_DIR=/scratch/CLUSTER_USER/wandb
cd "$SNAP"
probe() {   # run family frames checkpoint [python]
  local run=$1 fam=$2 fr=$3 ck=$4 py=${5:-$E/bin/python}
  local out=$R/$run/evals tag=wv_ssv2$([ "$fr" != 8 ] && echo "_${fr}f")
  [ -f "$out/$tag.json" ] && { echo "$(date +'%F %T') skip $run (done)"; return; }
  [ -f "$ck" ] || [ -d "$ck" ] || { echo "$(date +'%F %T') missing $ck: skip $run"; return; }
  echo "$(date +'%F %T') start $run ($fam, $fr frames)"
  "$py" -W ignore -m torch.distributed.run --standalone --nproc_per_node=8 scripts/natural/probe_wholevideo.py \
    --dataset ssv2 --family "$fam" --checkpoint "$ck" --out "$out" --run "$run" --frames "$fr" --workers 12 \
    > "$L/wv_${run}_ssv2.log" 2>&1
  echo "$(date +'%F %T') $run exited $?: $(tail -1 "$L/wv_${run}_ssv2.log" | cut -c1-200)"
}
ours() { probe "$1" nlp 8 "$R/$1/checkpoint_epoch240.pt"; }
ours vftN_k710_vitt
ours vftS_k710_vitt
until [ -f "$SNAP/GO" ]; do sleep 300; done
echo "$(date +'%F %T') GO found"
ours vftM_k710_vitt
ours nlpBm0_k710_vitt
ours nlpBm1_k710_vitt
ours nlpBm_k710_vitt
ours nlpBm_mix3_vitl_sigreg
ours nlpQm_k710_vitt
ours nlpQfm_k710_vitt
ours nlpB_k710_vitt
HF_HUB_OFFLINE=1 probe ref_videoflextok videoflextok 9 /scratch/CLUSTER_USER/models/videoflextok/videoflextok_d18_d18_k600 \
  /scratch/CLUSTER_USER/envs/videoflextok/bin/python
echo "$(date +'%F %T') wv tamara queue finished"
