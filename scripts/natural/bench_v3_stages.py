"""Where the v3 GPU input pipeline spends its time (dev, 2026-12-04): per stage (decode, crop + resize,
RandAugment by op, clip assembly) for the training view, K400 from the frame store and SSv2 raw, on one
GPU, n videos per batch as in a rank's batch. Times with torch.cuda.synchronize around every stage, so they
include launch overhead. Optional --batched: the same with gpu_video_aug.gpu_batch(..., batched=True)
end to end (no stage split; gpu_batch is batched since 12-04, the stages use the per-video functions).
  python bench_v3_stages.py [--n 64] [--batches 2] [--batched]
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_video_aug as ga  # noqa: E402
import probe_wholevideo as pw  # noqa: E402


def items_for(ds, n, store, seed):
    cfg = pw.DATA[ds]
    its = cfg['train']()
    pick = [its[i] for i in np.random.default_rng(seed).choice(len(its), n, replace=False)]
    rd = pw.FrameStore(store / 'train.lance') if ds == 'k400' else pw.decode_clips
    tr = pw.WholeVideoTrainV3(pick, cfg['clips'], 8, cfg['step'], rd)
    return [tr[i] for i in range(n)]


def staged(items, dev='cuda'):
    t = collections.defaultdict(float)

    def tick(name, t0):
        torch.cuda.synchronize(); t[name] += time.perf_counter() - t0; return time.perf_counter()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    blobs = [b for it in items if it['kind'] == 'jpeg' for b in it['data']]
    dec = iter(ga.decode(blobs, dev)) if blobs else None
    t0 = tick('decode', t0)
    us = []
    for it in items:
        us.append(torch.stack([next(dec) for _ in it['data']]) if it['kind'] == 'jpeg' else ga.frames_tensor(it['data'], dev))
    t0 = tick('stack_or_upload', t0)
    vs = []
    for it, u in zip(items, us):
        top, left, h, w = it['crop']
        vs.append(ga._resize(u[..., top:top + h, left:left + w], 'bilinear'))
    t0 = tick('crop_resize', t0)
    n_ops = collections.Counter()
    for k in range(len(vs)):
        for name, args, resample in items[k]['plan']:
            vs[k] = ga.apply_op(vs[k], name, args, resample)
            n_ops[name] += 1
            t0 = tick('op:' + name, t0)
    xs = [ga.to_clips(v, it['idx']) for v, it in zip(vs, items)]
    torch.stack(xs)
    tick('to_clips_stack', t0)
    return t, n_ops, sum(len(u) for u in us)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--store', type=Path, default=Path('/scratch/CLUSTER_USER/datasets/k400_wv'))
    p.add_argument('--batched', action='store_true')
    a = p.parse_args()
    out = {}
    for ds in ('ssv2', 'k400'):
        tot, ops, frames, vids = collections.defaultdict(float), collections.Counter(), 0, 0
        staged(items_for(ds, 8, a.store, 99))                               # warm-up
        for b in range(a.batches):
            its = items_for(ds, a.n, a.store, b)
            t, n_ops, nf = staged(its)
            for k, v in t.items():
                tot[k] += v
            ops.update(n_ops); frames += nf; vids += len(its)
            if a.batched:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                ga.gpu_batch(its, True)
                torch.cuda.synchronize(); tot['batched_total'] += time.perf_counter() - t0
        r = {k: round(v / vids * 1000, 3) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}
        r['staged_total'] = round(sum(v for k, v in tot.items() if k != 'batched_total') / vids * 1000, 3)
        out[ds] = dict(ms_per_video=r, unique_frames_per_video=round(frames / vids, 1), op_counts=dict(ops))
        print(ds, json.dumps(out[ds]), flush=True)


if __name__ == '__main__':
    main()
