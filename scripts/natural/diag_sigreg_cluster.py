"""Read-only check (2026-12-02): does the pooled SIGReg guard's finite-sample statistic rise because its rows
are clustered by clip, so that making a clip's rows less alike (e.g. frame-to-frame jitter) lowers it?

Rows as in training (nlp.Student.guard_terms, guard_rows=pooled): the student's encoder outputs at the visible
sites of a 90% tube-masked clip (the masked view of diag_curvature.py: same 512 K400 val clips, same mask seed),
frames guard_first..15 (2..15 for h1-2-4 runs), 20 visible sites per frame. Per rank, training draws
coding_sample = 4096 rows from the 32 clips on that rank and computes nlp.sigreg (x n). One rank's value is
reproduced here (n = 4096, world 1); in training the ECF is averaged over 8 ranks and n is 32768, which keeps
the variance part n Var(ECF) and multiplies the bias part n ||E ECF - phi||^2 by 8.
Pools, each 4096 rows sampled without replacement, many draws, each averaged over direction seeds:
  clips32       rows of 32 random clips (14 frames x 20 sites each), as one training rank sees them
  frames_split  rows of 448 (clip, frame) pairs from 448 different clips (the same 32 x 14 frame count; the
                temporal clustering within a clip is gone, the 20 sites of one frame still share a frame)
  all512        rows from all 512 clips (about 8 rows per clip)
  gaussian      iid N(0, I) rows (the finite-sample floor)
clips32 - frames_split is what temporal within-clip similarity adds to the statistic; frames_split - all512 is
what the within-frame (spatial) similarity adds; all512 - gaussian is mostly the non-Gaussian marginal.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nlp  # noqa: E402
from eval_checkpoint import LOADERS  # noqa: E402
from diag_invariance import Clips, W  # noqa: E402
from diag_curvature import MASK, T, extract  # noqa: E402

N = 4096


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', default='/scratch/CLUSTER_USER/datasets/k400_wv/val.lance')
    p.add_argument('--videos', type=int, default=512)
    p.add_argument('--draws', type=int, default=32)
    p.add_argument('--seeds', type=int, default=4, help='direction seeds per draw')
    p.add_argument('--guard-first', type=int, default=2)
    p.add_argument('--mem-gb', type=float, default=4.0)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('models', nargs='+', help='name=nlp:checkpoint')
    a = p.parse_args()
    dev = torch.device('cuda')
    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    nlp.enable_flex_attention()
    eps = json.loads(Path(a.store + '.episodes.json').read_text())
    ok = [e for e in eps if e['n'] >= W]
    sel = sorted(np.random.default_rng(0).choice(len(ok), a.videos, replace=False).tolist())
    vids = [ok[i] for i in sel]
    dl = torch.utils.data.DataLoader(Clips(a.store, [(e['row'], e['n']) for e in vids]), batch_size=16, num_workers=8)
    frames = torch.cat(list(dl))[:, :T].contiguous()
    b = len(frames)
    vis = nlp.tube_block_masks(b, MASK['ratio'], MASK['scale'], MASK['aspect'], np.random.default_rng(MASK['seed']))
    sg = lambda z, s: float(nlp.sigreg(z, s))   # noqa: E731  (x n, world 1: one rank's value)

    res = dict(n=N, draws=a.draws, seeds=a.seeds, guard_first=a.guard_first, models={})
    for spec in a.models:
        name, rest = spec.split('=', 1)
        fam, ck = rest.split(':')[:2]
        os.environ['EVAL_WEIGHTS'] = 'student'
        enc, info = LOADERS[fam](ck)
        enc = enc.to(dev)
        t0 = time.time()
        f = extract(enc, frames, vis, 8)[:, a.guard_first:].to(dev).float()   # B, F, 20, D
        nb, nf, ns, d = f.shape
        g = torch.Generator().manual_seed(3)
        vals = {k: [] for k in ('clips32', 'frames_split', 'all512')}
        for i in range(a.draws):
            seeds = [10_000 * i + j for j in range(a.seeds)]
            c = torch.randperm(nb, generator=g)[:32]
            pool = {'clips32': f[c].reshape(-1, d)}
            cc = torch.randperm(nb, generator=g)[:32 * nf].reshape(32, nf)     # 448 distinct clips
            pool['frames_split'] = f[cc, torch.arange(nf)[None, :].expand(32, -1)].reshape(-1, d)
            pool['all512'] = f.reshape(-1, d)
            for k, x in pool.items():
                pick = torch.randperm(len(x), generator=g)[:N].to(dev)
                vals[k].append(float(np.mean([sg(x[pick], s) for s in seeds])))
        gg = torch.Generator(device=dev).manual_seed(5)
        gauss = [float(np.mean([sg(torch.randn(N, d, device=dev, generator=gg), 10_000 * i + j) for j in range(a.seeds)]))
                 for i in range(a.draws)]
        out = {k: dict(mean=float(np.mean(v)), sem=float(np.std(v) / np.sqrt(len(v)))) for k, v in vals.items()}
        out['gaussian'] = dict(mean=float(np.mean(gauss)), sem=float(np.std(gauss) / np.sqrt(len(gauss))))
        out['info'] = info
        out['rms'] = float(f.square().mean().sqrt())
        out['seconds'] = time.time() - t0
        res['models'][name] = out
        print(name, json.dumps(out), flush=True)
        del enc, f
        torch.cuda.empty_cache()
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
