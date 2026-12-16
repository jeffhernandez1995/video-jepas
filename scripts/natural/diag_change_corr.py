"""Read-only check for the change gate (2026-12-03): how much of the teacher-feature change ranking is pixel
motion? Same 512 K400 val clips as diag_invariance.py (frames 1-15 of the 16-frame clip, centre crop).

Per token (site, frame t) and horizon h: feature change ||z[t+h] - z[t]||^2 on the unit-norm teacher features
(EVAL_WEIGHTS=teacher of the checkpoint, the full clip, as in training) and pixel change, the mean absolute
difference of the two frames' 16x16 input patches (ImageNet-normalized). Reported: Spearman rank correlation
per clip (mean, quartiles) and pooled, and the overlap of the two top-10% sets per clip (the gate's keep set;
chance = 0.10).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nlp  # noqa: E402
from eval_checkpoint import LOADERS  # noqa: E402
from diag_invariance import Clips, W  # noqa: E402

T, S = 16, 196


def rankdata(x):
    """Ranks along the last dim (ties broken by order)."""
    r = torch.empty_like(x)
    r.scatter_(-1, x.argsort(-1), torch.arange(x.shape[-1], dtype=x.dtype, device=x.device).expand_as(x))
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(-1, keepdim=True), rb - rb.mean(-1, keepdim=True)
    return (ra * rb).sum(-1) / (ra.norm(dim=-1) * rb.norm(dim=-1))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', default='/scratch/CLUSTER_USER/datasets/k400_wv/val.lance')
    p.add_argument('--videos', type=int, default=512)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--weights', default='teacher')
    p.add_argument('--mem-gb', type=float, default=4.0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    nlp.enable_flex_attention()
    eps = json.loads(Path(a.store + '.episodes.json').read_text())
    ok = [e for e in eps if e['n'] >= W]
    sel = sorted(np.random.default_rng(0).choice(len(ok), a.videos, replace=False).tolist())
    vids = [ok[i] for i in sel]
    dl = torch.utils.data.DataLoader(Clips(a.store, [(e['row'], e['n']) for e in vids]), batch_size=16, num_workers=8)
    frames = torch.cat(list(dl))[:, :T].contiguous()
    os.environ['EVAL_WEIGHTS'] = a.weights
    enc, info = LOADERS['nlp'](a.checkpoint)
    enc = enc.to(dev)
    res = dict(info=info, videos=len(frames), horizons={})
    acc = {h: dict(rho=[], top_overlap=[], feat=[], pix=[]) for h in (1, 2, 4)}
    for i in range(0, len(frames), 8):
        x = nlp.normalize_video(frames[i:i + 8].to(dev).permute(0, 1, 4, 2, 3))      # B, 3, T, H, W
        z = nlp.teacher_features(enc, x)                                            # B, T, S, D unit norm
        for h in (1, 2, 4):
            fc = (z[:, 1 + h:] - z[:, 1:T - h]).square().sum(-1).flatten(1)          # B, f*S
            d = (x[:, :, 1 + h:] - x[:, :, 1:T - h]).abs().mean(1)                   # B, f, H, W
            pc = F.avg_pool2d(d, 16).flatten(1)                                      # B, f*S
            acc[h]['rho'].append(spearman(fc, pc).cpu())
            k = max(1, round(0.1 * fc.shape[1]))
            tf = torch.zeros_like(fc, dtype=torch.bool).scatter_(1, fc.topk(k, 1).indices, True)
            tp = torch.zeros_like(pc, dtype=torch.bool).scatter_(1, pc.topk(k, 1).indices, True)
            acc[h]['top_overlap'].append(((tf & tp).sum(1).float() / k).cpu())
            acc[h]['feat'].append(fc.flatten().cpu()); acc[h]['pix'].append(pc.flatten().cpu())
    for h, v in acc.items():
        rho = torch.cat(v['rho']); ov = torch.cat(v['top_overlap'])
        f, pp = torch.cat(v['feat']), torch.cat(v['pix'])
        g = torch.Generator().manual_seed(0); pick = torch.randperm(len(f), generator=g)[:500000]
        res['horizons'][h] = dict(spearman_per_clip_mean=float(rho.mean()), spearman_per_clip_q=[float(q) for q in rho.quantile(torch.tensor([.25, .5, .75]))],
                                  spearman_pooled=float(spearman(f[pick][None], pp[pick][None])[0]),
                                  top10_overlap_mean=float(ov.mean()), chance=0.10)
        print(h, json.dumps(res['horizons'][h]), flush=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
