"""Why does the paper-protocol linear probe disagree with the fast probe's linear_mean for the VFT arms?

Both read the same input, the mean over all patch tokens. The paper head (probe_vjepa.py) fits Linear on
the RAW mean with AdamW lr 1e-3 (wd 0.01 on weights), batch 256, 20 epochs, cosine to 0, clip 1.0. The
fast probe (eval_checkpoint.py) STANDARDIZES the features and picks the LR on held-out train items.
Here both are fitted on the same cached, augmentation-free K400 features (scripts/natural/build_eval_caches.py,
full train / val), so only the head differs:
  raw       paper head on raw features, lr 1e-3
  raw_lr    paper head on raw features, best lr of {1e-4, 3e-4, 1e-3, 3e-3, 1e-2} (selected on val:
            an upper bound for the raw head, not a reportable number)
  std       paper head on standardized features (train mean / std), lr 1e-3
  ln        paper head on per-sample LayerNorm'd features (no parameters), lr 1e-3
plus feature statistics (scale, offset dominance, per-dimension spread).
  python linear_scale_check.py --runs nlpQm_k710_vitt vftN_k710_vitt --epoch 240
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'natural'))
from eval_checkpoint import LOADERS, extract  # noqa: E402

RUNS = Path('/scratch/CLUSTER_USER/runs')


def paper_linear(xtr, ytr, xva, yva, lr, classes=400, epochs=20, batch=256, wd=0.01, seed=0):
    torch.manual_seed(seed)
    head = nn.Linear(xtr.shape[1], classes).cuda()
    opt = torch.optim.AdamW([dict(params=[head.weight], weight_decay=wd), dict(params=[head.bias], weight_decay=0.)],
                            lr=lr, betas=(.9, .999))
    steps, step = epochs * (len(xtr) // batch), 0
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), device='cuda')
        for i in range(0, len(xtr) - batch + 1, batch):
            for g in opt.param_groups:
                g['lr'] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
            idx = perm[i:i + batch]
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); step += 1
    with torch.no_grad():
        return round(100 * float((head(xva).argmax(-1) == yva).float().mean()), 2)


def stats(x):
    mu, sd = x.mean(0), x.std(0)
    return dict(token_mean_norm=round(float(x.norm(dim=1).mean()), 3),
                offset_norm=round(float(mu.norm()), 3),                       # shared component of every clip
                spread_norm=round(float((x - mu).norm(dim=1).mean()), 3),     # what separates clips
                dim_std_min=round(float(sd.min()), 4), dim_std_median=round(float(sd.median()), 4),
                dim_std_max=round(float(sd.max()), 4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--epoch', type=int, default=240)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    out = {}
    for run in a.runs:
        enc, info = LOADERS['nlp'](str(RUNS / run / f'checkpoint_epoch{a.epoch:03d}.pt'))
        enc = enc.cuda()
        tr = extract(enc, 'k400_train_full', 128, a.workers); va = extract(enc, 'k400_val', 128, a.workers)
        del enc
        xtr, xva = tr['mean'].cuda(), va['mean'].cuda(); ytr, yva = tr['y'].cuda(), va['y'].cuda()
        mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
        ln = lambda x: F.layer_norm(x, (x.shape[1],))  # noqa: E731
        r = dict(stats=stats(xtr), raw=paper_linear(xtr, ytr, xva, yva, 1e-3),
                 raw_lr={lr: paper_linear(xtr, ytr, xva, yva, lr) for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)},
                 std=paper_linear((xtr - mu) / sd, ytr, (xva - mu) / sd, yva, 1e-3),
                 ln=paper_linear(ln(xtr), ytr, ln(xva), yva, 1e-3))
        out[run] = r
        print(run, json.dumps(r), flush=True)
    dest = RUNS / 'vft_linear_scale_check.json'
    dest.write_text(json.dumps(out, indent=1) + '\n')
    print('wrote', dest)


if __name__ == '__main__':
    main()
