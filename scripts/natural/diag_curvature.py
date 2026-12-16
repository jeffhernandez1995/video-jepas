"""Read-only path-straightness (temporal curvature) diagnostic for ViT-T checkpoints (2026-12-02).
No training, one GPU, small memory.

Question: are the latent paths over time straight? This measures the quantity behind a proposed straightening
term, cos(h^t - h^{t-1}, h^{t+1} - h^t), on existing checkpoints before any training run uses it.

Data: the same 512 K400 val clips as diag_invariance.py (frame store, 7.5 fps, videos with >= 32 stored
frames, seed 0, 32 middle frames, centre square at 224); the clip is frames 0-15 of that window, and every
statistic uses frames 1-15 (frame 0 is the block-causal burn-in). bf16 autocast as in training.
Views: (full) the unmasked clip, all 196 sites; (masked) the training view, a 90% multi-block tube mask
(nlp.tube_block_masks, the nlp defaults: block scale [0.15, 0.4], aspect [0.75, 1.5]; 20 visible sites, the
same in every frame) drawn with a fixed seed, encoded with nlp.encode_visible (the masked student's own
pass); the features are the encoder outputs at the visible sites. Raw pixels: each 16x16x3 patch of the
ImageNet-normalized input (the model input), flattened to 768 numbers; masked = the same visible sites.

Paths: per site, h[b, l, t] over t; frame mean, mean over sites then the path over t. For stride k
(1, 2, 4) and steps v_j = h[j+k] - h[j]:
  cos / angle  cos(v_j, v_{j+k}) and its angle in degrees, over all pairs inside frames 1-15 (13, 11, 7 pairs
               per path for k = 1, 2, 4); pairs with a step norm <= 1e-4 x rms ||h|| are left out and counted.
  step         mean ||v_j|| / rms ||h|| (rms over all rows of that path type and centering).
  cos_h        cos(h[j+k], h[j]).
  extrap       sum ||h[j+2k] - (2 h[j+k] - h[j])||^2 / sum ||h[j+2k] - h[j+k]||^2 (linear extrapolation vs
               copy-last; below 1 means extrapolation wins), and the fraction of steps where it wins.
               With equal step norms the per-step ratio is 2 (1 - cos), so it is below 1 iff cos > 0.5.
Variants: centering raw or clock (subtract, at each frame t, the mean over clips and sites of frame t; a
shared time-index direction then drops out); order time or shuffled (frames 1-15 permuted within each clip
with a fixed seed, after centering: the no-temporal-structure floor). Gaussian floor: iid N(0, I) rows of
shape [512 clips, 16 sites, 15 frames, D] (expected cos -0.5, step sqrt 2, extrap 3).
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
from diag_invariance import Clips, W  # noqa: E402  (same clip loader and window)

T, S, P16 = 16, 196, 16
STRIDES = (1, 2, 4)
EPS_REL = 1e-4
MASK = dict(ratio=0.9, scale=(0.15, 0.4), aspect=(0.75, 1.5), seed=20261202)


def pixel_patches(x):
    """uint8 [B, T, H, W, 3] -> normalized patches [B, T, S, 768] (c, ph, pw order) on the GPU."""
    v = nlp.normalize_video(x.cuda(non_blocking=True).permute(0, 1, 4, 2, 3))   # B, 3, T, H, W
    b, c, t, h, w = v.shape
    g = h // P16
    return v.reshape(b, c, t, g, P16, g, P16).permute(0, 2, 3, 5, 1, 4, 6).reshape(b, t, g * g, c * P16 * P16)


@torch.no_grad()
def extract(enc, frames, vis, chunk):
    """Features [B, T, L, D] fp16 CPU; vis (B, k) visible sites for the masked view, or None (all sites)."""
    out = []
    for i in range(0, len(frames), chunk):
        x = frames[i:i + chunk]
        if enc is None:
            f = pixel_patches(x)
            if vis is not None:
                vv = vis[i:i + chunk].cuda()
                f = torch.gather(f, 2, vv[:, None, :, None].expand(-1, T, -1, f.shape[-1]))
        else:
            v = nlp.normalize_video(x.cuda(non_blocking=True).permute(0, 1, 4, 2, 3))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if vis is None:
                    tok = enc(v)
                    pre = tok.shape[1] - T * S
                    assert pre in (0, 1), tok.shape
                    f = tok[:, pre:].float().reshape(len(v), T, S, -1)
                else:
                    tok, _ = nlp.encode_visible(enc, v, vis[i:i + chunk].cuda())
                    f = tok[:, 1:].float().reshape(len(v), T, vis.shape[1], -1)
        out.append(f.half().cpu())
    return torch.cat(out)


def new_acc():
    return {k: 0.0 for k in ('cos', 'angle', 'n_pairs', 'n_pairs_all', 'step', 'n_steps', 'near_zero_steps',
                             'cos_h', 'extrap', 'persist', 'extrap_wins')}


def accumulate(A, P, k, thr):
    """P [c, t, l, d] float on the GPU (paths over dim 1)."""
    t = P.shape[1]
    a = P[:, k:t - k] - P[:, :t - 2 * k]
    w = P[:, 2 * k:] - P[:, k:t - k]
    na, nw = a.norm(dim=-1), w.norm(dim=-1)
    ok = (na > thr) & (nw > thr)
    c = (a * w).sum(-1) / (na * nw).clamp_min(thr * thr)
    A['cos'] += float(c[ok].sum())
    A['angle'] += float(torch.rad2deg(torch.acos(c[ok].clamp(-1, 1))).sum())
    A['n_pairs'] += int(ok.sum())
    A['n_pairs_all'] += ok.numel()
    nv = (P[:, k:] - P[:, :-k]).norm(dim=-1)
    A['step'] += float(nv.sum())
    A['n_steps'] += nv.numel()
    A['near_zero_steps'] += int((nv <= thr).sum())
    hn = P.norm(dim=-1)
    A['cos_h'] += float(((P[:, k:] * P[:, :-k]).sum(-1) / (hn[:, k:] * hn[:, :-k]).clamp_min(thr * thr)).sum())
    e = (w - a).square().sum(-1)
    p = nw.square()
    A['extrap'] += float(e.sum())
    A['persist'] += float(p.sum())
    A['extrap_wins'] += int((e < p).sum())


def finish(A, rms):
    return dict(cos=A['cos'] / max(A['n_pairs'], 1), angle_deg=A['angle'] / max(A['n_pairs'], 1),
                step_over_rms=A['step'] / A['n_steps'] / rms, cos_h=A['cos_h'] / A['n_steps'],
                extrap_ratio=A['extrap'] / max(A['persist'], 1e-30), extrap_win_frac=A['extrap_wins'] / A['n_pairs_all'],
                pairs_dropped=A['n_pairs_all'] - A['n_pairs'], near_zero_steps=A['near_zero_steps'],
                n_steps=A['n_steps'])


@torch.no_grad()
def path_stats(h, perm, dev):
    """h [B, T, L, D] fp16 CPU (all frames). Statistics on frames 1..T-1."""
    h = h[:, 1:]
    b, t, l, d = h.shape
    chunk = max(4, int(32 * 192 * 196 / (d * l)))
    s = torch.zeros(t, d, dtype=torch.float64, device=dev)
    ss = torch.zeros(t, dtype=torch.float64, device=dev)
    ssf = torch.zeros(t, dtype=torch.float64, device=dev)
    for i in range(0, b, chunk):
        x = h[i:i + chunk].to(dev).float()
        s += x.sum((0, 2)).double()
        ss += x.square().sum((0, 2, 3)).double()
        ssf += x.mean(2).square().sum((0, 2)).double()
    mu = (s / (b * l)).float()                                          # t, d: the clock (mean over clips, sites)
    mu2 = mu.double().square().sum(-1)
    rms = {('site', 'raw'): float((ss.sum() / (b * t * l)).sqrt()),
           ('frame_mean', 'raw'): float((ssf.sum() / (b * t)).sqrt()),
           ('site', 'clock'): float((ss / (b * l) - mu2).mean().clamp_min(0).sqrt()),
           ('frame_mean', 'clock'): float((ssf / b - mu2).mean().clamp_min(0).sqrt())}
    acc = {}
    for i in range(0, b, chunk):
        x = h[i:i + chunk].to(dev).float()
        pc = perm[i:i + chunk].to(dev)
        for center in ('raw', 'clock'):
            xc = x if center == 'raw' else x - mu[None, :, None]
            for order in ('time', 'shuffled'):
                xo = xc if order == 'time' else xc[torch.arange(len(xc), device=dev)[:, None], pc]
                for ptype in ('site', 'frame_mean'):
                    P = xo if ptype == 'site' else xo.mean(2, keepdim=True)
                    thr = EPS_REL * rms[(ptype, center)]
                    for k in STRIDES:
                        accumulate(acc.setdefault((ptype, center, order, k), new_acc()), P, k, thr)
        del x
    out = {}
    for (ptype, center, order, k), A in acc.items():
        out.setdefault(ptype, {}).setdefault(center, {}).setdefault(order, {})[f'k{k}'] = finish(A, rms[(ptype, center)])
    out['rms'] = {f'{p}_{c}': v for (p, c), v in rms.items()}
    out['clock_norm_over_rms'] = float(mu2.mean().sqrt()) / rms[('site', 'raw')]
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def gauss_floor(d, dev, b=512, l=16):
    g = torch.Generator(device=dev).manual_seed(11)
    acc = {k: new_acc() for k in STRIDES}
    for i in range(0, b, 64):
        P = torch.randn(64, T - 1, l, d, device=dev, generator=g)
        for k in STRIDES:
            accumulate(acc[k], P, k, EPS_REL * d ** 0.5)
    return {f'k{k}': finish(A, d ** 0.5) for k, A in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', default='/scratch/CLUSTER_USER/datasets/k400_wv/val.lance')
    p.add_argument('--videos', type=int, default=512)
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--mem-gb', type=float, default=4.0, help='cap on this process\'s GPU memory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--append', action='store_true', help='add the models to an existing --out (same clips)')
    p.add_argument('models', nargs='+', help='name=family:checkpoint[:EVAL_WEIGHTS], or name=pixels')
    a = p.parse_args()
    dev = torch.device('cuda')
    torch.set_num_threads(8)
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot))
    nlp.enable_flex_attention()

    eps = json.loads(Path(a.store + '.episodes.json').read_text())
    ok = [e for e in eps if e['n'] >= W]
    rng = np.random.default_rng(0)
    sel = sorted(rng.choice(len(ok), a.videos, replace=False).tolist())   # as diag_invariance.py
    vids = [ok[i] for i in sel]
    t0 = time.time()
    dl = torch.utils.data.DataLoader(Clips(a.store, [(e['row'], e['n']) for e in vids]), batch_size=16,
                                     num_workers=a.workers)
    frames = torch.cat(list(dl))[:, :T].contiguous()                   # B, 16, H, W, 3 uint8 (CPU)
    print(f'{len(frames)} videos, {time.time() - t0:.0f} s', flush=True)
    b = len(frames)
    vis = nlp.tube_block_masks(b, MASK['ratio'], MASK['scale'], MASK['aspect'], np.random.default_rng(MASK['seed']))
    g = torch.Generator().manual_seed(0)
    perm = torch.stack([torch.randperm(T - 1, generator=g) for _ in range(b)])   # per-clip shuffle of frames 1-15

    results = dict(videos=[e['path'] for e in vids], settings=vars(a) | {'out': str(a.out)},
                   mask=MASK | dict(visible_sites=int(vis.shape[1])), strides=STRIDES, eps_rel=EPS_REL, models={})
    if a.append and a.out.exists():
        old = json.loads(a.out.read_text())
        assert old['videos'] == results['videos'] and old['mask'] == json.loads(json.dumps(results['mask'])), 'different clips'
        results['models'] = old['models']
    dims = {int(d) for d in (old.get('gaussian_floor', {}) if a.append and a.out.exists() else {})}
    for spec in a.models:
        name, rest = spec.split('=', 1)
        t0 = time.time()
        if rest == 'pixels':
            enc, info = None, dict(model='pixels', embed_dim=3 * P16 * P16)
        else:
            fam, ck, *wt = rest.split(':')
            if wt:
                os.environ['EVAL_WEIGHTS'] = wt[0]
            else:
                os.environ.pop('EVAL_WEIGHTS', None)
            enc, info = LOADERS[fam](ck)
            enc = enc.to(dev)
            if fam == 'nlp':
                cfg = torch.load(ck, map_location='cpu', weights_only=False)['config']
                info |= {k: cfg.get(k) for k in ('mask_ratio', 'horizons', 'num_frames', 'guard', 'target_shift')}
        res = dict(info=info)
        for view in ('full', 'masked'):
            if view == 'masked' and enc is not None and not (enc.pos_embed is None and enc.attn_mode == 'block_causal'):
                res[view] = 'skipped: encoder is not RoPE block-causal'
                continue
            f = extract(enc, frames, vis if view == 'masked' else None, a.chunk)
            dims.add(f.shape[-1])
            res[view] = path_stats(f, perm, dev)
            del f
        res['seconds'] = time.time() - t0
        results['models'][name] = res
        print(name, json.dumps(res), flush=True)
        del enc
        torch.cuda.empty_cache()

    results['gaussian_floor'] = {str(d): gauss_floor(d, dev) for d in sorted(dims)}
    print('gaussian floor', json.dumps(results['gaussian_floor']), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix('.tmp')
    tmp.write_text(json.dumps(results, indent=1) + '\n')
    os.replace(tmp, a.out)
    print('peak GPU memory GB', torch.cuda.max_memory_allocated() / 2 ** 30, flush=True)


if __name__ == '__main__':
    main()
