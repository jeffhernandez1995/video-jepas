"""Read-only feature diagnostics for ViT-T checkpoints (2026-12-02). No training, one GPU, small memory.

Question: does SIGReg on rows pooled over clips x frames x patches (nlp.py Student.forward: coding_sample
rows drawn from every clip, frame and site) let a model pass the Gaussian test with within-clip variation
while clips collapse toward each other? And does run 3's next-clip target make features invariant to time
shift?

Data: N K400 val videos from the frame store (7.5 fps grid, the training frame rate), those with >= 32
stored frames, picked with a fixed seed (the same for every model). Per video, 32 consecutive stored frames
from the middle of the video, largest centre square resized to 224 (the probe's test view). Clip A is
frames 0-15 of that window; clip B_k is frames k..k+15 (k = 1, 2, 4, 8, 16), same crop. Unmasked encoder,
bf16 autocast as in training. Features are the encoder's patch tokens [B, T, S, D] (CLS dropped), the rows
the guard sees (in training the guard sees visible tokens of a masked clip; here every token).

A. Statistics of clip A, frames 1-15 (frame 0, the block-causal burn-in, is outside every guard):
  A1 variance shares (two-way decomposition, balanced): total = mean ||x - mu||^2 over all rows;
     between clips = mean over clips of ||clip mean - mu||^2; between positions = mean over (t, s) of
     ||position mean - mu||^2; residual = total - both (clip x position interaction, the per-clip spatial
     and temporal structure). Raw and L2-normalized rows.
  A2 effective rank (nlp.effective_rank, centered): all pooled rows; per-clip means (B rows); per-frame
     means (B x 15 rows); across the batch at fixed (t, s) (B rows), averaged over P positions.
  A3 SIGReg (nlp.sigreg, the training function, 1024 directions, 17 knots, one fixed direction seed for
     every test and model) divided by the sample count n, i.e. the direction-averaged weighted squared
     ECF distance to N(0, 1): pooled rows at n = 4096 (as in training per rank) and at n = B; across the
     batch on per-frame patch means (one test per frame, n = B, averaged over 15 frames); across the batch
     at fixed (t, s) (n = B, averaged over P positions). Each next to the same statistic of exact N(0, I)
     samples of the same n and D (the finite-sample floor).
B. Time shift: mean cosine after subtracting the dataset mean feature mu (clip A's mean row; for clip means,
   the mean of clip means, which is the same vector):
  same slot: A[b, t, s] vs B_k[b, t, s] (t = 1-15); same raw frame: A[b, t + k, s] vs B_k[b, t, s]
  (k < 16); clip mean: mean_{t,s} A[b] vs mean_{t,s} B_k[b]; the different-video baseline pairs video b
  with video b+1 (clip A both); within clip: A[b, t, s] vs A[b, t + k, s], t = 1..15-k.
"""
import argparse
import io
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

RES, T, S, W = 224, 16, 196, 32
SHIFTS = (1, 2, 4, 8, 16)
WITHIN = (1, 2, 4, 8)
SEED_DIRS = 12345


class Clips(torch.utils.data.Dataset):
    def __init__(self, store, rows):
        self.store, self.rows, self.ds = store, rows, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        import lance
        if self.ds is None:
            self.ds = lance.dataset(self.store)
        row, n = self.rows[i]
        s = (n - W) // 2
        blobs = self.ds.take([row + s + j for j in range(W)], columns=['frame']).column('frame').to_pylist()
        out = []
        for b in blobs:
            im = Image.open(io.BytesIO(b)).convert('RGB')
            w, h = im.size
            m = min(w, h)
            box = ((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)
            out.append(np.asarray(im.crop(box).resize((RES, RES), Image.BICUBIC), dtype=np.uint8))
        return torch.from_numpy(np.stack(out))                         # W, H, W, 3


@torch.no_grad()
def features(enc, x, chunk):
    """uint8 [B, T, H, W, 3] (CPU) -> patch features [B, T, S, D] fp16 on the CPU."""
    out = []
    for i in range(0, len(x), chunk):
        v = x[i:i + chunk].cuda(non_blocking=True).permute(0, 1, 4, 2, 3)        # B, T, 3, H, W
        v = nlp.normalize_video(v)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tok = enc(v)
        pre = tok.shape[1] - T * S
        assert pre in (0, 1), tok.shape
        out.append(tok[:, pre:].float().reshape(len(v), T, S, -1).half().cpu())
    return torch.cat(out)


def gauss_floor(n, d, reps, dev):
    g = torch.Generator(device=dev).manual_seed(7)
    return float(np.mean([float(nlp.sigreg(torch.randn(n, d, device=dev, generator=g), SEED_DIRS)) / n
                          for _ in range(reps)]))


def erank_cov(c):
    """nlp.effective_rank from a (centered) scatter matrix."""
    ev = torch.linalg.eigvalsh(c.double()).clamp_min(0)
    p = ev / ev.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


def stats_a(fa, pos, pick4096, dev, chunk=32):
    """fa [B, T, S, D] fp16 CPU (all frames); statistics on frames 1..T-1, chunked over clips so the GPU
    holds the fp16 features (~0.6 GB at B = 512) plus one fp32 chunk."""
    x = fa[:, 1:].to(dev)                                               # B, 15, S, D fp16
    b, t, s, d = x.shape
    chunks = lambda: (x[i:i + chunk].float() for i in range(0, b, chunk))   # noqa: E731
    res = {'rms_per_dim': float(torch.stack([c.square().mean() for c in chunks()]).mean().sqrt())}
    for tag in ('raw', 'l2'):
        f = (lambda c: c) if tag == 'raw' else (lambda c: F.normalize(c, dim=-1))
        n = b * t * s
        mu = sum(f(c).sum((0, 1, 2)) for c in chunks()) / n
        tot = sum(float((f(c) - mu).square().sum()) for c in chunks()) / n
        cov = sum((lambda y: y.T @ y)((f(c) - mu).reshape(-1, d)) for c in chunks())
        cm = torch.cat([f(c).mean((1, 2)) for c in chunks()])          # B, D
        fm = torch.cat([f(c).mean(2) for c in chunks()])               # B, t, D
        pm = sum(f(c).sum(0) for c in chunks()) / b                     # t, S, D
        bc = float((cm - mu).square().sum(-1).mean())
        bp = float((pm - mu).square().sum(-1).mean())
        res[f'var_{tag}'] = dict(total=tot, clip=bc / tot, position=bp / tot, residual=1 - (bc + bp) / tot)
        res[f'erank_{tag}'] = dict(
            pooled=erank_cov(cov),
            clip_means=nlp.effective_rank(cm, center=True),
            frame_means=nlp.effective_rank(fm.reshape(-1, d), center=True),
            fixed_position=float(np.mean([nlp.effective_rank(f(x[:, ti, si].float()), center=True)
                                          for ti, si in pos])))
        if tag == 'raw':
            mu_raw, fm_raw = mu, fm
    sg = lambda z: float(nlp.sigreg(z.float(), SEED_DIRS)) / len(z)   # noqa: E731
    rows = x.reshape(-1, d)
    gpick = torch.Generator().manual_seed(1)
    small = [torch.randperm(len(rows), generator=gpick)[:b] for _ in range(16)]
    res['sigreg_over_n'] = dict(
        pooled_4096=sg(rows[pick4096.to(dev)]),
        pooled_nB=float(np.mean([sg(rows[p.to(dev)]) for p in small])),
        frame_means_across_batch=float(np.mean([sg(fm_raw[:, ti]) for ti in range(t)])),
        position_across_batch=float(np.mean([sg(x[:, ti, si]) for ti, si in pos])))
    del x, rows
    torch.cuda.empty_cache()
    return res, mu_raw


def cos(a, b):
    return F.cosine_similarity(a, b, dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', default='/scratch/CLUSTER_USER/datasets/k400_wv/val.lance')
    p.add_argument('--videos', type=int, default=512)
    p.add_argument('--positions', type=int, default=256)
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--mem-gb', type=float, default=4.0, help='cap on this process\'s GPU memory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('models', nargs='+', help='name=family:checkpoint[:EVAL_WEIGHTS]')
    a = p.parse_args()
    dev = torch.device('cuda')
    torch.set_num_threads(8)
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot))
    nlp.enable_flex_attention()

    eps = json.loads(Path(a.store + '.episodes.json').read_text())
    ok = [e for e in eps if e['n'] >= W]
    rng = np.random.default_rng(0)
    sel = sorted(rng.choice(len(ok), a.videos, replace=False).tolist())
    vids = [ok[i] for i in sel]
    t0 = time.time()
    dl = torch.utils.data.DataLoader(Clips(a.store, [(e['row'], e['n']) for e in vids]), batch_size=16,
                                     num_workers=a.workers)
    frames = torch.cat(list(dl))                                        # B, 32, H, W, 3 uint8 (CPU)
    print(f'{len(frames)} videos ({len(ok)} of {len(eps)} have >= {W} frames), {time.time() - t0:.0f} s', flush=True)
    b = len(frames)
    g = torch.Generator().manual_seed(0)
    flat = torch.randperm((T - 1) * S, generator=g)[:a.positions]
    pos = [(int(i) // S, int(i) % S) for i in flat]                     # (frame index in 1..15 minus 1, site)
    pick4096 = torch.randperm(b * (T - 1) * S, generator=g)[:4096]

    results = dict(videos=[e['path'] for e in vids], settings=vars(a) | {'out': str(a.out)}, models={})
    d0 = None
    for spec in a.models:
        name, rest = spec.split('=', 1)
        fam, ck, *wt = rest.split(':')
        if wt:
            os.environ['EVAL_WEIGHTS'] = wt[0]
        else:
            os.environ.pop('EVAL_WEIGHTS', None)
        t0 = time.time()
        enc, info = LOADERS[fam](ck)
        enc = enc.to(dev)
        fa = features(enc, frames[:, :T], a.chunk)
        d0 = fa.shape[-1]
        res, mu = stats_a(fa, pos, pick4096, dev)
        # B: time shift
        A = fa.float()                                                  # CPU fp32, B, T, S, D
        mu_c = mu.cpu()
        Ac = A - mu_c
        cA = A.mean((1, 2)) - mu_c
        shift = {}
        for k in SHIFTS:
            Bk = features(enc, frames[:, k:k + T], a.chunk).float() - mu_c
            r = dict(same_slot=float(cos(Ac[:, 1:], Bk[:, 1:]).mean()),
                     clip_mean=float(cos(cA, Bk.mean((1, 2))).mean()))
            if k < T:
                r['same_raw_frame'] = float(cos(Ac[:, 1 + k:], Bk[:, 1:T - k]).mean())
            shift[k] = r
            del Bk
        nb = torch.roll(torch.arange(b), 1)
        shift['different_video'] = dict(same_slot=float(cos(Ac[:, 1:], Ac[nb, 1:]).mean()),
                                        clip_mean=float(cos(cA, cA[nb]).mean()))
        res['shift'] = shift
        res['within_clip'] = {k: float(cos(Ac[:, 1:T - k], Ac[:, 1 + k:]).mean()) for k in WITHIN}
        res['info'] = info
        res['seconds'] = time.time() - t0
        results['models'][name] = res
        print(name, json.dumps(res), flush=True)
        del enc, fa, A, Ac
        torch.cuda.empty_cache()

    floor = dict(n4096=gauss_floor(4096, d0, 8, dev), nB=gauss_floor(b, d0, 32, dev))
    results['gaussian_floor_sigreg_over_n'] = floor
    print('gaussian floor', floor, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1) + '\n')
    print('peak GPU memory GB', torch.cuda.max_memory_allocated() / 2 ** 30, flush=True)


if __name__ == '__main__':
    main()
