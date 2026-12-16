"""Whole-video frozen attentive probe (protocol 'whole_video_v2'; v1 decided 2026-11-24, v2 2026-11-28).

v2 vs v1: the attentive part (with the clip-index embedding) and the linear part of each head are
gradient-clipped separately (v1 clipped the whole head at once, so a diverging attentive head also
killed its linear head), and lr 1e-2 is added to the grid. v2 results go to wv2_<...>.json; v1 files
(wv_<...>.json) are left as they are.

The probe sees the whole video in training and in testing (probe_vjepa.py trained on one random clip
and tested on all segments; V-JEPA's own loader trains on all segments as well). Video datasets only;
IN1K, DAVIS and the physics evals keep their protocols.

  clips      S per video, the same for every model: SSv2 2, K400 8. Each clip is T frames (8 for
             tubelet-1 encoders, 16 for tubelet-2, 9 for VideoFlexTok) every `step` raw frames (SSv2 4,
             K400 round(fps / 7.5), as in probe_vjepa.py). Clip i starts at round(i * (total - span) /
             (S - 1)): the first clip starts at the first frame and the last one ends at the last frame.
             A video shorter than one clip is taken whole with its last frame repeated (then all clips
             coincide). The same positions in probe training and in testing.
  training   all S clips attended jointly. One RandomResizedCrop shared by every frame of the video,
             scale (0.4, 1), ratio (3/4, 4/3); RandAugment rand-m7-n4-mstd0.5-inc1 sampled once per video;
             random erasing p 0.25 (pixel noise, timm's box distribution), one box per video; no flips.
  test       all S clips, one view: the largest centre square of the frame resized to 224.
  heads      for each lr in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}: an attentive probe (V-JEPA AttentiveClassifier) on
             the tokens of all clips, with a learned per-clip-index embedding (zero init) added to each
             clip's tokens, and a linear probe: mean over all tokens of all clips -> BatchNorm1d(affine=
             False) -> Linear. All heads train in one pass on the same frozen features: AdamW, weight decay
             0.01 on weights, global batch 256 videos, 20 epochs, cosine to 0, gradient clip 1.0 per part
             (attentive + clip embedding; linear), so a non-finite part touches nothing else.
  selection  a fixed 10% of the training set (seed 0 over the sorted item list, so the same videos for
             every model) is held out; heads are fitted on the other 90%. Every 5 epochs each head is
             scored on the held-out part and on the official validation set. The reported attentive and
             linear numbers (`scores`, selection 'best_on_val', decided 2026-11-28) are the best finite
             validation accuracy over the heads at the last epoch, separately per head type
             (`selected_val`). The held-out pick (validation accuracy of the head with the best held-out
             accuracy, `selected` / `scores_heldout_pick`) is kept for reference; it was the reported
             number until 2026-11-28, and its held-out differences were within noise. Every head's
             numbers are kept in `history`.
Result: <out>/wv2_<dataset>[_<T>f].json; resumable per epoch (<tag>.resume.pt).
  torchrun --nproc_per_node=8 scripts/natural/probe_wholevideo.py --dataset ssv2 --family nlp \
      --checkpoint <ckpt> --out <run>/evals --run <run> --frames 8
"""
import argparse
import datetime
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_vjepa as pv  # noqa: E402  (AttentiveClassifier, item lists, collate_skip)
from eval_checkpoint import LOADERS  # noqa: E402

MEAN, STD, RES = pv.MEAN, pv.STD, 224
PROTOCOL = 'whole_video_v2'
SELECTION = 'best_on_val'
LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
# whole_video_v3 (2026-12-03, --protocol v3): v2 with the input pipeline on the GPU (gpu_video_aug.py: loader
# workers read the frames and sample the crop, RandAugment draw and erasing box exactly as v2; crop/resize and
# RandAugment run on the GPU) and a wider lr grid. Results go to wv3_<...>.json. K400 frame-store JPEGs are decoded
# in the workers with PIL, as v2 does (user's choice 2026-12-04; --k400-decode nvjpeg keeps the GPU decoder of the
# first v3 draft for comparison only).
LRS_V3 = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
V3_CHANGES = [
    'K400 store frames decoded in the loader workers with PIL, as v2 (since 2026-12-04; the first v3 draft decoded '
    'them on the GPU with nvjpeg, which gave token cosine 0.973 against v2 and is kept behind --k400-decode nvjpeg)',
    'RandomResizedCrop resize (bilinear, antialias) and the test-view resize (bicubic, antialias) as torch '
    'interpolate on the GPU instead of PIL; same crop boxes',
    'RandAugment rand-m7-n4-mstd0.5-inc1: the same timm sampling (same draws per seed), applied with tensor ops on '
    'the GPU that match the PIL ops to within 1 grey level (gpu_video_aug.py docstring, check_wv3_pipeline.py)',
    'lr grid 1e-4 ... 1e-1 (adds 3e-2 and 1e-1) unless --lrs restricts it',
]


def select(last):
    """(scores, selected_val, scores_heldout_pick, selected) from one history row; see 'selection'.
    scripts/natural/patch_wv_selection.py repeats this for result files written before 2026-11-28."""
    lrs = [l for l in last['val'] if l != 'n']
    scores, selected_val, scores_ho, selected = {}, {}, {}, {}
    for k in ('attentive', 'linear'):
        ok = [l for l in lrs if math.isfinite(last['val'][l][k]) and math.isfinite(last['heldout'][l][k])]
        for out, sel, split in ((scores, selected_val, 'val'), (scores_ho, selected, 'heldout')):
            lr = max(ok, key=lambda l: last[split][l][k])
            sel[k] = dict(lr=float(lr), heldout=last['heldout'][lr][k], val=last['val'][lr][k])
            out[k] = last['val'][lr][k]
    scores['n'] = scores_ho['n'] = last['val']['n']
    return scores, selected_val, scores_ho, selected
DATA = dict(
    k400=dict(clips=8, step=None, classes=400, train=lambda: pv.k400_items('train'), val=lambda: pv.k400_items('val')),
    ssv2=dict(clips=2, step=4, classes=174, train=lambda: pv.ssv2_items('train'), val=lambda: pv.ssv2_items('validation')),
)


# ----------------------------------------------------------------- clips
def clip_indices(total, clips, frames, step):
    """Raw frame indices [clips][frames]: evenly spaced clips from the first frame to the last."""
    span = (frames - 1) * step + 1
    slack = max(0, total - span)
    starts = [0] if clips == 1 else [round(i * slack / (clips - 1)) for i in range(clips)]
    return [[min(total - 1, s + k * step) for k in range(frames)] for s in starts]


def decode_clips(path, clips, frames, step):
    """Decode the whole video once; returns the PIL frames [clips][frames] (shared objects for repeated
    indices), or None when nothing decodes."""
    import av
    with av.open(str(path)) as c:
        st = c.streams.video[0]; st.thread_type = 'AUTO'
        if step is None:
            step = max(1, round(float(st.average_rate or st.guessed_rate or 30) / 7.5))
        decoded = list(c.decode(st))
    if not decoded:
        return None
    idx = clip_indices(len(decoded), clips, frames, step)
    cache = {}
    for j in sorted({j for clip in idx for j in clip}):
        cache[j] = decoded[j].to_image()
    return [[cache[j] for j in clip] for clip in idx]


class FrameStore:
    """Reads clips from a frame store built by scripts/range/build_lance_kinetics.py on the probe's own
    grid (every round(fps / 7.5)-th raw frame from the first, the whole video; see --store). The raw
    positions of clip_indices() are mapped to the nearest stored frame: the frame spacing is the same,
    and a clip start moves by less than half a step (2 raw frames at 30 fps) unless it would run past
    the last stored frame. Opened lazily, once per loader worker."""
    def __init__(self, lance_path):
        self.path = str(lance_path)
        eps = json.loads(Path(self.path + '.episodes.json').read_text())
        self.eps = {e['path']: (e['row'], e['n'], e['stride'], e['total']) for e in eps}
        self.stats = json.loads(Path(self.path + '.stats.json').read_text())
        self.ds = None
        self.decode = 'pil'                  # v3 only (store_raw): 'pil' in the worker as v2, or 'nvjpeg' on the GPU

    def __getstate__(self):
        return {**self.__dict__, 'ds': None}

    def positions(self, path, clips, frames, step):
        """Stored indices [clips][frames] and the raw indices they hold."""
        row, n, stride, total = self.eps[str(path)]
        assert step is None or step == stride, (path, step, stride)
        out = []
        for clip in clip_indices(total, clips, frames, stride):
            s = min(round(clip[0] / stride), max(0, n - frames))
            out.append([min(n - 1, s + k) for k in range(frames)])
        return out, [[j * stride for j in c] for c in out]

    def __call__(self, path, clips, frames, step):
        from PIL import Image
        if str(path) not in self.eps:
            return None                      # failed to decode at build time
        if self.ds is None:
            import lance
            self.ds = lance.dataset(self.path)
        idx, _ = self.positions(path, clips, frames, step)
        row = self.eps[str(path)][0]
        uniq = sorted({j for c in idx for j in c})
        blobs = self.ds.take([row + j for j in uniq], columns=['frame']).column('frame').to_pylist()
        cache = {j: Image.open(io.BytesIO(b)).convert('RGB') for j, b in zip(uniq, blobs)}
        return [[cache[j] for j in c] for c in idx]


def store_raw(store, path, clips, frames, step):
    """v3: the unique frames of a video (decoded in the worker, or JPEG bytes for the GPU decoder: store.decode) and
    idx [clips][frames] into them, or None."""
    if str(path) not in store.eps:
        return None
    if store.ds is None:
        import lance
        store.ds = lance.dataset(store.path)
    idx, _ = store.positions(path, clips, frames, step)
    row = store.eps[str(path)][0]
    uniq = sorted({j for c in idx for j in c}); pos = {j: k for k, j in enumerate(uniq)}
    blobs = store.ds.take([row + j for j in uniq], columns=['frame']).column('frame').to_pylist()
    if store.decode == 'pil':          # in the worker, exactly v2's FrameStore decode; uint8 [U, H, W, 3] via shared memory
        from PIL import Image
        arr = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert('RGB'), dtype=np.uint8) for b in blobs])
        return dict(kind='frames', data=torch.from_numpy(arr), idx=[[pos[j] for j in c] for c in idx])
    return dict(kind='jpeg', data=[np.frombuffer(b, np.uint8) for b in blobs], idx=[[pos[j] for j in c] for c in idx])


def frames_raw(segs):
    """v3: decoded PIL frames [clips][frames] (shared objects for repeats) -> uint8 [U, H, W, 3] + idx."""
    uniq, pos = [], {}
    for seg in segs:
        for f in seg:
            if id(f) not in pos:
                pos[id(f)] = len(uniq); uniq.append(f)
    # a torch tensor goes through shared memory; a numpy array would be pickled through the loader's pipe (12-04)
    return dict(kind='frames', data=torch.from_numpy(np.stack([np.asarray(f.convert('RGB'), dtype=np.uint8) for f in uniq])),
                idx=[[pos[id(f)] for f in seg] for seg in segs])


def raw_item(read, path, clips, frames, step):
    if isinstance(read, FrameStore):
        return store_raw(read, path, clips, frames, step)
    segs = read(path, clips, frames, step)
    return frames_raw(segs) if segs else None


class WholeVideoTrainV3(Dataset):
    """v3 training items: frames as read (JPEG bytes or decoded uint8) plus every random parameter, drawn
    in v2's order with v2's generators (crop box: torch; RandAugment: timm's sampler; erasing box: random)."""
    def __init__(self, items, clips, frames, step, read=decode_clips):
        self.items, self.clips, self.frames, self.step, self.read = items, clips, frames, step, read
        self.rec = None

    def __getstate__(self):
        return {**self.__dict__, 'rec': None}

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        import gpu_video_aug as ga
        from torchvision.transforms import RandomResizedCrop
        if self.rec is None:
            from timm.data.auto_augment import rand_augment_transform
            self.rec = ga.plan_recorder(rand_augment_transform(
                'rand-m7-n4-mstd0.5-inc1', dict(translate_const=int(RES * .45), img_mean=(124, 116, 104))))
        for _ in range(20):
            p, y = self.items[i]
            try:
                it = raw_item(self.read, p, self.clips, self.frames, self.step)
                if it:
                    if it['kind'] == 'jpeg':
                        from PIL import Image
                        first = Image.open(io.BytesIO(it['data'][0].tobytes()))       # header only: the size
                    elif torch.is_tensor(it['data']):
                        h, w = it['data'].shape[1:3]
                        first = torch.empty(3, h, w, dtype=torch.uint8)
                    else:
                        h, w = it['data'].shape[1:3]
                        first = torch.empty(3, h, w, dtype=torch.uint8)
                    crop = RandomResizedCrop.get_params(first, (.4, 1.), (3 / 4, 4 / 3))
                    return it | dict(y=y, crop=crop, plan=self.rec(), box=erase_box())
            except Exception:
                pass
            i = random.randrange(len(self.items))
        raise RuntimeError(f'20 undecodable videos in a row, last {p}')


class WholeVideoTestV3(Dataset):
    def __init__(self, items, clips, frames, step, read=decode_clips):
        self.items, self.clips, self.frames, self.step, self.read = items, clips, frames, step, read

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            it = raw_item(self.read, p, self.clips, self.frames, self.step)
        except Exception:
            return None
        return it | dict(y=y) if it else None


def to_clips(frames_flat, clips, frames):
    """[clips*frames] PIL frames at RES -> uint8 [clips, 3, frames, RES, RES] (normalized on the GPU:
    float clips from 12+ workers per rank would pin tens of GB)."""
    x = torch.from_numpy(np.stack([np.asarray(f, dtype=np.uint8) for f in frames_flat]))   # S*T, H, W, 3
    return x.reshape(clips, frames, RES, RES, 3).permute(0, 4, 1, 2, 3).contiguous()


def same_sample(fn, images):
    """Apply one random draw of `fn` (timm RandAugment: python `random` for magnitudes and probabilities,
    numpy for the op choice) to every image, by replaying the RNG state per image."""
    py, npst = random.getstate(), np.random.get_state()
    out = []
    for im in images:
        random.setstate(py); np.random.set_state(npst)
        out.append(fn(im))
    return out


class WholeVideoTrain(Dataset):
    def __init__(self, items, clips, frames, step, read=decode_clips):
        from timm.data.auto_augment import rand_augment_transform
        self.items, self.clips, self.frames, self.step, self.read = items, clips, frames, step, read
        self.ra = rand_augment_transform('rand-m7-n4-mstd0.5-inc1', dict(translate_const=int(RES * .45), img_mean=(124, 116, 104)))

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        # An undecodable video is replaced by a random other one: with synchronized gradients every
        # rank must take every step with a full batch.
        for _ in range(20):
            p, y = self.items[i]
            try:
                segs = self.read(p, self.clips, self.frames, self.step)
                if segs:
                    x, box = self.augment(segs)
                    return x, y, box
            except Exception:
                pass
            i = random.randrange(len(self.items))
        raise RuntimeError(f'20 undecodable videos in a row, last {p}')

    def augment(self, segs):
        from PIL import Image
        from torchvision.transforms import RandomResizedCrop
        from torchvision.transforms.functional import resized_crop
        flat = [f for seg in segs for f in seg]
        top, left, h, w = RandomResizedCrop.get_params(flat[0], (.4, 1.), (3 / 4, 4 / 3))
        done = {}
        crops = []
        for f in flat:                       # repeated frames are cropped once
            if id(f) not in done:
                done[id(f)] = resized_crop(f, top, left, h, w, [RES, RES], antialias=True)
            crops.append(done[id(f)])
        uniq = list({id(f): f for f in crops}.values())    # one RandAugment draw for the whole video,
        aug = dict(zip(map(id, uniq), same_sample(self.ra, uniq)))   # applied to each frame on its own
        x = to_clips([aug[id(f)] for f in crops], self.clips, self.frames)   # uint8 S, 3, T, H, W
        return x, erase_box()


def erase_box(p=.25, area=(.02, 1 / 3), log_ratio=(math.log(.3), math.log(1 / .3))):
    """timm RandomErasing (mode 'pixel', max_count 1) box, one per video: [on, top, left, h, w]; the
    noise patch is drawn on the GPU (normalized space, as timm) and shared by every frame."""
    if random.random() < p:
        for _ in range(10):
            a = random.uniform(*area) * RES * RES
            r = math.exp(random.uniform(*log_ratio))
            h, w = int(round(math.sqrt(a * r))), int(round(math.sqrt(a / r)))
            if h < RES and w < RES:
                return torch.tensor([1, random.randint(0, RES - h), random.randint(0, RES - w), h, w])
    return torch.zeros(5, dtype=torch.long)


def prep(x, boxes=None):
    """uint8 [B, S, 3, T, H, W] -> normalized float on the GPU, random-erasing boxes applied."""
    x = x.cuda(non_blocking=True).float().div_(255)
    x = (x - torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 1, 3, 1, 1, 1)
    if boxes is not None:
        for b, (on, top, left, h, w) in enumerate(boxes.tolist()):
            if on:
                x[b, :, :, :, top:top + h, left:left + w] = torch.randn(1, 3, 1, h, w, device=x.device)
    return x


class WholeVideoTest(Dataset):
    """All clips, one view: the largest centre square resized to RES."""
    def __init__(self, items, clips, frames, step, read=decode_clips):
        self.items, self.clips, self.frames, self.step, self.read = items, clips, frames, step, read

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        p, y = self.items[i]
        try:
            segs = self.read(p, self.clips, self.frames, self.step)
        except Exception:
            return None
        if not segs:
            return None
        w, h = segs[0][0].size
        s = min(w, h); box = ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)
        done, flat = {}, []
        for seg in segs:
            for f in seg:
                if id(f) not in done:
                    done[id(f)] = f.crop(box).resize((RES, RES), Image.BICUBIC)
                flat.append(done[id(f)])
        return to_clips(flat, self.clips, self.frames), y


# ----------------------------------------------------------------- heads
class Head(nn.Module):
    """One learning rate: attentive probe on all clips' tokens (+ clip-index embedding) and a linear
    probe on the BatchNorm'd mean token."""
    def __init__(self, dim, classes, clips):
        super().__init__()
        self.clip = nn.Parameter(torch.zeros(clips, 1, dim))
        self.attentive = pv.AttentiveClassifier(dim, classes, heads=max(1, dim // 64))
        self.bn = nn.BatchNorm1d(dim, affine=False)
        self.linear = nn.Linear(dim, classes)

    def forward(self, tok):                                    # tok [B, S, N, D]
        a = self.attentive((tok + self.clip.to(tok.dtype)).flatten(1, 2))
        lin = self.linear(self.bn(tok.float().mean((1, 2))))
        return a, lin

    def parts(self):
        """Parameter sets clipped separately: attentive (with the clip embedding), linear."""
        return [self.clip, *self.attentive.parameters()], list(self.linear.parameters())


class Heads(nn.Module):
    def __init__(self, dim, classes, clips, n):
        super().__init__()
        self.heads = nn.ModuleList(Head(dim, classes, clips) for _ in range(n))

    def forward(self, tok):
        return [h(tok) for h in self.heads]


def param_groups(heads, lrs, wd):
    groups = []
    for head, lr in zip(heads.heads, lrs):
        decay, no = [], []
        for n, p in head.named_parameters():
            (no if p.ndim < 2 or n.endswith('.bias') or n == 'clip' else decay).append(p)
        groups += [dict(params=decay, weight_decay=wd, base_lr=lr), dict(params=no, weight_decay=0., base_lr=lr)]
    return groups


HAS_CLS = True


@torch.no_grad()
def debug_step(rank, step, x, boxes, xin, tok, outs, losses, heads, y, lrs):
    """dev (--debug-nonfinite): one training step's finiteness and magnitudes, before gradient clipping."""
    xf = x.float()
    vid_std = xf.flatten(1).std(1)
    tf = tok.float()
    tok_bad = (~torch.isfinite(tf)).flatten(1).any(1)
    row = dict(step=step, rank=rank, y=(int(y.min()), int(y.max())),
               x_u8=dict(min=int(x.min()), max=int(x.max()), mean=round(float(xf.mean()), 2),
                         const_videos=int((vid_std == 0).sum()), low_std_videos=int((vid_std < 2).sum())),
               erase_on=int(boxes[:, 0].sum()) if boxes is not None else 0,
               xin=dict(finite=bool(torch.isfinite(xin).all()), absmax=round(float(xin.abs().max()), 3)),
               tok=dict(nonfinite_videos=int(tok_bad.sum()),
                        absmax=round(float(tf[torch.isfinite(tf)].abs().max()), 3) if bool(torch.isfinite(tf).any()) else None,
                        norm_mean=round(float(tf.norm(dim=-1).nanmean()), 3)),
               heads={})
    for (a_out, l_out), h, lr, ls in zip(outs, heads.heads, lrs, losses.tolist()):
        gn = []
        for part in h.parts():
            g = [q.grad for q in part if q.grad is not None]
            gn.append(round(float(torch.norm(torch.stack([gg.float().norm() for gg in g]))), 4) if g else None)
        row['heads'][f'{lr:g}'] = dict(loss=[round(v, 4) for v in ls],
                                      logit_absmax=[round(float(a_out.float().abs().max()), 2), round(float(l_out.float().abs().max()), 2)],
                                      grad=gn, bn_var_min=round(float(h.bn.running_var.min()), 6))
    bad = not (row['xin']['finite'] and row['tok']['nonfinite_videos'] == 0 and all(
        math.isfinite(v) for d in row['heads'].values() for v in d['loss'] + [g for g in d['grad'] if g is not None]))
    if bad or step < 5 or step % 10 == 0:
        print(f'[debug r{rank}]{" NONFINITE" if bad else ""} ' + json.dumps(row), flush=True)


@torch.no_grad()
def encode(enc, x, chunk=64):
    """x [B, S, 3, T, H, W] normalized, on the GPU -> tokens [B, S, N, D] (bf16)."""
    b, s = x.shape[:2]
    x = x.flatten(0, 1)
    out = []
    for i in range(0, len(x), chunk):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tok = enc(x[i:i + chunk])
        out.append((tok[:, 1:] if HAS_CLS else tok).to(torch.bfloat16))
    tok = torch.cat(out)
    return tok.reshape(b, s, tok.shape[1], tok.shape[2])


@torch.no_grad()
def evaluate(enc, heads, loader):
    heads.eval()
    n_heads = len(heads.heads)
    correct = torch.zeros(n_heads, 2, device='cuda'); n = torch.zeros((), device='cuda')
    for batch in loader:
        if V3:
            if not batch:
                continue
            import gpu_video_aug as ga
            x, y, _ = ga.gpu_batch(batch, train=False)
        else:
            x, y = batch
        if len(x) == 0:
            continue
        y = y.cuda()
        tok = encode(enc, prep(x))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outs = heads(tok)
        for k, (a, lin) in enumerate(outs):
            correct[k, 0] += (a.argmax(-1) == y).sum(); correct[k, 1] += (lin.argmax(-1) == y).sum()
        n += len(y)
    dist.all_reduce(correct); dist.all_reduce(n)
    heads.train()
    acc = (100 * correct / n).tolist()
    return {f'{lr:g}': dict(attentive=round(a, 2), linear=round(lin, 2)) for lr, (a, lin) in zip(LRS, acc)} | dict(n=int(n))


V3 = False


def main():
    global HAS_CLS, V3, LRS, PROTOCOL
    p = argparse.ArgumentParser()
    p.add_argument('--protocol', choices=('v2', 'v3'), default='v2')
    p.add_argument('--lrs', type=float, nargs='*', default=None, help='override the lr grid (v3 comparisons with '
                   "v2's grid)")
    p.add_argument('--dataset', choices=list(DATA), required=True)
    p.add_argument('--checkpoint', required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--run', required=True); p.add_argument('--family', default='nlp')
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--workers', type=int, default=12)
    p.add_argument('--batch', type=int, default=256, help='global batch (videos)')
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--limit', type=int, default=None, help='smoke test: about this many items per split')
    p.add_argument('--store', type=Path, default=None,
                   help='K400: read frames from <store>/{train,val}.lance (build_lance_kinetics.py --k400) instead of '
                        'decoding the raw videos; the result records the store settings under "input"')
    p.add_argument('--no-wandb', action='store_true')
    p.add_argument('--debug-nonfinite', type=int, default=0, help='dev (2026-12-04): log input/token/logit/loss/'
                   'grad/param finiteness and magnitude per training step for this many steps, then exit; 0 = off')
    p.add_argument('--k400-decode', choices=('pil', 'nvjpeg'), default='pil',
                   help='v3 with --store: decode the stored JPEGs in the loader workers with PIL as v2 (default), or '
                   'on the GPU with nvjpeg (the first v3 draft, for comparison only)')
    p.add_argument('--time-steps', type=int, default=0, help='dev (2026-12-04): time each training step by part (loader '
                   'wait, GPU input pipeline, prep + encoder, heads), synchronized, for this many steps, then exit; 0 = off')
    p.add_argument('--seed', type=int, default=0, help='probe seed: head init, clip sampling and train order (0 = the '
                   'protocol default); the held-out selection split stays fixed')
    a = p.parse_args()
    if a.protocol == 'v3':
        V3, PROTOCOL, LRS = True, 'whole_video_v3', LRS_V3
        # v3 items carry several tensors each, every one shared through its own file descriptor: the usual soft
        # limit of 1024 runs out ("received 0 items of ancdata", 12-04); spawned loader workers inherit this
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))
    if a.lrs:
        LRS = tuple(a.lrs)
    dist.init_process_group('nccl', timeout=datetime.timedelta(hours=2)); rank = dist.get_rank(); world = dist.get_world_size()
    local = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local)
    s0 = rank + 1000 * a.seed
    torch.manual_seed(s0); random.seed(s0); np.random.seed(s0)
    enc, info = LOADERS[a.family](a.checkpoint)
    if a.family in ('vjepa', 'vjepa2'):   # unwrap the 8-frame adapter: raw clip in, all tokens out
        enc, HAS_CLS = enc.enc, False
    elif info.get('cls') is False:        # released baselines: raw clip in, all tokens out
        HAS_CLS = False
    enc = enc.cuda(); dim = info['embed_dim']

    cfg = DATA[a.dataset]; S, classes = cfg['clips'], cfg['classes']
    items = cfg['train'](); val_items = cfg['val']()
    held = np.zeros(len(items), bool)
    held[np.random.default_rng(0).permutation(len(items))[:len(items) // 10]] = True
    fit_items = [it for it, h in zip(items, held) if not h]; held_items = [it for it, h in zip(items, held) if h]
    if a.limit:
        fit_items, held_items, val_items = (l[::max(1, len(l) // a.limit)] for l in (fit_items, held_items, val_items))
    if a.store:
        assert a.dataset == 'k400', 'frame stores exist for K400 only'
        rd_tr, rd_va = FrameStore(a.store / 'train.lance'), FrameStore(a.store / 'val.lance')
        rd_tr.decode = rd_va.decode = a.k400_decode
        st = rd_tr.stats
        inp = dict(kind='frame_store', store=str(a.store), fps=st['fps'], stride='round(fps / 7.5) raw frames',
                   short_edge=st['short_edge'], jpeg_quality=st['jpeg_q'], resize='bicubic' if st['bicubic'] else 'bilinear',
                   start_snap='nearest stored frame, < step / 2 raw frames', **({'decode': a.k400_decode} if V3 else {}))
    else:
        rd_tr = rd_va = decode_clips
        inp = dict(kind='raw_video')
    Train, Test = (WholeVideoTrainV3, WholeVideoTestV3) if V3 else (WholeVideoTrain, WholeVideoTest)
    import gpu_video_aug as ga
    collate = ga.collate_list if V3 else pv.collate_skip       # module-level: picklable for spawn workers
    tr = Train(fit_items, S, a.frames, cfg['step'], rd_tr)
    ho = Test(held_items, S, a.frames, cfg['step'], rd_tr)
    va = Test(val_items, S, a.frames, cfg['step'], rd_va)
    bs = a.batch // world; vbs = max(1, 16 // S)
    tl = DataLoader(tr, batch_size=bs, sampler=DistributedSampler(tr, shuffle=True, drop_last=True, seed=a.seed), num_workers=a.workers,
                    pin_memory=not V3, persistent_workers=True, prefetch_factor=2, collate_fn=collate,
                    multiprocessing_context='spawn')
    test_loader = lambda d: DataLoader(d, batch_size=vbs, sampler=DistributedSampler(d, shuffle=False),  # noqa: E731
                                       num_workers=a.workers, pin_memory=not V3, collate_fn=collate,
                                       multiprocessing_context='spawn')

    heads = Heads(dim, classes, S, len(LRS)).cuda()
    for h in heads.heads:   # the clipped parts cover the whole head, without overlap
        ids = [id(p) for part in h.parts() for p in part]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in h.parameters()}
    ddp = nn.parallel.DistributedDataParallel(heads, device_ids=[local])
    opt = torch.optim.AdamW(param_groups(heads, LRS, 0.01), lr=LRS[0], betas=(.9, .999))
    steps = a.epochs * len(tl); step = 0; start_ep = 0; history = []; prev_minutes = 0.
    tag = f'wv{3 if V3 else 2}_{a.dataset}' + (f'_{a.frames}f' if a.frames != 8 else '')
    resume = a.out / f'{tag}.resume.pt'
    if resume.exists():
        st = torch.load(resume, map_location='cuda', weights_only=False)
        heads.load_state_dict(st['heads']); opt.load_state_dict(st['opt'])
        start_ep, step, history, prev_minutes = st['epoch'], st['step'], st['history'], st['minutes']
        if rank == 0:
            print(f'resumed from {resume}: epoch {start_ep}, step {step}', flush=True)
    t0 = time.time() - prev_minutes * 60
    if rank == 0:
        print(f'{a.run} {a.dataset}: {S} clips x {a.frames} frames, fit {len(tr)} held-out {len(ho)} val {len(va)}, '
              f'{len(tl)} steps/epoch, lrs {LRS}', flush=True)
    run = None
    if rank == 0 and not a.no_wandb:
        import wandb
        run = wandb.init(project='video_next_prediction', entity='jeffhernandez1995', id=f'{a.run}_{tag}',
                         name=f'{a.run}/{tag}', group=a.run, job_type='wv_probe', resume='allow',
                         tags=['natural-video', PROTOCOL, a.family, info['model'], a.dataset], dir='/scratch/CLUSTER_USER/wandb',
                         config=dict(protocol=PROTOCOL, input=inp, clips=S, frames=a.frames, epochs=a.epochs, global_batch=a.batch,
                                     lrs=LRS, weight_decay=0.01, **info))

    for ep in range(start_ep, a.epochs):
        tl.sampler.set_epoch(ep); ddp.train(); seen = 0; loss_sum = torch.zeros(len(LRS), 2, device='cuda'); t_ep = time.time(); s_ep = step
        tm = dict(wait=0., inputs=0., encode=0., heads=0.); t_mark = time.time()
        for batch in tl:
            if a.time_steps:
                torch.cuda.synchronize(); tm['wait'] += time.time() - t_mark; t_mark = time.time()
            if V3:
                import gpu_video_aug as ga
                x, y, boxes = ga.gpu_batch(batch, train=True)
            else:
                x, y, boxes = batch
            if a.time_steps:
                torch.cuda.synchronize(); tm['inputs'] += time.time() - t_mark; t_mark = time.time()
            scale = 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g['lr'] = g['base_lr'] * scale
            if a.debug_nonfinite:
                xin = prep(x, boxes); tok = encode(enc, xin); y = y.cuda(non_blocking=True)
            else:
                tok = encode(enc, prep(x, boxes)); y = y.cuda(non_blocking=True)
            if a.time_steps:
                torch.cuda.synchronize(); tm['encode'] += time.time() - t_mark; t_mark = time.time()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outs = ddp(tok)
            losses = torch.stack([torch.stack([F.cross_entropy(o.float(), y) for o in pair]) for pair in outs])  # H, 2
            opt.zero_grad(set_to_none=True); losses.sum().backward()
            if a.debug_nonfinite:
                debug_step(rank, step, x, boxes, xin, tok, outs, losses, heads, y, LRS)
                del xin
            for h in heads.heads:   # each part on its own: a NaN norm only scales that part's grads
                for part in h.parts():
                    nn.utils.clip_grad_norm_(part, 1.0)
            opt.step()
            if a.time_steps:
                torch.cuda.synchronize(); tm['heads'] += time.time() - t_mark; t_mark = time.time()
                if step + 1 >= a.time_steps:
                    n = step + 1 - 5; vids = n * a.batch
                    print(f'[time r{rank}] steps 6-{step + 1}, ms per video (global batch {a.batch}, world {world}): '
                          + json.dumps({k: round(v / vids * 1000 * world, 2) for k, v in tm.items()})
                          + f' -> {vids / sum(tm.values()):.1f} videos/s', flush=True)
                    dist.barrier(); dist.destroy_process_group(); return
                if step + 1 == 5:
                    tm = dict.fromkeys(tm, 0.)
            if a.debug_nonfinite:
                bad = [lr for h, lr in zip(heads.heads, LRS) if not all(bool(torch.isfinite(q).all()) for q in h.parameters())]
                if bad:
                    print(f'[debug r{rank}] step {step}: non-finite parameters after the update, lrs {bad}', flush=True)
                if step + 1 >= a.debug_nonfinite:
                    print(f'[debug r{rank}] {a.debug_nonfinite} steps done: exit', flush=True)
                    dist.barrier(); dist.destroy_process_group(); return
            step += 1; seen += len(y); loss_sum += losses.detach() * len(y)
            if rank == 0 and step % 50 == 0:
                el = time.time() - t_ep
                ls = (loss_sum / seen).tolist()
                print(f'ep {ep} step {step}/{steps} loss(att,lin) ' + ' '.join(f'{lr:g}:{l[0]:.2f},{l[1]:.2f}' for lr, l in zip(LRS, ls))
                      + f' {seen * world / el:.0f} videos/s eta {(steps - step) * el / (step - s_ep) / 60:.0f} min', flush=True)
                if run:
                    run.log(dict(step=step, epoch=ep, **{f'train/{lr:g}/{k}': l[i] for lr, l in zip(LRS, ls)
                                                         for i, k in enumerate(('attentive', 'linear'))}))
        if (ep + 1) % a.eval_every == 0 or ep == a.epochs - 1:
            row = dict(epoch=ep + 1, heldout=evaluate(enc, heads, test_loader(ho)), val=evaluate(enc, heads, test_loader(va)),
                       minutes=round((time.time() - t0) / 60, 1))
            history.append(row)
            if rank == 0:
                print(f'== epoch {ep + 1}: {json.dumps(row)}', flush=True)
                if run:
                    run.log({f'{split}/{lr}/{k}': v for split in ('heldout', 'val') for lr, d in row[split].items()
                             if lr != 'n' for k, v in d.items()} | dict(epoch=ep + 1))
        if rank == 0 and ep < a.epochs - 1:
            a.out.mkdir(parents=True, exist_ok=True)
            torch.save(dict(heads=heads.state_dict(), opt=opt.state_dict(), epoch=ep + 1, step=step, history=history,
                            minutes=(time.time() - t0) / 60), str(resume) + '.tmp')
            os.replace(str(resume) + '.tmp', resume)
    if rank == 0:
        scores, selected_val, scores_heldout_pick, selected = select(history[-1])
        result = dict(run=a.run, dataset=a.dataset, protocol=PROTOCOL, selection=SELECTION, input=inp, clips=S, frames=a.frames,
                      step=cfg['step'] if cfg['step'] else 'round(fps/7.5)', epochs=a.epochs, global_batch=a.batch,
                      lrs=list(LRS), weight_decay=0.01, scores=scores, selected_val=selected_val,
                      scores_heldout_pick=scores_heldout_pick, selected=selected, history=history,
                      checkpoint=a.checkpoint, **info, minutes=(time.time() - t0) / 60,
                      fit_items=len(tr), heldout_items=len(ho), val_items=len(va), world=world,
                      gpu=torch.cuda.get_device_name(), **({'probe_seed': a.seed} if a.seed else {}),
                      **({'v3_changes_from_v2': V3_CHANGES, 'lr_grid': 'override' if a.lrs else 'v3'} if V3 else {}))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f'{tag}.json').write_text(json.dumps(result, indent=2) + '\n')
        resume.unlink(missing_ok=True)
        if run:
            run.summary.update({f'{a.dataset}/{k}': v for k, v in scores.items()}); run.finish()
        print(json.dumps(dict(scores=scores, selected_val=selected_val, heldout_pick=selected)), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
