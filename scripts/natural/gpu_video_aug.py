"""GPU input pipeline of the whole-video probe, protocol whole_video_v3 (2026-12-03).

Loader workers read and decode the frames (K400 frame store: PIL, as v2, since 2026-12-04, or the stored JPEG
bytes for the nvjpeg path of the first draft; SSv2: the raw video decoded with PyAV as before), return them as
uint8 tensors through shared memory, and sample every random parameter exactly as
the v2 pipeline (probe_wholevideo.py) does, in the same order and with the same generators: the
RandomResizedCrop box (torch), one RandAugment draw per video (timm's own sampling code, numpy for the op
choice and python `random` for probabilities, magnitudes, signs and the resampling filter), the random
erasing box (python `random`). The main process uploads the frames (or decodes the JPEGs with nvjpeg, first
draft only), crops and resizes, and applies the recorded RandAugment plan to every frame of the video with
tensor ops, all on the GPU.

RandAugment rand-m7-n4-mstd0.5-inc1 (timm 1.0.30): 4 ops chosen with replacement from the 15 'increasing'
ops, each applied with probability 0.5, magnitude ~ N(7, 0.5) clipped to [0, 10]. Op by op, the GPU version
against timm's PIL op (all on uint8 images, rounded and clamped after every op as PIL does):
  AutoContrast         torchvision autocontrast: per-channel min/max stretch (PIL: the same LUT; rounding)
  Equalize             torchvision equalize (a port of PIL's per-channel histogram LUT)
  Invert               exact
  PosterizeIncreasing  exact (bit mask)
  SolarizeIncreasing   exact (pixels >= threshold inverted)
  SolarizeAdd          exact (pixels < 128 get +add, clamped)
  ColorIncreasing      blend with the grayscale image: torchvision's float 0.2989/0.587/0.114 grayscale vs
                       PIL's integer ITU-R 601 'L' conversion; truncation as PIL
  ContrastIncreasing   blend with the mean gray level: float mean vs PIL's rounded integer mean of 'L'
  BrightnessIncreasing exact up to float rounding (blend with black)
  SharpnessIncreasing  torchvision adjust_sharpness (PIL's 3x3 SMOOTH kernel, border pixels unchanged)
  Rotate, ShearX/Y,    PIL's affine map (pixel centers, rotation about the image center) through
  TranslateXRel/YRel   grid_sample; fill (124, 116, 104) where the source falls outside; bilinear as PIL,
                       bicubic with PyTorch's a = -0.75 (PIL uses a = -0.5); edge pixels blend toward the
                       fill instead of PIL's hard in/out decision
Crops: RandomResizedCrop resize with torchvision's tensor bilinear antialias (v2: the same function on PIL
images, i.e. PIL's bilinear); test view: centre square, bicubic antialias (PIL bicubic in v2).
"""
import io
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

RES = 224
GEOMETRIC = ('Rotate', 'ShearX', 'ShearY', 'TranslateXRel', 'TranslateYRel')
FILL = (124, 116, 104)


# ------------------------------------------------------------------ sampling (worker side)
def plan_recorder(ra):
    """A copy-free wrapper of a timm RandAugment whose ops record instead of transform: calling it on a list
    consumes the random generators exactly as timm would on an image and returns [(op, args, resample)]."""
    from timm.data import auto_augment as aa

    def make(name):
        def rec(plan, *args, **kwargs):
            resample = None
            if name in GEOMETRIC:
                kw = dict(kwargs)
                aa._check_args_tf(kw)                 # timm's random.choice of the resampling filter
                resample = 'bicubic' if int(kw['resample']) == 3 else 'bilinear'
            plan.append((name, tuple(args), resample))
            return plan
        return rec
    for op in ra.ops:
        op.aug_fn = make(op.name)
    return lambda: ra([])


def jpeg_size(b):
    from PIL import Image
    return Image.open(io.BytesIO(b)).size              # header only


# ------------------------------------------------------------------ GPU ops
def _affine(x, m, resample):
    """PIL Image.transform(size, AFFINE, m): output pixel (x, y) reads input (a x + b y + c, d x + e y + f),
    coordinates of pixel centers (x + 0.5). x uint8 [N, 3, H, W] -> uint8."""
    n, _, h, w = x.shape
    a, b, c, d, e, f = m
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=x.device, dtype=torch.float32) + 0.5, indexing='ij')
    u = a * xs + b * ys + c
    v = d * xs + e * ys + f
    grid = torch.stack((2 * u / w - 1, 2 * v / h - 1), -1)[None].expand(n, -1, -1, -1)
    # PIL: an output pixel whose source point lies outside [0, w) x [0, h) gets the fill; inside, the
    # filter reads clamped neighbours (padding 'border')
    inside = ((u >= 0) & (u < w) & (v >= 0) & (v < h))[None, None]
    if resample == 'bicubic':
        img = _bicubic(x.float(), u, v)
    else:
        img = F.grid_sample(x.float(), grid, mode=resample, padding_mode='border', align_corners=False)
    fill = torch.tensor(FILL, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    return torch.where(inside, img, fill).round_().clamp_(0, 255).to(torch.uint8)


def _bicubic(x, u, v, a=-1.0):
    """Bicubic sampling with the kernel of PIL's affine transform (cubic convolution a = -1; grid_sample uses -0.75) at continuous source points
    (u, v) [h, w] (pixel centers at +0.5), neighbours clamped to the image. x float [N, C, H, W]."""
    hh, ww = x.shape[-2:]
    xs, ys = u - 0.5, v - 0.5
    x0, y0 = xs.floor(), ys.floor()
    dx, dy = xs - x0, ys - y0

    def k(t):
        t = t.abs()
        return torch.where(t <= 1, ((a + 2) * t - (a + 3)) * t * t + 1,
                           torch.where(t < 2, ((a * t - 5 * a) * t + 8 * a) * t - 4 * a, torch.zeros_like(t)))
    wx = [k(dx + 1), k(dx), k(1 - dx), k(2 - dx)]
    wy = [k(dy + 1), k(dy), k(1 - dy), k(2 - dy)]
    x0, y0 = x0.long(), y0.long()
    out = 0
    for i in range(4):
        yi = (y0 - 1 + i).clamp(0, hh - 1)
        row = 0
        for j in range(4):
            row = row + wx[j] * x[:, :, yi, (x0 - 1 + j).clamp(0, ww - 1)]
        out = out + wy[i] * row
    return out


def _rotate_matrix(deg, w, h):
    angle = -math.radians(deg)
    m = [round(math.cos(angle), 15), round(math.sin(angle), 15), 0.0,
         round(-math.sin(angle), 15), round(math.cos(angle), 15), 0.0]
    cx, cy = w / 2.0, h / 2.0
    m[2] = m[0] * -cx + m[1] * -cy + cx
    m[5] = m[3] * -cx + m[4] * -cy + cy
    return m


def apply_op(x, name, args, resample):
    """One timm RandAugment op on uint8 [N, 3, H, W] (every frame of one video, each on its own)."""
    from torchvision.transforms.v2 import functional as TF
    h, w = x.shape[-2:]
    if name == 'AutoContrast':
        return TF.autocontrast(x)
    if name == 'Equalize':
        return TF.equalize(x)
    if name == 'Invert':
        return TF.invert(x)
    if name == 'PosterizeIncreasing':
        bits = int(args[0])
        return x if bits >= 8 else TF.posterize(x, bits)
    if name == 'SolarizeIncreasing':
        return TF.solarize(x, float(args[0]))
    if name == 'SolarizeAdd':
        add = int(args[0])
        return torch.where(x < 128, (x.int() + add).clamp_(max=255).to(torch.uint8), x)
    if name == 'ColorIncreasing':
        return TF.adjust_saturation(x, args[0])
    if name == 'ContrastIncreasing':
        return TF.adjust_contrast(x, args[0])
    if name == 'BrightnessIncreasing':
        return TF.adjust_brightness(x, args[0])
    if name == 'SharpnessIncreasing':
        return TF.adjust_sharpness(x, args[0])
    if name == 'Rotate':
        return _affine(x, _rotate_matrix(args[0], w, h), resample)
    if name == 'ShearX':
        return _affine(x, (1, args[0], 0, 0, 1, 0), resample)
    if name == 'ShearY':
        return _affine(x, (1, 0, 0, args[0], 1, 0), resample)
    if name == 'TranslateXRel':
        return _affine(x, (1, 0, args[0] * w, 0, 1, 0), resample)
    if name == 'TranslateYRel':
        return _affine(x, (1, 0, 0, 0, 1, args[0] * h), resample)
    raise ValueError(name)


def apply_plan(x, plan):
    for name, args, resample in plan:
        x = apply_op(x, name, args, resample)
    return x


def decode(blobs, device):
    """JPEG bytes (list of np.uint8 arrays) -> list of uint8 [3, H, W] on the device (nvjpeg on CUDA)."""
    from torchvision.io import decode_jpeg, ImageReadMode
    ts = [torch.from_numpy(np.asarray(b, dtype=np.uint8)) for b in blobs]
    return decode_jpeg(ts, mode=ImageReadMode.RGB, device=device)


def frames_tensor(frames, device):
    """Decoded frames (list of [3, H, W] tensors or one uint8 numpy [U, H, W, 3]) -> uint8 [U, 3, H, W]."""
    if isinstance(frames, np.ndarray):
        return torch.from_numpy(frames).to(device, non_blocking=True).permute(0, 3, 1, 2)
    if torch.is_tensor(frames):                  # uint8 [U, H, W, 3] from a worker (shared memory)
        return frames.to(device, non_blocking=True).permute(0, 3, 1, 2)
    return torch.stack(list(frames))


def _resize(x, mode):
    """uint8 [N, 3, h, w] -> uint8 [N, 3, RES, RES], antialiased (PIL-style support), rounded as PIL."""
    y = F.interpolate(x.float(), size=(RES, RES), mode=mode, antialias=True, align_corners=False)
    return y.round_().clamp_(0, 255).to(torch.uint8)


def train_view(u, crop, plan):
    """uint8 [U, 3, H, W] unique frames -> RandomResizedCrop to RES (bilinear antialias) -> the RandAugment plan."""
    top, left, h, w = crop
    return apply_plan(_resize(u[..., top:top + h, left:left + w], 'bilinear'), plan)


def test_view(u):
    """uint8 [U, 3, H, W] -> largest centre square, bicubic antialias resize to RES."""
    h, w = u.shape[-2:]
    s = min(w, h)
    top, left = (h - s) // 2, (w - s) // 2
    return _resize(u[..., top:top + s, left:left + s], 'bicubic')


def to_clips(v, idx):
    """uint8 [U, 3, RES, RES] unique frames + idx [S][T] (positions in U) -> uint8 [S, 3, T, RES, RES]."""
    ii = torch.as_tensor(idx, device=v.device)
    return v[ii.flatten()].view(ii.shape[0], ii.shape[1], 3, RES, RES).permute(0, 2, 1, 3, 4)


def collate_list(batch):
    return [b for b in batch if b is not None]


def gpu_batch_ref(items, train, device='cuda'):
    """The per-video reference of gpu_batch (one op call per video; the first v3 draft, kept for parity tests).
    Loader items -> (uint8 [B, S, 3, T, RES, RES] on the device, labels [B], erase boxes [B, 5] or None).
    An item: dict(kind='jpeg' | 'frames', data=list of JPEG byte arrays | uint8 [U, H, W, 3], idx=[S][T],
    y=label, crop=(top, left, h, w), plan=[...], box=tensor(5)) (crop/plan/box only in training)."""
    blobs = [b for it in items if it['kind'] == 'jpeg' for b in it['data']]
    dec = iter(decode(blobs, device)) if blobs else None
    xs = []
    for it in items:
        if it['kind'] == 'jpeg':
            u = torch.stack([next(dec) for _ in it['data']])
        else:
            u = frames_tensor(it['data'], device)
        v = train_view(u, it['crop'], it['plan']) if train else test_view(u)
        xs.append(to_clips(v, it['idx']))
    x = torch.stack(xs)
    y = torch.tensor([it['y'] for it in items], dtype=torch.long)
    boxes = torch.stack([it['box'] for it in items]) if train else None
    return x, y, boxes


# ------------------------------------------------------------------ batched (2026-12-04)
def _frames_param(vals, counts, dtype, device):
    """One value per video -> a per-frame tensor [N, 1, 1, 1] (videos' frames in order)."""
    return torch.tensor([v for v, c in zip(vals, counts) for _ in range(c)], dtype=dtype, device=device).view(-1, 1, 1, 1)


def _blend_t(img1, img2, ratio, om):
    """torchvision _blend with a per-frame ratio: img1 * r + img2 * (1 - r), clamped, cast to uint8."""
    return img1.mul(ratio).add_(img2 * om).clamp_(0, 255).to(torch.uint8)


def _gray_floor(x):
    r, g, b = x.unbind(dim=-3)
    return r.mul(0.2989).add_(g, alpha=0.587).add_(b, alpha=0.114).unsqueeze(-3).floor_()


def _affine_t(x, mats, counts, resample):
    """_affine with one matrix per video. mats: list of 6-tuples (python floats)."""
    n, _, h, w = x.shape
    m = [_frames_param([mm[i] for mm in mats], counts, torch.float32, x.device).view(-1, 1, 1) for i in range(6)]
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=torch.float32) + 0.5,
                            torch.arange(w, device=x.device, dtype=torch.float32) + 0.5, indexing='ij')
    u = m[0] * xs + m[1] * ys + m[2]
    v = m[3] * xs + m[4] * ys + m[5]
    inside = ((u >= 0) & (u < w) & (v >= 0) & (v < h))[:, None]
    if resample == 'bicubic':
        img = _bicubic_t(x.float(), u, v)
    else:
        grid = torch.stack((2 * u / w - 1, 2 * v / h - 1), -1)
        img = F.grid_sample(x.float(), grid, mode=resample, padding_mode='border', align_corners=False)
    fill = torch.tensor(FILL, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    return torch.where(inside, img, fill).round_().clamp_(0, 255).to(torch.uint8)


def _bicubic_t(x, u, v, a=-1.0):
    """_bicubic with per-frame source points u, v [N, h, w]."""
    hh, ww = x.shape[-2:]
    xs, ys = u - 0.5, v - 0.5
    x0, y0 = xs.floor(), ys.floor()
    dx, dy = (xs - x0)[:, None], (ys - y0)[:, None]

    def k(t):
        t = t.abs()
        return torch.where(t <= 1, ((a + 2) * t - (a + 3)) * t * t + 1,
                           torch.where(t < 2, ((a * t - 5 * a) * t + 8 * a) * t - 4 * a, torch.zeros_like(t)))
    wx = [k(dx + 1), k(dx), k(1 - dx), k(2 - dx)]
    wy = [k(dy + 1), k(dy), k(1 - dy), k(2 - dy)]
    x0, y0 = x0.long(), y0.long()
    ni = torch.arange(len(x), device=x.device).view(-1, 1, 1)
    out = 0
    for i in range(4):
        yi = (y0 - 1 + i).clamp(0, hh - 1)
        row = 0
        for j in range(4):
            row = row + wx[j] * x[ni, :, yi, (x0 - 1 + j).clamp(0, ww - 1)].permute(0, 3, 1, 2)
        out = out + wy[i] * row
    return out


def apply_op_t(x, name, args, counts, resample):
    """One RandAugment op on the frames of several videos at once (x uint8 [N, 3, H, W], N = sum(counts)),
    args: one tuple per video. Same arithmetic as apply_op per element."""
    from torchvision.transforms.v2 import functional as TF
    h, w = x.shape[-2:]
    dev = x.device
    if name in ('AutoContrast', 'Equalize', 'Invert'):          # per-image ops already
        return apply_op(x, name, (), None)
    if name == 'PosterizeIncreasing':
        masks = [255 if int(a[0]) >= 8 else ((1 << int(a[0])) - 1) << (8 - int(a[0])) for a in args]
        return x & _frames_param(masks, counts, torch.uint8, dev)
    if name == 'SolarizeIncreasing':
        thr = _frames_param([float(a[0]) for a in args], counts, torch.float32, dev)
        return torch.where(x >= thr, x.bitwise_not(), x)
    if name == 'SolarizeAdd':
        add = _frames_param([int(a[0]) for a in args], counts, torch.int32, dev)
        return torch.where(x < 128, (x.int() + add).clamp_(max=255).to(torch.uint8), x)
    if name in ('ColorIncreasing', 'ContrastIncreasing', 'BrightnessIncreasing'):
        r = _frames_param([float(a[0]) for a in args], counts, torch.float32, dev)
        if name == 'BrightnessIncreasing':
            return x.mul(r).clamp_(0, 255).to(torch.uint8)
        om = _frames_param([1.0 - float(a[0]) for a in args], counts, torch.float32, dev)
        g = _gray_floor(x)
        if name == 'ContrastIncreasing':
            g = g.mean(dim=(-3, -2, -1), keepdim=True)
        return _blend_t(x, g, r, om)
    if name == 'SharpnessIncreasing':
        om = _frames_param([1.0 - float(a[0]) for a in args], counts, torch.float32, dev)
        k = 1.0 / 13.0, 5.0 / 13.0
        kernel = torch.tensor([[k[0]] * 3, [k[0], k[1], k[0]], [k[0]] * 3], dtype=torch.float32, device=dev).expand(3, 1, 3, 3)
        out = x.to(torch.float32, copy=True)
        blur = F.conv2d(out, kernel, groups=3).round_()
        view = out[..., 1:-1, 1:-1]
        view.add_(blur.sub_(view) * om)
        return out.clamp_(0, 255).to(torch.uint8)
    if name == 'Rotate':
        return _affine_t(x, [_rotate_matrix(a[0], w, h) for a in args], counts, resample)
    if name == 'ShearX':
        return _affine_t(x, [(1, a[0], 0, 0, 1, 0) for a in args], counts, resample)
    if name == 'ShearY':
        return _affine_t(x, [(1, 0, 0, a[0], 1, 0) for a in args], counts, resample)
    if name == 'TranslateXRel':
        return _affine_t(x, [(1, 0, a[0] * w, 0, 1, 0) for a in args], counts, resample)
    if name == 'TranslateYRel':
        return _affine_t(x, [(1, 0, 0, 0, 1, a[0] * h) for a in args], counts, resample)
    raise ValueError(name)


def apply_plans_t(v, counts, plans):
    """Every video's RandAugment plan, slot by slot: at slot k the videos whose k-th op (and resampling filter)
    match are processed together; each video still gets its ops in its own order."""
    starts = np.concatenate([[0], np.cumsum(counts)])
    for k in range(max((len(p) for p in plans), default=0)):
        groups = {}
        for i, p in enumerate(plans):
            if k < len(p):
                groups.setdefault((p[k][0], p[k][2]), []).append(i)
        for (name, resample), vids in groups.items():
            idx = torch.as_tensor(np.concatenate([np.arange(starts[i], starts[i + 1]) for i in vids]), device=v.device)
            v[idx] = apply_op_t(v[idx], name, [plans[i][k][1] for i in vids], [counts[i] for i in vids], resample)
    return v


def gpu_batch(items, train, device='cuda'):
    """Loader items -> (uint8 [B, S, 3, T, RES, RES] on the device, labels [B], erase boxes [B, 5] or None), with
    the work batched across videos (2026-12-04): crop + resize per video into one buffer, one rounding pass,
    RandAugment by op group (apply_plans_t), one gather for the clips. gpu_batch_ref is the per-video version.
    An item: dict(kind='frames' | 'jpeg', data=uint8 [U, H, W, 3] tensor/array | JPEG byte arrays, idx=[S][T],
    y=label, crop=(top, left, h, w), plan=[...], box=tensor(5)) (crop/plan/box only in training)."""
    blobs = [b for it in items if it['kind'] == 'jpeg' for b in it['data']]
    dec = iter(decode(blobs, device)) if blobs else None
    fl, counts = [], []
    for it in items:
        u = torch.stack([next(dec) for _ in it['data']]) if it['kind'] == 'jpeg' else frames_tensor(it['data'], device)
        if train:
            top, left, h, w = it['crop']
            src, mode = u[..., top:top + h, left:left + w], 'bilinear'
        else:
            hh, ww = u.shape[-2:]
            s = min(ww, hh)
            src, mode = u[..., (hh - s) // 2:(hh - s) // 2 + s, (ww - s) // 2:(ww - s) // 2 + s], 'bicubic'
        fl.append(F.interpolate(src.float(), size=(RES, RES), mode=mode, antialias=True, align_corners=False))
        counts.append(len(u))
    v = torch.cat(fl).round_().clamp_(0, 255).to(torch.uint8)
    del fl
    if train:
        v = apply_plans_t(v, counts, [it['plan'] for it in items])
    starts = np.concatenate([[0], np.cumsum(counts)])
    gi = torch.as_tensor(np.concatenate([np.asarray(it['idx']).ravel() + starts[b] for b, it in enumerate(items)]), device=v.device)
    s_, t_ = np.asarray(items[0]['idx']).shape
    x = v[gi].view(len(items), s_, t_, 3, RES, RES).permute(0, 1, 3, 2, 4, 5)
    y = torch.tensor([it['y'] for it in items], dtype=torch.long)
    boxes = torch.stack([it['box'] for it in items]) if train else None
    return x, y, boxes
