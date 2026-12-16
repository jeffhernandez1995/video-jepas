"""Equivalence checks of the whole-video v3 GPU pipeline (gpu_video_aug.py) against v2's CPU path (2026-12-03).

  sampling   with the generators in the same state, v2's RandAugment draw (same_sample over a frame list)
             and the recorded plan replayed with timm's own PIL ops give identical pixels (the plan is the
             same draw), over many draws
  ops        each RandAugment op, timm PIL vs the tensor op on the same 224 frames, over the magnitude range
  decode     PIL (libjpeg-turbo) vs torchvision decode_jpeg on --device (nvjpeg on CUDA)
  views      test view (centre square, bicubic) and train crop (bilinear) from the same decoded pixels
  features   --checkpoint: K400 val videos (--videos, 8 clips x 8 frames): v2 input vs v3 input (decoded with
             --decode: 'pil' in the worker as v2, the v3 protocol since 2026-12-04, or 'nvjpeg'), cosine / relative
             L2 of the normalized inputs and of the encoder tokens, for the test view and for the train view with a
             shared crop and RandAugment plan (v2: PIL resized_crop + timm's PIL ops replaying the plan)
  batched    (2026-12-04) gpu_batch (ops batched across videos) vs gpu_batch_ref (per video) on the same training
             and test items, K400 and SSv2: exact-equality fraction, max and mean |diff|
Prints one JSON per section and writes them all to --out.
"""
import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_video_aug as ga  # noqa: E402
import probe_wholevideo as pw  # noqa: E402


def stats(a, b):
    d = (a.astype(np.int32) - b.astype(np.int32))
    return dict(mean_abs=float(np.abs(d).mean()), max_abs=int(np.abs(d).max()), frac_gt2=float((np.abs(d) > 2).mean()))


def pil_to_np(im):
    return np.asarray(im.convert('RGB'), dtype=np.uint8)


def t_to_np(t):
    return t.permute(1, 2, 0).cpu().numpy() if t.dim() == 3 else t.permute(0, 2, 3, 1).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', type=Path, default=Path('/scratch/CLUSTER_USER/datasets/k400_wv'))
    p.add_argument('--device', default='cpu')
    p.add_argument('--videos', type=int, default=200)
    p.add_argument('--draws', type=int, default=300)
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--decode', choices=('pil', 'nvjpeg'), default='pil')
    p.add_argument('--batched-videos', type=int, default=64)
    a = p.parse_args()
    from PIL import Image
    from timm.data import auto_augment as aa
    from torchvision.transforms import RandomResizedCrop
    from torchvision.transforms.functional import resized_crop
    res = {}
    rd = pw.FrameStore(a.store / 'val.lance')
    import lance
    ds = lance.dataset(str(a.store / 'val.lance'))
    paths = sorted(rd.eps)
    pick = [paths[i] for i in np.random.default_rng(0).choice(len(paths), a.videos, replace=False)]

    # one middle stored frame per video, as JPEG bytes
    blobs = []
    for path in pick:
        row, n = rd.eps[path][0], rd.eps[path][1]
        blobs.append(np.frombuffer(ds.take([row + n // 2], columns=['frame']).column('frame').to_pylist()[0], np.uint8))
    pil = [Image.open(io.BytesIO(b.tobytes())).convert('RGB') for b in blobs]

    # decode
    dev = ga.decode(blobs, a.device)
    dd = [stats(pil_to_np(im), t_to_np(t)) for im, t in zip(pil, dev)]
    res['decode'] = {k: float(np.mean([d[k] for d in dd])) for k in dd[0]} | dict(device=a.device, n=len(dd))
    print('decode', json.dumps(res['decode']), flush=True)

    # views from the same (PIL-decoded) pixels
    tv, cv = [], []
    rng = random.Random(0)
    for im in pil:
        u = torch.from_numpy(pil_to_np(im)).permute(2, 0, 1)[None].to(a.device)
        w, h = im.size; s = min(w, h); box = ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)
        tv.append(stats(pil_to_np(im.crop(box).resize((pw.RES, pw.RES), Image.BICUBIC)), t_to_np(ga.test_view(u)[0])))
        torch.manual_seed(rng.randrange(10 ** 6))
        top, left, ch, cw = RandomResizedCrop.get_params(im, (.4, 1.), (3 / 4, 4 / 3))
        ref = pil_to_np(resized_crop(im, top, left, ch, cw, [pw.RES, pw.RES], antialias=True))
        cv.append(stats(ref, t_to_np(ga.train_view(u, (top, left, ch, cw), [])[0])))
    res['test_view'] = {k: float(np.mean([d[k] for d in tv])) for k in tv[0]}
    res['train_crop'] = {k: float(np.mean([d[k] for d in cv])) for k in cv[0]}
    print('test_view', json.dumps(res['test_view']), '\ntrain_crop', json.dumps(res['train_crop']), flush=True)

    # sampling: v2 draw == recorded plan replayed with timm's PIL ops
    hp = dict(translate_const=int(pw.RES * .45), img_mean=(124, 116, 104))
    ra_v2 = aa.rand_augment_transform('rand-m7-n4-mstd0.5-inc1', dict(hp))
    rec = ga.plan_recorder(aa.rand_augment_transform('rand-m7-n4-mstd0.5-inc1', dict(hp)))
    crops = [im.crop(((im.size[0] - 224) // 2, 0, (im.size[0] - 224) // 2 + 224, 224)) for im in pil[:20]]
    same, ops_seen = 0, {}
    random.seed(1); np.random.seed(1)
    for i in range(a.draws):
        frames = crops[i % len(crops):i % len(crops) + 2] or crops[:2]
        st = (random.getstate(), np.random.get_state())
        out_v2 = pw.same_sample(ra_v2, frames)
        random.setstate(st[0]); np.random.set_state(st[1])
        plan = rec()
        after_v2 = (random.getstate(), np.random.get_state()[1].copy())
        replay = []
        for f in frames:
            g = f
            for name, args, resample in plan:
                kw = dict(fillcolor=hp['img_mean'])
                if resample:
                    kw['resample'] = Image.BICUBIC if resample == 'bicubic' else Image.BILINEAR
                g = aa.NAME_TO_OP[name](g, *args, **kw) if name not in ga.GEOMETRIC else _pil_geo(aa, name, g, args, kw)
            replay.append(g)
        same += all(np.array_equal(pil_to_np(x), pil_to_np(y)) for x, y in zip(out_v2, replay))
        for name, _, _ in plan:
            ops_seen[name] = ops_seen.get(name, 0) + 1
    res['sampling'] = dict(draws=a.draws, identical=same, ops_seen=ops_seen)
    print('sampling', json.dumps(res['sampling']), flush=True)

    # ops: timm PIL op vs tensor op, same input and arguments
    per = {}
    torch_frames = torch.stack([torch.from_numpy(pil_to_np(c)).permute(2, 0, 1) for c in crops]).to(a.device)
    for name in aa._RAND_INCREASING_TRANSFORMS:
        op = aa.AugmentOp(name, prob=1.0, magnitude=7, hparams=dict(hp, magnitude_std=0.5))
        for mag_seed in range(5):
            random.seed(100 + mag_seed)
            plan = ga.plan_recorder(aa.RandAugment([op], num_layers=1))()
            nm, args, resample = plan[0]
            kw = dict(fillcolor=hp['img_mean'])
            if resample:
                kw['resample'] = Image.BICUBIC if resample == 'bicubic' else Image.BILINEAR
            ref = np.stack([pil_to_np(aa.NAME_TO_OP[nm](c, *args, **kw) if nm not in ga.GEOMETRIC else _pil_geo(aa, nm, c, args, kw))
                            for c in crops])
            got = t_to_np(ga.apply_op(torch_frames, nm, args, resample))
            s = stats(ref, got)
            per.setdefault(name, []).append(dict(args=args, resample=resample, **s))
    res['ops'] = {k: dict(mean_abs=float(np.mean([d['mean_abs'] for d in v])), max_abs=int(max(d['max_abs'] for d in v)),
                          frac_gt2=float(np.mean([d['frac_gt2'] for d in v])), cases=v) for k, v in per.items()}
    for k, v in res['ops'].items():
        print(f"op {k:22s} mean_abs {v['mean_abs']:.3f} max_abs {v['max_abs']:3d} frac>2 {v['frac_gt2']:.4f}", flush=True)

    if a.device != 'cpu':
        res['batched'] = batched(a)
        print('batched', json.dumps(res['batched']), flush=True)
    if a.checkpoint:
        res['features'] = features(a, pick, rd)
        print('features', json.dumps(res['features']), flush=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


def _pil_geo(aa, name, img, args, kw):
    """timm's geometric ops with a fixed resampling filter (timm draws it inside the op)."""
    fn = aa.NAME_TO_OP[name]
    orig = aa._check_args_tf
    aa._check_args_tf = lambda kwargs: None
    try:
        return fn(img, *args, **kw)
    finally:
        aa._check_args_tf = orig


def batched(a):
    """gpu_batch vs gpu_batch_ref on the same items (training draws and test views), K400 (store, a.decode) and SSv2."""
    out = {}
    for ds in ('k400', 'ssv2'):
        cfg = pw.DATA[ds]
        items = cfg['train']()
        pick = [items[i] for i in np.random.default_rng(5).choice(len(items), a.batched_videos, replace=False)]
        rd = pw.FrameStore(a.store / 'train.lance') if ds == 'k400' else pw.decode_clips
        if ds == 'k400':
            rd.decode = a.decode
        random.seed(3); np.random.seed(3); torch.manual_seed(3)
        tr = pw.WholeVideoTrainV3(pick, cfg['clips'], 8, cfg['step'], rd)
        te = pw.WholeVideoTestV3(pick, cfg['clips'], 8, cfg['step'], rd)
        r = {}
        for name, its, train in (('train', [tr[i] for i in range(len(pick))], True), ('test', [x for x in (te[i] for i in range(len(pick))) if x], False)):
            got, ref = [], []
            for k in range(0, len(its), 16):
                got.append(ga.gpu_batch(its[k:k + 16], train, a.device)[0].cpu())
                ref.append(ga.gpu_batch_ref(its[k:k + 16], train, a.device)[0].cpu())
            g, f = torch.cat(got), torch.cat(ref)
            d = (g.int() - f.int()).abs()
            r[name] = dict(equal_frac=float((d == 0).float().mean()), max_abs=int(d.max()), mean_abs=float(d.float().mean()),
                           videos=len(its), plans_ops=sum(len(it.get('plan', [])) for it in its))
        out[ds] = r
    return out


def _pil_train_frames(frames, crop, plan, hp):
    """v2's training view of decoded frames with a given crop box and RandAugment plan: PIL resized_crop
    (bilinear, antialias) then timm's PIL ops in plan order. frames uint8 [U, H, W, 3] -> uint8 [U, 3, RES, RES]."""
    from PIL import Image
    from timm.data import auto_augment as aa
    from torchvision.transforms.functional import resized_crop
    top, left, h, w = crop
    out = []
    for f in frames:
        g = resized_crop(Image.fromarray(f), top, left, h, w, [pw.RES, pw.RES], antialias=True)
        for name, args, resample in plan:
            kw = dict(fillcolor=hp['img_mean'])
            if resample:
                kw['resample'] = Image.BICUBIC if resample == 'bicubic' else Image.BILINEAR
            g = aa.NAME_TO_OP[name](g, *args, **kw) if name not in ga.GEOMETRIC else _pil_geo(aa, name, g, args, kw)
        out.append(torch.from_numpy(pil_to_np(g)).permute(2, 0, 1))
    return torch.stack(out)


@torch.no_grad()
def features(a, pick, rd):
    from eval_checkpoint import LOADERS
    import probe_vjepa as pv
    enc, info = LOADERS['nlp'](a.checkpoint)
    enc = enc.to(a.device).eval()
    pv.HAS_CLS = True
    cfg = pw.DATA['k400']
    rd.decode = a.decode
    te = pw.WholeVideoTest([(p, 0) for p in pick], cfg['clips'], 8, cfg['step'], rd)
    trv3 = pw.WholeVideoTrainV3([(p, 0) for p in pick], cfg['clips'], 8, cfg['step'], rd)
    hp = dict(translate_const=int(pw.RES * .45), img_mean=(124, 116, 104))
    keys = ('input_cos', 'input_rel_l2', 'token_cos', 'token_rel_l2')
    out = {f'{v}_{k}': [] for v in ('test', 'train') for k in keys} | dict(t_v2=0., t_v3=0.)

    def comp(view, x2, x3):
        p2, p3 = pw.prep(x2.to(a.device)), pw.prep(x3)
        out[f'{view}_input_cos'].append(float(torch.nn.functional.cosine_similarity(p2.flatten(), p3.flatten(), dim=0)))
        out[f'{view}_input_rel_l2'].append(float((p2 - p3).norm() / p2.norm()))
        k2, k3 = pv.encode(enc, p2), pv.encode(enc, p3)
        out[f'{view}_token_cos'].append(float(torch.nn.functional.cosine_similarity(k2.float(), k3.float(), dim=-1).mean()))
        out[f'{view}_token_rel_l2'].append(float((k2.float() - k3.float()).norm() / k2.float().norm()))
    random.seed(11); np.random.seed(11); torch.manual_seed(11)
    for i, path in enumerate(pick):
        t0 = time.time()
        x2 = te[i][0][None]                                         # uint8 [1, S, 3, T, H, W] (v2: PIL path)
        t1 = time.time()
        item = pw.store_raw(rd, path, cfg['clips'], 8, cfg['step']) | dict(y=0)   # exactly what a v3 worker sends
        x3, _, _ = ga.gpu_batch([item], train=False, device=a.device)
        torch.cuda.synchronize() if a.device != 'cpu' else None
        out['t_v2'] += t1 - t0; out['t_v3'] += time.time() - t1
        comp('test', x2, x3)
        it = trv3[i]                                                 # v3 training item: crop, plan, box drawn as v2
        frames = (it['data'].numpy() if torch.is_tensor(it['data']) else
                  np.stack([t_to_np(t) for t in ga.decode(it['data'], 'cpu')]))
        u2 = _pil_train_frames(frames, it['crop'], it['plan'], hp)
        x2t = ga.to_clips(u2, it['idx'])[None]
        x3t, _, _ = ga.gpu_batch([it], train=True, device=a.device)
        comp('train', x2t, x3t)
    res = {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in out.items()}
    return res | dict(n=len(pick), decode=a.decode, test_token_cos_min=float(np.min(out['test_token_cos'])),
                      train_token_cos_min=float(np.min(out['train_token_cos'])), checkpoint=a.checkpoint)

if __name__ == '__main__':
    main()
