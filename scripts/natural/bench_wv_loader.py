"""CPU cost per video of the whole-video probe's input pipeline (2026-12-03 speed work), one process, no GPU.

K400 from the frame store (the --store path of probe_wholevideo.py), train and test views, stage by stage:
read (lance take of the unique stored frames + PIL JPEG decode), crop/resize to 224, RandAugment (train),
to_clips (stack to uint8). SSv2 (raw video, decode_clips) as one stage plus the same test resize.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_wholevideo as pw  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', type=Path, default=Path('/scratch/CLUSTER_USER/datasets/k400_wv'))
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--v3', action='store_true', help='also the v3 worker cost and the GPU cost per video')
    a = p.parse_args()
    random.seed(0)
    cfg = pw.DATA['k400']
    items = cfg['train']()
    pick = [items[i] for i in np.random.default_rng(0).choice(len(items), a.n, replace=False)]
    rd = pw.FrameStore(a.store / 'train.lance')
    tr = pw.WholeVideoTrain(pick, cfg['clips'], 8, cfg['step'], rd)
    te = pw.WholeVideoTest(pick, cfg['clips'], 8, cfg['step'], rd)
    from torchvision.transforms import RandomResizedCrop
    from torchvision.transforms.functional import resized_crop
    t = dict(read=0., uniq_frames=0, crop=0., randaug=0., stack=0., test_total=0.)
    for path, y in pick:
        t0 = time.perf_counter()
        segs = rd(path, cfg['clips'], 8, cfg['step'])
        t1 = time.perf_counter(); t['read'] += t1 - t0
        if not segs:
            continue
        flat = [f for seg in segs for f in seg]
        uniq = list({id(f): f for f in flat}.values()); t['uniq_frames'] += len(uniq)
        top, left, h, w = RandomResizedCrop.get_params(flat[0], (.4, 1.), (3 / 4, 4 / 3))
        crops = {id(f): resized_crop(f, top, left, h, w, [pw.RES, pw.RES], antialias=True) for f in uniq}
        t2 = time.perf_counter(); t['crop'] += t2 - t1
        aug = dict(zip(crops, pw.same_sample(tr.ra, list(crops.values()))))
        t3 = time.perf_counter(); t['randaug'] += t3 - t2
        pw.to_clips([aug[id(f)] for f in flat], cfg['clips'], 8)
        t4 = time.perf_counter(); t['stack'] += t4 - t3
        te.items = [(path, y)]
        te[0]
        t['test_total'] += time.perf_counter() - t4
    n = len(pick)
    print({k: (round(v / n * 1000, 1) if k != 'uniq_frames' else round(v / n, 1)) for k, v in t.items()}, '(ms per video; uniq frames per video)')
    # SSv2 raw decode
    s = pw.DATA['ssv2']; sitems = s['train']()
    spick = [sitems[i] for i in np.random.default_rng(0).choice(len(sitems), a.n, replace=False)]
    t0 = time.perf_counter()
    for path, y in spick:
        pw.decode_clips(path, s['clips'], 8, s['step'])
    t1 = time.perf_counter()
    ste = pw.WholeVideoTest(spick, s['clips'], 8, s['step'])
    for i in range(len(spick)):
        ste[i]
    t2 = time.perf_counter()
    str_ = pw.WholeVideoTrain(spick, s['clips'], 8, s['step'])
    for i in range(len(spick)):
        str_[i]
    t3 = time.perf_counter()
    print(dict(ssv2_decode=round((t1 - t0) / n * 1000, 1), ssv2_test_item=round((t2 - t1) / n * 1000, 1),
               ssv2_train_item=round((t3 - t2) / n * 1000, 1)), '(ms per video)')


def v3_costs(n, store):
    """v3: CPU ms per item in the worker (read + parameter sampling), GPU ms per video (decode, crop/resize,
    RandAugment, clip assembly; train and test view), K400 from the store and SSv2 raw."""
    import torch
    import gpu_video_aug as ga
    out = {}
    for ds in ('k400', 'ssv2'):
        cfg = pw.DATA[ds]
        items = cfg['train']()
        pick = [items[i] for i in np.random.default_rng(0).choice(len(items), n, replace=False)]
        rd = pw.FrameStore(store / 'train.lance') if ds == 'k400' else pw.decode_clips
        tr = pw.WholeVideoTrainV3(pick, cfg['clips'], 8, cfg['step'], rd)
        te = pw.WholeVideoTestV3(pick, cfg['clips'], 8, cfg['step'], rd)
        t0 = time.perf_counter(); tri = [tr[i] for i in range(n)]; t1 = time.perf_counter()
        tei = [te[i] for i in range(n)]; t2 = time.perf_counter()
        r = dict(worker_train_ms=(t1 - t0) / n * 1000, worker_test_ms=(t2 - t1) / n * 1000)
        if torch.cuda.is_available():
            for name, its, train in (('gpu_train_ms', tri, True), ('gpu_test_ms', [x for x in tei if x], False)):
                ga.gpu_batch(its[:4], train)                       # warm-up
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for i in range(0, len(its), 8):
                    ga.gpu_batch(its[i:i + 8], train)
                torch.cuda.synchronize(); r[name] = (time.perf_counter() - t0) / len(its) * 1000
            r['gpu_peak_mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
        out[ds] = {k: round(v, 2) for k, v in r.items()}
        print('v3', ds, out[ds], '(ms per video)', flush=True)
    return out


if __name__ == '__main__':
    if '--v3-only' in sys.argv:
        sys.argv.remove('--v3-only')
        p = argparse.ArgumentParser(); p.add_argument('--store', type=Path, default=Path('/scratch/CLUSTER_USER/datasets/k400_wv'))
        p.add_argument('--n', type=int, default=40); a = p.parse_args()
        v3_costs(a.n, a.store)
        sys.exit()
    main()
