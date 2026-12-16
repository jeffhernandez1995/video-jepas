"""Frame-per-row Lance store for Kinetics clips, LeVJEPA's convention.

Same schema and conventions as LeVJEPA's build_lance_walking_tours.py, which
its loader (third_party/LeVJEPA/data/loader.py) reads unchanged: rows
(episode_idx, step_idx, frame, h, w, label), stored at 15 fps, short edge 384,
JPEG quality 90, one episode per Kinetics clip of up to 128 stored frames
(8.5 s of the 10 s clip; training samples 16 frames at stride 2 = 7.5 fps).
That matches the published K710 frame-Lance derivative (128 rows per clip,
short edge 384, JPEG 90). Decoding uses PyAV instead of decord.

  python scripts/range/build_lance_kinetics.py \
      --csv /scratch/CLUSTER_USER/datasets/k710/train_20pct.csv \
      --out /scratch/CLUSTER_USER/datasets/k710/train_20pct.lance --workers 24

Resumable in the sense that a finished store is never overwritten; a partial
build must be deleted and restarted (Lance writes are transactional per batch).

Every build also writes <out>.episodes.json: per stored episode its source path, label, raw frame
count, frame stride, container fps and first row, which is what a reader needs to find a video.

Probe stores (scripts/natural/probe_wholevideo.py --store) keep the whole video on the probe's own
frame grid, every round(fps / 7.5)-th raw frame from the first, at short edge 256, JPEG 85, bicubic
(the 256-px training stores' settings):
  python scripts/range/build_lance_kinetics.py --k400 val --out /scratch/CLUSTER_USER/datasets/k400_wv/val.lance \
      --fps 7.5 --max-frames 0 --short-edge 256 --jpeg-q 85 --bicubic --min-rows 1 --workers 24
"""
import argparse
import csv
import io
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

SHORT_EDGE = 384
JPEG_Q = 90
TARGET_FPS = 15.0
EP_LEN = 128


def encode_clip(task):
    """Decode one clip with PyAV, keep every round(fps / target)-th frame, resize, JPEG-encode.
    Returns (ep_idx, label, frames or None, meta: raw frame count, stride, fps)."""
    import av
    from PIL import Image
    ep_idx, path, label, o = task
    try:
        out = []
        n = 0
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'AUTO'
            fps = float(stream.average_rate or stream.guessed_rate or 30)
            stride = max(1, round(fps / o['fps']))
            for i, frame in enumerate(container.decode(stream)):
                n = i + 1
                if i % stride:
                    continue
                if o['max_frames'] and len(out) >= o['max_frames']:
                    break
                img = frame.to_image()
                w, h = img.size
                se = o['short_edge']
                if h < w:
                    nh, nw = se, round(w * se / h)
                else:
                    nh, nw = round(h * se / w), se
                img = (img.resize((nw, nh), Image.BICUBIC, reducing_gap=3.0) if o['bicubic']
                       else img.resize((nw, nh), Image.BILINEAR))
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=o['jpeg_q'])
                out.append((len(out), buf.getvalue(), nh, nw))
        return ep_idx, label, out, dict(total=n, stride=stride, fps=fps)
    except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the build
        print(f'  clip {ep_idx} {path} failed: {exc}', flush=True)
        return ep_idx, label, None, None


def main():
    import lance
    import pyarrow as pa
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--csv', help='columns path, k710_label')
    src.add_argument('--k400', choices=['train', 'val'], help='the K400 split the probes use (probe_vjepa.k400_items)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    ap.add_argument('--min-rows', type=int, default=32, help='drop clips shorter than a 16x2 clip span')
    ap.add_argument('--fps', type=float, default=TARGET_FPS, help='keep every round(fps / this)-th frame')
    ap.add_argument('--max-frames', type=int, default=EP_LEN, help='stored frames per clip; 0 = the whole clip')
    ap.add_argument('--short-edge', type=int, default=SHORT_EDGE)
    ap.add_argument('--jpeg-q', type=int, default=JPEG_Q)
    ap.add_argument('--bicubic', action='store_true', help='bicubic resize (the 256-px stores) instead of bilinear')
    ap.add_argument('--sample', type=int, default=0, help='benchmark: a seeded random subset of this many clips')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; delete it to rebuild')
    o = dict(fps=a.fps, max_frames=a.max_frames, short_edge=a.short_edge, jpeg_q=a.jpeg_q, bicubic=a.bicubic)
    if a.csv:
        with open(a.csv, newline='') as f:
            pairs = [(r['path'], int(r['k710_label'])) for r in csv.DictReader(f)]
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'natural'))
        import probe_vjepa as pv
        pairs = [(str(p), y) for p, y in pv.k400_items(a.k400)]
    if a.sample:
        import random
        pairs = sorted(random.Random(0).sample(pairs, a.sample))
    tasks = [(i, p, y, o) for i, (p, y) in enumerate(pairs)]
    print(f'{len(tasks)} clips from {a.csv or "k400 " + a.k400}, {o}', flush=True)
    schema = pa.schema([
        pa.field('episode_idx', pa.int32()), pa.field('step_idx', pa.int32()),
        pa.field('frame', pa.binary()), pa.field('h', pa.int16()),
        pa.field('w', pa.int16()), pa.field('label', pa.int16()),
    ])
    t0 = time.time()
    written = dict(eps=0, rows=0, failed=0, short=0)
    episodes = []

    def batches():
        ep = 0
        with get_context('spawn').Pool(a.workers) as pool:
            for i, label, frames, meta in pool.imap(encode_clip, tasks, chunksize=4):
                if frames is None:
                    written['failed'] += 1; continue
                if len(frames) < a.min_rows:
                    written['short'] += 1; continue
                episodes.append(dict(path=tasks[i][1], label=label, row=written['rows'], n=len(frames), **meta))
                written['eps'] += 1; written['rows'] += len(frames)
                yield pa.RecordBatch.from_arrays([
                    pa.array([ep] * len(frames), type=pa.int32()),
                    pa.array([s for s, _, _, _ in frames], type=pa.int32()),
                    pa.array([b for _, b, _, _ in frames], type=pa.binary()),
                    pa.array([h for _, _, h, _ in frames], type=pa.int16()),
                    pa.array([w for _, _, _, w in frames], type=pa.int16()),
                    pa.array([label] * len(frames), type=pa.int16()),
                ], schema=schema)
                ep += 1
                if written['eps'] % 500 == 0:
                    el = time.time() - t0; rate = written['eps'] / el
                    print(f"  {written['eps']}/{len(tasks)} clips, {written['rows']/1e6:.2f}M rows, "
                          f"{rate:.2f} clip/s, eta {(len(tasks)-written['eps'])/rate/60:.0f} min", flush=True)

    lance.write_dataset(batches(), str(out), schema=schema, mode='create')
    ds = lance.dataset(str(out))
    print(f"wrote {out}: {written} in {(time.time()-t0)/60:.1f} min; store rows {ds.count_rows()}", flush=True)
    assert ds.count_rows() == written['rows']
    Path(str(out) + '.episodes.json').write_text(json.dumps(episodes) + '\n')
    Path(str(out) + '.stats.json').write_text(json.dumps(dict(written, clips=len(tasks), csv=a.csv, k400=a.k400, **o,
                                                              minutes=round((time.time() - t0) / 60, 1))) + '\n')


if __name__ == '__main__':
    sys.exit(main())
