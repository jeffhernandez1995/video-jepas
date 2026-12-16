"""Tier-1 arms (2026-12-03): the 24-arm table (tier1_design.json, design_tier1.py) plus the two base replicates
and the two guard-only controls, as training settings for scripts/natural/train_nlp.py.

Common to every arm: ViT-T, K710-20%, the 240-epoch schedule stopped cleanly at e060 (--stop-epoch 60),
global batch 256, --compile, mask_ratio 0.9 with per-clip mask and crop seeding (clip_seeding), guard SIGReg,
calibration (200 unregularized steps) at scale 0.1 for gamma (and gamma_frame / straight_weight where the arm
has them), milestones every 15 epochs.
  Pool: the sampled pooled test of runs 1-3, 32,768 rows in total per step (coding_sample = 32,768 / world per
        rank), each target's own window (guard_from first_target).
  XClip / Frame / Clip / Tube / Split: across-clip tests over the 256 clips (n = 256), frames 2-15 for every
        target (guard_from frame2); XClip exhaustive (guard_full).
  Straightening on: weight calibrated like the guard (scale 0.1 x prediction gradient / term gradient).
  Teacher stop-grad: ema_mode off. Gate change: gate 'change' (top 10% by teacher-feature change).
  Targets: h1-2-4 horizons [1,2,4]; h1-2-4-8 horizons [1,2,4,8]; next-clip horizons [0], target_shift 16;
        h1-2-4+next-clip horizons [1,2,4], target_shift 16, next_clip_weight 1.
Base replicates: run 1's recipe (h1-2-4, Pool, EMA-MSE, no gate, EMA, no straightening) at seeds 1 and 2.
Guard-only: pred_weight 0, gamma 1 (no calibration; clipped every step), XClip (exhaustive) and Pool (sampled),
on h1-2-4's masked clips; no teacher or predictor pass.
  python tier1_arms.py [--world 4] [--json]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = {'h1-2-4': ('h124', ['horizons=[1,2,4]']),
          'h1-2-4-8': ('h1248', ['horizons=[1,2,4,8]']),
          'next-clip': ('next', ['horizons=[0]', 'target_shift=16']),
          'h1-2-4+next-clip': ('h124next', ['horizons=[1,2,4]', 'target_shift=16', 'next_clip_weight=1.0'])}
GUARD = {'Pool': [], 'XClip': ['guard_rows=xclip', 'guard_full=true', 'guard_from=frame2'],
         'Frame': ['guard_rows=frame_mean', 'guard_from=frame2'], 'Clip': ['guard_rows=clip', 'guard_from=frame2'],
         'Tube': ['guard_rows=tube', 'guard_from=frame2'], 'Split': ['guard_rows=split', 'guard_from=frame2']}
COMMON = ['mask_ratio=0.9', 'guard=sigreg', 'clip_seeding=true']


def arm_settings(a, world):
    """-> dict(name, arm (B/Q), set list, seed, calibrate, gamma, cost)."""
    tname, tset = TARGET[a['target']]
    s = COMMON + tset + GUARD[a['guard']]
    if a['guard'] == 'Pool':
        s.append(f'coding_sample={32768 // world}')
    if a.get('gate', 'none') == 'change':
        s.append('gate=change')
    if a.get('teacher', 'EMA') == 'stop-grad':
        s.append('ema_mode=off')
    if a.get('straight', 'off') == 'on':
        s.append('straight=on')
    loss = 'emabins' if a.get('loss') == 'EMA-Bins' else 'emamse'
    tags = [t for t, on in (('gch', a.get('gate') == 'change'), ('sg', a.get('teacher') == 'stop-grad'),
                            ('st', a.get('straight') == 'on')) if on]
    name = '_'.join([a['id'], loss, 'm90', tname, a['guard'].lower(), *tags, 'k710_vitt'])
    return dict(name=name, arm='Q' if loss == 'emabins' else 'B', set=s, seed=a.get('seed', 0), calibrate=True,
                gamma=None, cost=1.75 if a['target'] == 'h1-2-4+next-clip' else 1.0, design=a)


def all_arms(world=4):
    d = json.loads((HERE / 'tier1_design.json').read_text())
    arms = []
    base = dict(target='h1-2-4', guard='Pool', loss='EMA-MSE', gate='none', teacher='EMA', straight='off')
    for sd in (1, 2):
        arms.append(arm_settings(dict(base, id=f't1b{sd}', seed=sd), world))
    for g in ('XClip', 'Pool'):
        x = arm_settings(dict(base, guard=g, id='t1g'), world)
        x['set'] += ['pred_weight=0']
        x['name'] = x['name'].replace('_emamse_', '_guardonly_')
        x.update(calibrate=False, gamma=1.0, cost=0.6)
        arms.append(x)
    order = sorted(d['arms'], key=lambda r: (r['target'] == 'h1-2-4+next-clip', r['arm']))   # cheap targets first
    for r in order:
        arms.append(arm_settings(dict(r, id=f't1a{r["arm"]:02d}'), world))
    return arms


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--world', type=int, default=4)
    p.add_argument('--json', action='store_true')
    a = p.parse_args()
    arms = all_arms(a.world)
    if a.json:
        print(json.dumps(arms, indent=1))
    else:
        for x in arms:
            print(x['name'], x['arm'], x['seed'], 'cal' if x['calibrate'] else f"gamma={x['gamma']}", ' '.join(x['set']))
