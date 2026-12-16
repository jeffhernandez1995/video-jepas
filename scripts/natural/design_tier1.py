"""Tier-1 screening design (2026-12-03): 24 arms = temporal target (4) x guard form (6), one arm per cell, with
four two-level factors (loss, loss gate, teacher, straightening) assigned by a seeded search so that each is
2/2 within every guard level and 3/3 within every target level (column sums 2, row sums 3 of a 4 x 6 table)
and the factors are as balanced as possible against each other: pairwise level combinations close to 6 each,
then three-way combinations close to 3. Margins are kept exact by checkerboard swaps; the pairwise and
three-way imbalance is minimized by simulated annealing from many seeded starts.
  python design_tier1.py --out tier1_design.json
"""
import argparse
import itertools
import json
import math
import random
from pathlib import Path

TARGETS = ['h1-2-4', 'h1-2-4-8', 'next-clip', 'h1-2-4+next-clip']
GUARDS = ['Pool', 'XClip', 'Frame', 'Clip', 'Tube', 'Split']
FACTORS = dict(loss=('EMA-MSE', 'EMA-Bins'), gate=('none', 'change'), teacher=('EMA', 'stop-grad'),
               straight=('off', 'on'))
NT, NG, NF = len(TARGETS), len(GUARDS), len(FACTORS)


def random_margin_matrix(rng):
    """4 x 6 binary matrix with row sums 3 and column sums 2."""
    while True:
        cols = [rng.sample(range(NT), 2) for _ in range(NG)]
        m = [[0] * NG for _ in range(NT)]
        for g, rows in enumerate(cols):
            for t in rows:
                m[t][g] = 1
        if all(sum(r) == 3 for r in m):
            return m


def cost(ms):
    """Pairwise deviation from 6 per combination (weight 10), then three-way deviation from 3 (weight 1)."""
    cells = [(t, g) for t in range(NT) for g in range(NG)]
    c = 0.
    for a, b in itertools.combinations(range(NF), 2):
        cnt = [0] * 4
        for t, g in cells:
            cnt[2 * ms[a][t][g] + ms[b][t][g]] += 1
        c += 10 * sum((x - 6) ** 2 for x in cnt)
    for a, b, d in itertools.combinations(range(NF), 3):
        cnt = [0] * 8
        for t, g in cells:
            cnt[4 * ms[a][t][g] + 2 * ms[b][t][g] + ms[d][t][g]] += 1
        c += sum((x - 3) ** 2 for x in cnt)
    return c


def swap(m, rng):
    """A checkerboard swap (keeps every row and column sum), or None if the picked 2 x 2 does not allow it."""
    t1, t2 = rng.sample(range(NT), 2)
    g1, g2 = rng.sample(range(NG), 2)
    if m[t1][g1] == m[t2][g2] == 1 and m[t1][g2] == m[t2][g1] == 0 or \
            m[t1][g1] == m[t2][g2] == 0 and m[t1][g2] == m[t2][g1] == 1:
        for t, g in ((t1, g1), (t2, g2), (t1, g2), (t2, g1)):
            m[t][g] ^= 1
        return (t1, t2, g1, g2)
    return None


def anneal(seed, steps=20000):
    rng = random.Random(seed)
    ms = [random_margin_matrix(rng) for _ in range(NF)]
    cur = cost(ms); best, best_ms = cur, [[r[:] for r in m] for m in ms]
    for i in range(steps):
        temp = 20 * (1 - i / steps) + 0.01
        f = rng.randrange(NF)
        mv = swap(ms[f], rng)
        if mv is None:
            continue
        new = cost(ms)
        if new <= cur or rng.random() < math.exp((cur - new) / temp):
            cur = new
            if cur < best:
                best, best_ms = cur, [[r[:] for r in m] for m in ms]
        else:
            t1, t2, g1, g2 = mv
            for t, g in ((t1, g1), (t2, g2), (t1, g2), (t2, g1)):
                ms[f][t][g] ^= 1
    return best, best_ms


def report(ms):
    names = list(FACTORS)
    cells = [(t, g) for t in range(NT) for g in range(NG)]
    rep = dict(per_guard={}, per_target={}, pairwise={}, threeway_max_dev=0)
    for f, n in enumerate(names):
        rep['per_guard'][n] = [sum(ms[f][t][g] for t in range(NT)) for g in range(NG)]
        rep['per_target'][n] = [sum(ms[f][t]) for t in range(NT)]
    worst = 0
    for a, b in itertools.combinations(range(NF), 2):
        cnt = [0] * 4
        for t, g in cells:
            cnt[2 * ms[a][t][g] + ms[b][t][g]] += 1
        rep['pairwise'][f'{names[a]} x {names[b]}'] = cnt
        worst = max(worst, max(abs(x - 6) for x in cnt))
    rep['pairwise_worst_dev_from_6'] = worst
    w3 = 0
    for a, b, d in itertools.combinations(range(NF), 3):
        cnt = [0] * 8
        for t, g in cells:
            cnt[4 * ms[a][t][g] + 2 * ms[b][t][g] + ms[d][t][g]] += 1
        w3 = max(w3, max(abs(x - 3) for x in cnt))
    rep['threeway_max_dev'] = w3
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=20261203)
    p.add_argument('--starts', type=int, default=200)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    best = None
    for s in range(a.starts):
        c, ms = anneal(a.seed * 1000 + s)
        if best is None or c < best[0]:
            best = (c, ms, a.seed * 1000 + s)
    c, ms, seed = best
    arms = []
    for t in range(NT):
        for g in range(NG):
            arm = dict(arm=len(arms) + 1, target=TARGETS[t], guard=GUARDS[g])
            for f, (n, levels) in enumerate(FACTORS.items()):
                arm[n] = levels[ms[f][t][g]]
            arms.append(arm)
    out = dict(seed=a.seed, best_start_seed=seed, cost=c, arms=arms, balance=report(ms),
               factors=FACTORS, targets=TARGETS, guards=GUARDS)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['balance'], indent=1))
    for arm in arms:
        print(arm)


if __name__ == '__main__':
    main()
