"""Re-score whole-video probe results written before 2026-11-28 with selection 'best_on_val'.

Those files report the validation accuracy of the head with the best held-out accuracy. This moves
that number to `scores_heldout_pick` and sets `scores` / `selected_val` to the best finite validation
accuracy over the heads at the last epoch, from the file's own `history` (no retraining; the same
rule as select() in probe_wholevideo.py, repeated here so it runs without torch). Files that already
carry `selection` are left alone.
  python3 scripts/natural/patch_wv_selection.py /scratch/CLUSTER_USER/runs/*/evals/wv_*.json
"""
import json
import math
import os
import sys


def select(last):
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


for path in sys.argv[1:]:
    d = json.load(open(path))
    if 'selection' in d:
        print(f'{path}: already {d["selection"]}, skipped')
        continue
    scores, selected_val, scores_ho, selected = select(d['history'][-1])
    assert scores_ho == d['scores'] and selected == d['selected'], (path, scores_ho, d['scores'])
    out = {}
    for k, v in d.items():   # keep the key order, new keys next to the old ones
        if k == 'protocol':
            out[k] = v; out['selection'] = 'best_on_val'
        elif k == 'scores':
            out[k] = scores; out['selected_val'] = selected_val; out['scores_heldout_pick'] = scores_ho
        else:
            out[k] = v
    out['selection_patched'] = 'post hoc from history, 2026-11-28 (scripts/natural/patch_wv_selection.py)'
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(json.dumps(out, indent=2) + '\n')
    os.replace(tmp, path)
    print(f'{path}: attentive {scores_ho["attentive"]} -> {scores["attentive"]} (lr {selected_val["attentive"]["lr"]}), '
          f'linear {scores_ho["linear"]} -> {scores["linear"]} (lr {selected_val["linear"]["lr"]})')
