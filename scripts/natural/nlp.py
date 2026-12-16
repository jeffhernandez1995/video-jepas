"""Next-latent prediction (NLP) on natural video: model, targets and losses.

Direction A (categorical, the candidate): a block-causal student encoder, a
predictor that transforms its memory, and a normalized head trained to predict,
at every patch site i of frame t, the online-clustered code of an EMA teacher's
final-layer feature at (t+h, i) for h in {1, 2, 4}. Codes come from a linear
prototype layer on the teacher features, trained by its own clustering loss,
with Sinkhorn-Knopp targets balanced per spatial site over the global batch and
the target frames (marginals all-reduced, logits never gathered).

Direction B (regression, the control): same encoder, teacher and predictor;
squared distance between the normalized prediction and the normalized teacher
feature, with an optional coding-rate guard on the student's final layer.

The encoder is LeVJEPA's VisionTransformer (third_party/LeVJEPA/module.py)
built with the LeVJEPA arm's arguments: patch 16, 16 frames, tubelet 1, RoPE,
block-causal. Checkpoints therefore load into the same evaluators. Without
masking nothing is dropped: all 3,136 patch tokens are inputs and, from frame 2
on, targets. Frame 0 is burn-in context only (never a source).

Direction Q (categorical on random projections, 2026-11-04): same encoder,
teacher and predictor; each teacher feature gets a code of q_dirs bins, one per
fixed random direction (projection standardized by running statistics, cut at the
N(0, 1) quantiles), and a linear head predicts one q_bins-way softmax per
direction, cross-entropy averaged over directions. Nothing in the quantizer is
learned, so it cannot collapse; the bins stay balanced while the teacher's
features stay spread (the guard), see docs/nlp_lag_curve.md. target_view='frame'
encodes every target frame alone (T = 1) instead of as part of the clip.

Masked variant (mask_ratio > 0): the student encoder sees only the visible
sites of a per-clip multi-block tube mask (the same sites hidden in every
frame, V-JEPA style), the predictor fills hidden sites with a learned mask
token, and the loss is taken at hidden sites only. The teacher still sees the
whole clip. With every past frame of a hidden site hidden too, the copy
shortcut (a site's feature one frame later has cosine ~0.98 with its current
value) is no longer available.

CAPI-derived pieces (normalized head, Sinkhorn): Meta Platforms, Apache-2.0,
see third_party/capi/LICENSE.
"""
import math
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

LEVJEPA = Path(__file__).resolve().parents[2] / 'third_party' / 'LeVJEPA'
sys.path.insert(0, str(LEVJEPA))
import module as vit  # noqa: E402

GRID = 14
SITES = GRID * GRID
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZES = ('vit_tiny', 'vit_small', 'vit_base', 'vit_large')
GUARD_ROWS = ('pooled', 'frame_mean', 'pooled+frame_mean', 'residual+frame_mean', 'xclip', 'clip', 'tube', 'split')
# Across-clip guards (tier 1, 2026-12-03), every test over the clips of the global batch (n = 256), rows from
# frames >= guard_first (tier 1: guard_from 'frame2'): 'xclip' token rows, one test per (frame, visible-site
# slot) with guard_full; 'frame_mean' per-frame means (the Frame guard); 'clip': the mean over the guard frames
# and visible patches, one test; 'tube': per visible-site slot the mean over the guard frames, one test per
# slot; 'split': the Frame term plus the per-frame residual tokens (row minus its frame mean) tested per
# (frame, slot), two terms with equal calibration budgets (gamma_frame, gamma).
# Design levels added 2026-12-03 (dev, not run). They are set only through overrides and stay out of the
# default config dict, so configs of earlier runs (and their resume checks) are unchanged:
#   ema_mode 'ema' (default) | 'off': the targets come from the student's own encoder on the full clip under
#     no_grad (stop-gradient, no EMA); the teacher copy is kept equal to the student for checkpoints.
#   pred_weight (default 1.0): multiplies the prediction loss; 0 trains on the guard alone (give --gamma;
#     calibration needs a prediction gradient).
#   guard_rows 'xclip': guard_tests (default 16) SIGReg tests per step, each on one random visible row
#     (frame >= guard_first, any visible site) per clip, so a test never sees two rows of one clip.
#   next_clip_weight > 0 (with target_shift > 0 and 0 not in horizons): horizons on the student's own clip
#     plus the next-clip target as an extra predictor branch (horizon 0, teacher on the shifted clip),
#     weighted next_clip_weight; arm B only.
#   gate 'none' (default) | 'change' | 'change_unsolved' (change-gated loss, user decision 2026-12-03 "Code
#     both"): which hidden target tokens count in the prediction loss (the input mask is unchanged). Change
#     per token c = z[t+h] - z[t] on the teacher's unit-norm features (next-clip branch: the shifted clip's
#     feature minus the own clip's at the same frame), no gradient; per clip and horizon the top gate_keep
#     fraction of hidden tokens by ||c||^2 is kept ('change'); 'change_unsolved' also drops kept tokens the
#     prediction already solves: EMA-MSE ||y - z_t||^2 - ||y - yhat||^2 >= gate_margin ||y - z_t||^2 (yhat the
#     normalized prediction); EMA-Bins acc_pred - acc_copy >= gate_margin (1 - acc_copy), bin accuracies over
#     the q_dirs directions of the prediction and of copying z_t's bins. gate_signal 'pixels' ranks by the
#     mean absolute difference of the two frames' input patches instead (own-clip horizons only).
#   guard_full True: no row sampling ("do it fully"): 'pooled' and the residual term use every row from
#     guard_first on; 'xclip' runs one test per (frame >= guard_first, visible-site slot j: the j-th visible
#     site of each clip), over all clips, so every row is used exactly once.
#   straight 'on': straightening term (arXiv 2603.12231's pooled variant): per frame >= guard_first the mean of
#     the student's visible patch tokens -> straight_head (MLP to straight_dim) -> g[t]; term =
#     mean over clips and t of 1 - cos(g[t+1] - g[t], g[t+2] - g[t+1]), weighted straight_weight (from the
#     calibration file, scale x prediction gradient over the term's gradient, unless set).
EXTRA_DEFAULTS = dict(ema_mode='ema', pred_weight=1.0, guard_tests=16, next_clip_weight=0.0,
                      gate='none', gate_keep=0.10, gate_margin=0.5, gate_signal='teacher',
                      guard_full=False, straight='off', straight_weight=0.0, straight_dim=128, clip_seeding=False,
                      lr_schedule='cosine', wsd_epochs=0, wsd_decay_frac=0.2, wsd_min_lr=1e-6)
#   lr_schedule 'wsd' (tier 2, 2026-12-08): linear warmup over warmup_epochs to lr, constant lr, then a cosine
#     decay to the absolute wsd_min_lr over the last wsd_decay_frac of wsd_epochs (CleanJepa's lejepa_muon_wsd
#     shape: progress = (step - decay_start + 1) / decay_steps). Its length wsd_epochs is separate from epochs,
#     so the teacher momentum keeps the epochs (240-epoch) track. 'cosine': the original schedule over epochs.
#   clip_seeding True: every clip's random draws come from generators seeded by (seed, epoch, global clip
#     index): the tube mask (numpy) here, the temporal start and the crop (torch) in the loader
#     (train_nlp.ClipSeeded). Arms on any site and world size then see identical masks and crops, and a
#     resume reproduces them exactly. The guard's own row sampling and SIGReg directions are not per clip.
#   guard_from 'frame2' (tier 1, 2026-12-03): the across-clip guards use frames 2..T-1 for every target.


def change_gate(change2, hidden, keep_frac, unsolved=None):
    """bool [B, f, S]: per clip, the top keep_frac of the hidden tokens by change2 (ties by order), and of
    those only the unsolved ones when `unsolved` is given. change2 float [B, f, S], hidden bool [B, f, S]."""
    b = change2.shape[0]
    score = change2.masked_fill(~hidden, float('-inf')).reshape(b, -1)
    k = (hidden.reshape(b, -1).sum(1).float() * keep_frac).round().clamp_min(1).long()
    order = score.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand(b, -1))
    keep = (ranks < k[:, None]).view_as(change2) & hidden
    return keep & unsolved if unsolved is not None else keep


def opt(cfg, key):
    return cfg.get(key, EXTRA_DEFAULTS[key])


def guard_n(rows):
    """The n that nlp.sigreg multiplies by for these rows ((N, D) or (G, N, D)): rows per test x world."""
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    return rows.shape[-2] * world


def combined_next_clip(cfg):
    return opt(cfg, 'next_clip_weight') > 0


def config(size, arm='A', **over):
    assert size in SIZES and arm in ('A', 'B', 'Q')
    c = dict(
        size=size, arm=arm,
        # data: identical to the LeVJEPA arm's clean global view
        img_size=224, patch_size=16, num_frames=16, frame_stride=2, crop_scale=[0.8, 1.0],
        # objective
        horizons=[1, 2, 4], aux_weight=0.15, burnin=1,
        predictor_trunk=4, predictor_branch=2,
        vocab=16384, target_temp=0.06, student_temp=0.12, cluster_temp=0.12,
        sinkhorn_iters=3, balance='site',
        gamma=0.0, coding_eps=0.05, coding_sample=4096,
        # anti-collapse guard weighted by gamma: 'coding_rate' (subtracted) or 'sigreg'
        # (LeJEPA's isotropic-Gaussian test, added) on the same sampled raw patch features
        guard='coding_rate', sigreg_proj=1024, sigreg_knots=17,
        # masking (0 = off): multi-block tube masks, loss on hidden sites only
        mask_ratio=0.0, mask_block_scale=[0.15, 0.4], mask_block_aspect=[0.75, 1.5],
        # Q: q_dirs fixed random directions, each projection standardized by running statistics
        # and cut at the N(0, 1) quantiles into q_bins bins; one q_bins-way softmax per direction
        q_dirs=32, q_bins=8, q_momentum=0.99, q_seed=0,
        # teacher targets: 'clip' (the 16-frame block-causal clip) or 'frame' (each frame alone, T = 1)
        target_view='clip',
        # target_shift N > 0: the teacher encodes the clip that starts N model frames after the
        # student's clip (same video, same crop; the loader reads both), so with horizons [0] the
        # target at (t, i) is that later clip's feature at (t, i). 0 = the student's own clip.
        target_shift=0,
        # frames the guard samples rows from: 'first_target' (burnin + min(horizons), the frames that
        # are targets) or 'burnin' (every frame from burnin on; for long horizons, whose prediction
        # gradient reaches only frames [0, T - h))
        guard_from='first_target',
        # rows the SIGReg guard tests (2026-12-02). 'pooled': coding_sample rows drawn from every clip,
        # frame >= guard_first and visible site (the original; a model can pass it with within-clip
        # variation while clips collapse toward each other). 'frame_mean': per clip and frame the mean
        # of the visible patch tokens, one test per frame across the global batch, averaged over frames.
        # 'pooled+frame_mean': both tests on the raw rows, summed. 'residual+frame_mean': the frame-mean
        # test plus the pooled test on rows minus their own frame mean, so the two tests see the two
        # orthogonal parts of each row. In the two-term variants gamma weights the first term and
        # gamma_frame the frame-mean test; with 'frame_mean' alone gamma weights it.
        guard_rows='pooled', gamma_frame=0.0,
        # teacher
        ema_start=0.996,
        # optimization
        epochs=240, global_batch=256, lr=1e-3, min_lr_ratio=0.01, weight_decay=0.05,
        warmup_epochs=5, cluster_lr_mult=0.5, cluster_wd=0.01, clip_grad=1.0,
        ce_rows=16384,
    )
    c.update(over)
    assert c['balance'] == 'site', 'only per-site balancing is implemented'
    assert c['guard'] in ('coding_rate', 'sigreg'), c['guard']
    assert c['target_view'] in ('clip', 'frame'), c['target_view']
    assert c['guard_from'] in ('first_target', 'burnin', 'frame2'), c['guard_from']
    assert c['guard_rows'] in GUARD_ROWS, c['guard_rows']
    assert c['guard_rows'] == 'pooled' or c['guard'] == 'sigreg', 'row variants are SIGReg only'
    assert c['target_shift'] == 0 or c['target_view'] == 'clip', 'shifted targets are clip targets'
    assert opt(c, 'ema_mode') in ('ema', 'off'), c['ema_mode']
    assert opt(c, 'gate') in ('none', 'change', 'change_unsolved'), c['gate']
    assert opt(c, 'gate_signal') in ('teacher', 'pixels'), c['gate_signal']
    assert opt(c, 'gate') == 'none' or c['arm'] in ('B', 'Q'), 'change gates: EMA-MSE and EMA-Bins'
    assert not (opt(c, 'gate_signal') == 'pixels' and c['target_shift']), 'pixel gate: own-clip horizons only'
    if combined_next_clip(c):
        assert c['target_shift'] > 0 and 0 not in c['horizons'] and c['arm'] in ('B', 'Q'), \
            'next_clip_weight: horizons on the own clip plus the shifted clip as horizon 0, arms B and Q'
    assert opt(c, 'straight') in ('off', 'on'), c['straight']
    assert opt(c, 'lr_schedule') in ('cosine', 'wsd'), c['lr_schedule']
    if opt(c, 'lr_schedule') == 'wsd':
        assert c['warmup_epochs'] < opt(c, 'wsd_epochs') * (1 - opt(c, 'wsd_decay_frac')) and opt(c, 'wsd_epochs') <= c['epochs'], \
            'wsd: warmup must end before the decay, wsd_epochs within epochs'
        assert 0 < opt(c, 'wsd_decay_frac') < 1 and 0 <= opt(c, 'wsd_min_lr') < c['lr'], 'wsd: decay fraction, floor'
    return c


class _FlexF:
    """Stand-in for torch.nn.functional inside LeVJEPA's module.py: identical except that
    scaled_dot_product_attention with the block-causal bool mask runs as a compiled
    flex-attention kernel that skips the masked (future-frame) blocks instead of a dense
    masked kernel. Same math: one fused softmax(QK^T/sqrt(d)) V over the same allowed pairs."""
    def __init__(self):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        self._create, self._flex = create_block_mask, torch.compile(flex_attention, dynamic=False)
        self._masks = {}

    def __getattr__(self, name):
        return getattr(F, name)

    def _block_mask(self, attn_mask):
        """Flex block mask for a full-grid block-causal mask, or None for any other
        mask (the masked student's visible-token sequence), which then runs dense."""
        n = attn_mask.shape[-1]
        prefix = int(bool(attn_mask[0, 0, 0, -1]))          # CLS prefix row sees everything
        key = (n, prefix, attn_mask.device)
        if key not in self._masks:
            bm = None
            if (n - prefix) % SITES == 0:
                def allowed(b, h, q, kv):
                    fq, fk = (q - prefix) // SITES, (kv - prefix) // SITES
                    patch = (q >= prefix) & (kv >= prefix) & (fk <= fq)
                    return patch | (q < prefix)
                from torch.nn.attention.flex_attention import create_mask
                if torch.equal(create_mask(allowed, 1, 1, n, n, device=attn_mask.device), attn_mask[:1, :1]):
                    bm = self._create(allowed, None, None, n, n, device=attn_mask.device)
            self._masks[key] = bm
        return self._masks[key]

    def scaled_dot_product_attention(self, q, k, v, attn_mask=None, dropout_p=0.0, **kw):
        bm = None
        if attn_mask is not None and not dropout_p and not kw and q.is_cuda and attn_mask.dtype == torch.bool \
                and attn_mask.shape[0] == 1:
            bm = self._block_mask(attn_mask)
        if bm is None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kw)
        return self._flex(q, k, v, block_mask=bm)


def enable_flex_attention():
    """Route LeVJEPA's attention (encoder, teacher and predictor blocks) through flex-attention."""
    if not isinstance(vit.F, _FlexF):
        vit.F = _FlexF()


def build_encoder(cfg):
    return getattr(vit, cfg['size'])(
        img_size=cfg['img_size'], patch_size=cfg['patch_size'], num_frames=cfg['num_frames'],
        tubelet_size=1, use_rope=True, token_drop_rate=0.0, attn_mode='block_causal')


def normalize_video(x):
    """uint8 B,T,C,H,W -> float B,C,T,H,W, ImageNet-normalized (the LeVJEPA arm's input)."""
    x = x.permute(0, 2, 1, 3, 4).float().div_(255)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1, 1)
    return x.sub_(mean).div_(std)


def tube_block_masks(b, ratio, scale, aspect, rng):
    """Visible sites (b, k) of multi-block tube masks, k = round(SITES x (1 - ratio)).

    Rectangles of area scale x SITES (uniform) and aspect ratio log-uniform in aspect
    are hidden until at most k sites remain uncovered; the uncovered sites stay
    visible and the shortfall is filled with random covered sites. Contiguous
    hidden blocks mean a hidden site's spatial neighbours are mostly hidden too
    (random scatter would let it copy a visible neighbour). Every clip gets its own
    mask; k is the same for all, so the visible sequence has a fixed length.
    """
    import numpy as np
    k = max(1, int(round(SITES * (1 - ratio))))
    out = np.empty((b, k), dtype=np.int64)
    la, lb = math.log(aspect[0]), math.log(aspect[1])
    for n in range(b):
        cover = np.zeros((GRID, GRID), dtype=bool)
        while (~cover).sum() > k:
            area = SITES * rng.uniform(scale[0], scale[1])
            a = math.exp(rng.uniform(la, lb))
            h = min(GRID, max(1, int(round(math.sqrt(area * a)))))
            w = min(GRID, max(1, int(round(math.sqrt(area / a)))))
            top, left = rng.integers(0, GRID - h + 1), rng.integers(0, GRID - w + 1)
            cover[top:top + h, left:left + w] = True
        free = np.flatnonzero(~cover.ravel())
        fill = rng.permutation(np.flatnonzero(cover.ravel()))[:k - len(free)]
        out[n] = np.sort(np.concatenate([free, fill]))
    return torch.from_numpy(out)


def encode_visible(enc, x, vis):
    """LeVJEPA VisionTransformer.forward on a given keep-set: vis (B, k) visible
    sites, kept in every frame (a tube). Same patch embedding, RoPE positions and
    block-causal mask as the encoder's own token dropping, so the weights are
    shared with the full-clip pass. Returns tokens (B, 1 + T k, D), CLS first,
    frame-major, and their grid ids (B, T k)."""
    assert enc.pos_embed is None and enc.attn_mode == 'block_causal'
    frames = x.shape[2] // enc.tubelet_size
    tok = enc.patch_embed(x)
    b, _, d = tok.shape
    ids = (torch.arange(frames, device=x.device)[None, :, None] * SITES + vis[:, None, :]).reshape(b, -1)
    tok = torch.gather(tok, 1, ids.unsqueeze(-1).expand(-1, -1, d))
    tok = torch.cat((enc.cls_token.expand(b, -1, -1).to(tok.dtype), tok), dim=1)
    # every clip keeps k sites per frame, so one mask (from clip 0) serves the batch
    mask = vit.build_block_causal_mask(frames, GRID, GRID, token_ids=ids[:1], num_prefix_tokens=1, device=x.device)
    for blk in enc.blocks:
        tok = blk(tok, T=frames, H_patches=GRID, W_patches=GRID, token_ids=ids, attn_mask=mask)
    return enc.norm(tok), ids


class NormalizedHead(nn.Module):
    """CAPI L2NormLinear: normalized input, weight-normed prototypes, scale initialized to 1."""
    def __init__(self, dim, k):
        super().__init__()
        layer = nn.Linear(dim, k, bias=False)
        nn.init.trunc_normal_(layer.weight, std=0.02)
        self.last_layer = nn.utils.parametrizations.weight_norm(layer)
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)

    def forward(self, x):
        return self.last_layer(F.normalize(x, dim=-1, eps=1e-12))


class Predictor(nn.Module):
    """Block-causal self-attention over the student's final-layer patch tokens.

    A shared trunk transforms memory (the synthetic stage showed the predictor
    must, or the prediction task collapses the encoder's last layer). A
    horizon-conditioned branch (shared weights, learned horizon embedding) then
    runs once per horizon on frames [0, T-h); its output at (t, i) is the
    prediction for (t+h, i). Cost: trunk + len(horizons) x branch blocks over
    3,136 tokens at most, far cheaper than one query token per target.
    """
    def __init__(self, dim, heads, trunk, branch, horizons, init):
        super().__init__()
        def block():
            b = vit.Block(dim=dim, num_heads=heads, mlp_ratio=4.0, qkv_bias=True,
                          norm_layer=partial(nn.LayerNorm, eps=1e-6), grid_size=GRID, use_rope=True)
            b.attn.has_cls_token = False
            return b
        self.trunk = nn.ModuleList(block() for _ in range(trunk))
        self.branch = nn.ModuleList(block() for _ in range(branch))
        self.horizon = nn.Embedding(len(horizons), dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.horizons = list(horizons)
        self.apply(init)
        nn.init.trunc_normal_(self.horizon.weight, std=0.02)
        for i, b in enumerate((*self.trunk, *self.branch), 1):
            b.attn.proj.weight.data.div_(math.sqrt(2.0 * i))
            b.mlp.fc2.weight.data.div_(math.sqrt(2.0 * i))

    @staticmethod
    def _run(blocks, x, frames):
        mask = vit.build_block_causal_mask(frames, GRID, GRID, num_prefix_tokens=0, device=x.device)
        for b in blocks:
            x = b(x, T=frames, H_patches=GRID, W_patches=GRID, attn_mask=mask)
        return x

    def forward(self, memory):
        b, n, d = memory.shape
        frames = n // SITES
        x = self._run(self.trunk, memory, frames)
        out = {}
        for k, h in enumerate(self.horizons):
            f = frames - h
            y = x[:, :f * SITES] + self.horizon.weight[k]
            out[h] = self.norm(self._run(self.branch, y, f)).reshape(b, f, SITES, d)
        return out


def _ce_tail(logits, target, inv_temp):
    return -(target.float() * F.log_softmax(logits * inv_temp, dim=-1)).sum()


def _sinkhorn_start(m, top):
    return (m - top[:, None]).exp()


def _sinkhorn_step(m, col):
    m = m / (col[:, None] + 1e-8)
    return m / (m.sum(2, keepdim=True) + 1e-8)


def _sinkhorn_out(m):
    entropy = -(m * m.clamp_min(1e-30).log()).sum(-1).sum()
    return m.to(torch.bfloat16), entropy, m.argmax(-1)


_FUSED = {}


def _toolchain():
    """Inductor needs a C++ compiler; RANGE compute nodes have none on PATH outside a login
    shell, but the module tree is mounted. Point CXX at it when nothing else is found."""
    import shutil
    if shutil.which(os.environ.get('CXX', 'g++')):
        return True
    for gxx in ('/opt/apps/software/GCCcore/14.2.0/bin/g++', '/opt/apps/software/GCCcore/13.3.0/bin/g++'):
        if os.path.exists(gxx):
            os.environ['PATH'] = os.path.dirname(gxx) + os.pathsep + os.environ.get('PATH', '')
            os.environ['CXX'] = gxx
            try:
                import torch._inductor.config as ic
                ic.cpp.cxx = (None, gxx)
            except Exception:  # noqa: BLE001
                pass
            return True
    return False


# Fused element-wise CE/Sinkhorn (1.3-1.6x per step, same math). NLP_FUSE=0 disables it.
FUSE = os.environ.get('NLP_FUSE', '1') == '1' and torch.cuda.is_available() and _toolchain()


def fused(fn):
    """torch.compile'd version of an element-wise helper (same math, fewer memory passes)."""
    if not FUSE:
        return fn
    if fn not in _FUSED:
        _FUSED[fn] = torch.compile(fn, dynamic=True) if torch.cuda.is_available() else fn
    return _FUSED[fn]


def _soft_ce(module, temp, x, target):
    """Sum over rows of -<target, log_softmax(module(x)/temp)>, in fp32."""
    with torch.autocast('cuda', enabled=False):
        logits = module(x.float())
        return fused(_ce_tail)(logits, target, 1.0 / temp)


def chunked_soft_ce(module, temp, x, target, rows, xi=None, ti=None):
    """Mean soft cross-entropy over the rows of x (N, D) against target (N, K), or
    over the row pairs (x[xi], target[ti]) when indices are given (gathered per
    chunk, so the selected targets are never copied whole).

    Each chunk is checkpointed, so the (N, K) logits are never stored for backward.
    """
    total = x.new_zeros((), dtype=torch.float32)
    n = len(x) if xi is None else len(xi)
    for i in range(0, n, rows):
        if xi is None:
            xa, ta = x[i:i + rows], target[i:i + rows]
        else:
            xa, ta = x[xi[i:i + rows]], target[ti[i:i + rows]]
        total = total + checkpoint(_soft_ce, module, temp, xa, ta, use_reentrant=False)
    return total / n


def _all_reduce(t, op=dist.ReduceOp.SUM):
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=op)
    return t


@torch.no_grad()
def site_targets(cluster, z, temp, iters, site_chunk=49):
    """Sinkhorn-Knopp code assignments, balanced separately at every spatial site.

    z: B, F, S, D unit-norm teacher features at the target frames (local batch).
    Each site is its own balancing problem over (global batch x target frames):
    every code gets equal total mass at every site, so codes cannot encode where
    a patch is. Column sums (sites x K) and the stabilizing column max are
    all-reduced; rows are normalized locally. Returns B, F, S, K in bf16 plus
    batch diagnostics.
    """
    b, f, s, d = z.shape
    k = cluster.out_features
    out = torch.empty(b, f, s, k, device=z.device, dtype=torch.bfloat16)
    entropy = z.new_zeros((), dtype=torch.float32)
    usage = torch.zeros(k, device=z.device, dtype=torch.float32)
    with torch.autocast('cuda', enabled=False):
        for j in range(0, s, site_chunk):
            x = z[:, :, j:j + site_chunk].permute(2, 0, 1, 3).reshape(-1, b * f, d).float()
            m = cluster(x) / temp                                   # sites, samples, K
            top = _all_reduce(m.amax(1), dist.ReduceOp.MAX)
            m = fused(_sinkhorn_start)(m, top)
            for _ in range(iters):
                col = _all_reduce(m.sum(1))
                m = fused(_sinkhorn_step)(m, col)
            q, ent, codes = fused(_sinkhorn_out)(m)
            entropy += ent
            usage += torch.bincount(codes.flatten(), minlength=k).float()
            out[:, :, j:j + site_chunk] = q.reshape(-1, b, f, k).permute(1, 2, 0, 3)
    return out, dict(target_entropy=entropy / (b * f * s), usage=usage)


def coding_rate(z, eps):
    """0.5 logdet(I + D/eps^2 Cov) of unit-normalized rows, covariance over all ranks (autograd-aware).
    Always fp32: the D/eps^2 (~1.5e5 at D=384) amplification turns bf16 rounding in the
    covariance into a non-positive-definite matrix."""
    with torch.autocast('cuda', enabled=False):
        z = F.normalize(z.float(), dim=-1)
        d = z.shape[-1]
        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if distributed:
            from torch.distributed.nn.functional import all_reduce as ar
            n = _all_reduce(torch.tensor(float(len(z)), device=z.device))
            mean = ar(z.sum(0)) / n
            zc = z - mean
            cov = ar(zc.T @ zc) / n
        else:
            zc = z - z.mean(0)
            cov = zc.T @ zc / len(z)
        matrix = torch.eye(d, device=z.device) + (d / eps ** 2) * cov
        chol, info = torch.linalg.cholesky_ex(matrix)
        if int(info):
            raise FloatingPointError(f'coding-rate Cholesky failed ({int(info)})')
        return chol.diagonal().log().sum()


def sigreg(z, seed, num_proj=1024, knots=17):
    """LeJEPA's sketched isotropic Gaussian regularizer (third_party/LeVJEPA/module.py
    SIGReg): the Epps-Pulley distance between the empirical characteristic function of
    raw rows z (N, D) along num_proj random unit directions and that of N(0, 1), times
    the global sample count. z may also be (G, N, D): G independent tests over N rows each
    (e.g. one per frame across the batch), the distance averaged over tests and directions. Unlike the coding rate, it does not saturate when a few
    directions dominate. Two departures from upstream, both for DDP: the directions come
    from a generator seeded identically on every rank (upstream draws them per rank, so
    its all-reduced ECFs can mix different directions), and the ECF average over ranks
    is autograd-aware, so each rank's gradient is the global one, as in coding_rate."""
    with torch.autocast('cuda', enabled=False):
        z = z.float()
        g = torch.Generator(device=z.device)
        g.manual_seed(seed)
        a = torch.randn(z.shape[-1], num_proj, device=z.device, generator=g)
        a = a / a.norm(dim=0)
        t = torch.linspace(0, 3, knots, device=z.device)
        phi = torch.exp(-t.square() / 2)
        w = torch.full((knots,), 6 / (knots - 1), device=z.device)
        w[[0, -1]] = 3 / (knots - 1)
        xt = (z @ a).unsqueeze(-1) * t                                    # N, P, K
        ecf = torch.stack((xt.cos().mean(-3), xt.sin().mean(-3)))         # 2, [G,] P, K
        n = z.shape[-2]
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            from torch.distributed.nn.functional import all_reduce as ar
            ecf = ar(ecf) / dist.get_world_size()
            n *= dist.get_world_size()
        err = (ecf[0] - phi).square() + ecf[1].square()
        return (err @ (w * phi)).mean() * n


class Student(nn.Module):
    """Everything that receives gradients; wrapped in DDP by the trainer."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = build_encoder(cfg)
        d, heads = self.encoder.embed_dim, self.encoder.num_heads
        self.predictor = Predictor(d, heads, cfg['predictor_trunk'], cfg['predictor_branch'],
                                   list(cfg['horizons']) + ([0] if combined_next_clip(cfg) else []),
                                   self.encoder._init_weights)
        if cfg['arm'] == 'A':
            self.head = NormalizedHead(d, cfg['vocab'])
            self.cluster = nn.Linear(d, cfg['vocab'])
            nn.init.normal_(self.cluster.weight, std=1.0)
            nn.init.zeros_(self.cluster.bias)
        if cfg['arm'] == 'Q':
            m, k = cfg['q_dirs'], cfg['q_bins']
            self.head = nn.Linear(d, m * k)
            nn.init.trunc_normal_(self.head.weight, std=0.02)
            nn.init.zeros_(self.head.bias)
            g = torch.Generator().manual_seed(cfg['q_seed'])             # the same directions on every rank
            self.register_buffer('q_dirs', F.normalize(torch.randn(d, m, generator=g), dim=0))
            self.register_buffer('q_edges', torch.distributions.Normal(0., 1.).icdf(torch.arange(1, k) / k))
            self.register_buffer('q_mean', torch.zeros(m))
            self.register_buffer('q_var', torch.ones(m))
            self.register_buffer('q_seen', torch.zeros((), dtype=torch.long))
        if cfg['mask_ratio'] > 0:
            import numpy as np
            self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.trunc_normal_(self.mask_token, std=0.02)
            self.mask_rng = np.random.default_rng(0)            # the trainer reseeds it per rank
        if opt(cfg, 'straight') == 'on':                         # created after every original module: the
            self.straight_head = nn.Sequential(                  # default path's RNG order is unchanged
                nn.Linear(d, d), nn.GELU(), nn.Linear(d, opt(cfg, 'straight_dim')))
        import numpy as np
        self.sigreg_rng = np.random.default_rng(12345)          # same on every rank: shared directions

    @property
    def first_target(self):
        return self.cfg['burnin'] + (0 if combined_next_clip(self.cfg) else min(self.cfg['horizons']))

    @property
    def guard_first(self):
        """First frame the guard samples rows from (cfg['guard_from'])."""
        g = self.cfg.get('guard_from', 'first_target')
        return self.cfg['burnin'] if g == 'burnin' else 2 if g == 'frame2' else self.first_target

    def straight_term(self, patches, per_frame):
        """Straightening (cfg['straight']): 1 - cos of consecutive steps of the pooled per-frame vectors
        g[t] = straight_head(mean of the visible patch tokens of frame t), frames >= guard_first; logs the
        cosine, the cosine after subtracting the per-slot mean over this rank's clips, and step / rms."""
        b, d = patches.shape[0], patches.shape[-1]
        x = patches[:, self.guard_first * per_frame:].reshape(b, -1, per_frame, d).mean(2)       # B, T', D
        g = self.straight_head(x.float())
        v = g[:, 1:] - g[:, :-1]
        cos = F.cosine_similarity(v[:, :-1], v[:, 1:], dim=-1, eps=1e-6)                      # B, T'-2
        with torch.no_grad():
            gc = g - g.mean(0, keepdim=True)
            vc = gc[:, 1:] - gc[:, :-1]
            cos_clock = F.cosine_similarity(vc[:, :-1], vc[:, 1:], dim=-1, eps=1e-6).mean()
            step = v.norm(dim=-1).mean() / g.square().sum(-1).mean().sqrt().clamp_min(1e-6)
        return (1 - cos).mean(), dict(straight_cos=cos.mean().detach(), straight_cos_clock=cos_clock, straight_step=step)

    @torch.no_grad()
    def _gate(self, x, z, zz, h, lo, hid, unsolved, parts):
        """The change gate (cfg['gate']) of horizon h: bool keep [B, f, S] over the hidden tokens hid, and its
        log entries. z: the own clip's teacher features; zz: the target clip's (z, or z_next for horizon 0)."""
        cfg = self.cfg
        t0, t1 = cfg['burnin'], cfg['num_frames'] - h               # source frames [t0, t1)
        if opt(cfg, 'gate_signal') == 'pixels':
            d = (x[:, :, lo:] - x[:, :, t0:t1]).abs().mean(1)        # B, f, H, W (normalized input)
            change2 = F.avg_pool2d(d.float(), 16).flatten(2)       # B, f, S: mean |difference| per patch
        else:
            change2 = (zz[:, lo:].float() - z[:, t0:t1].float()).square().sum(-1)
        keep = change_gate(change2, hid, opt(cfg, 'gate_keep'), unsolved)
        drop = hid & ~keep
        parts[f'gate_kept_frac{h}'] = keep.sum() / hid.sum().clamp_min(1)
        parts[f'gate_change_kept{h}'] = (change2 * keep).sum() / keep.sum().clamp_min(1)
        parts[f'gate_change_dropped{h}'] = (change2 * drop).sum() / drop.sum().clamp_min(1)
        return keep

    def guard_terms(self, patches, per_frame):
        """The guard's terms on encoder patch tokens (B, T * per_frame, D), frames ordered, as
        {name: (weight, value)}; cfg['guard_rows'] picks the rows (see config). Used by forward and
        calibrate_gamma alike."""
        cfg = self.cfg
        rows = cfg['guard_rows']
        x = patches[:, self.guard_first * per_frame:]
        b, d = x.shape[0], x.shape[-1]
        out = {}
        if rows in ('clip', 'tube', 'split'):
            xx = x.reshape(b, -1, per_frame, d)                              # B, T', k, D
            if rows == 'clip':
                r = xx.mean((1, 2))                                          # B, D: one test
                out['sigreg_clip'] = (cfg['gamma'], self.guard_value(r), guard_n(r))
            elif rows == 'tube':
                r = xx.mean(1).transpose(0, 1)                               # k, B, D: one test per slot
                out['sigreg_tube'] = (cfg['gamma'], self.guard_value(r), guard_n(r))
            else:
                res = (xx - xx.mean(2, keepdim=True)).reshape(b, -1, d).transpose(0, 1)   # T'k, B, D
                out['sigreg_split_res'] = (cfg['gamma'], self.guard_value(res), guard_n(res))
        if rows in ('frame_mean', 'pooled+frame_mean', 'residual+frame_mean', 'split'):
            fm = x.reshape(b, -1, per_frame, d).mean(2)                    # B, T', D
            w = cfg['gamma'] if rows == 'frame_mean' else cfg['gamma_frame']
            out['sigreg_frame'] = (w, self.guard_value(fm.transpose(0, 1)), guard_n(fm.transpose(0, 1)))   # T' tests over B rows
        if rows == 'xclip':                       # one random visible row per clip per test
            flat = x.reshape(b, -1, d)
            if opt(cfg, 'guard_full'):           # every (frame, visible-site slot): one test over all clips
                rows_g = flat.transpose(0, 1)                                                  # F'k, B, D
            else:
                g = opt(cfg, 'guard_tests')
                pick = torch.randint(0, flat.shape[1], (g, b), device=flat.device)
                rows_g = flat[torch.arange(b, device=flat.device)[None, :].expand(g, -1), pick]   # G, B, D
            out['sigreg_xclip'] = (cfg['gamma'], self.guard_value(rows_g), guard_n(rows_g))
        if rows in ('pooled', 'pooled+frame_mean', 'residual+frame_mean'):
            if rows == 'residual+frame_mean':
                x = x.reshape(b, -1, per_frame, d)
                x = x - x.mean(2, keepdim=True)
            flat = x.reshape(-1, d)
            pick = (torch.arange(len(flat), device=flat.device) if opt(cfg, 'guard_full')
                    else torch.randperm(len(flat), device=flat.device)[:cfg['coding_sample']])
            name = 'sigreg_residual' if rows == 'residual+frame_mean' else (
                'sigreg' if cfg['guard'] == 'sigreg' else 'coding_rate')
            out[name] = (cfg['gamma'], self.guard_value(flat[pick]), guard_n(flat[pick]))
        return out

    def guard_value(self, rows):
        """The guard on sampled patch rows: SIGReg (minimized) or the coding rate (maximized)."""
        cfg = self.cfg
        if cfg['guard'] == 'sigreg':
            return sigreg(rows, int(self.sigreg_rng.integers(2 ** 62)), cfg['sigreg_proj'], cfg['sigreg_knots'])
        return coding_rate(rows, cfg['coding_eps'])

    @torch.no_grad()
    def quantize(self, z, update=True):
        """Q's codes (B, T, S, q_dirs) of teacher features z (B, T, S, D). In training the running
        per-direction mean and variance (global batch, all ranks) move toward this batch's first."""
        proj = z.float() @ self.q_dirs
        if self.training and update:
            flat = proj.reshape(-1, proj.shape[-1])
            s = _all_reduce(torch.cat([flat.sum(0), flat.square().sum(0),
                                       flat.new_full((1,), float(len(flat)))]))
            m = s[-1]
            mean = s[:proj.shape[-1]] / m
            var = (s[proj.shape[-1]:-1] / m - mean.square()).clamp_min(1e-8)
            mom = self.cfg['q_momentum'] if self.q_seen > 0 else 0.0
            self.q_mean.lerp_(mean, 1 - mom)
            self.q_var.lerp_(var, 1 - mom)
            self.q_seen += 1
        return torch.bucketize((proj - self.q_mean) * self.q_var.rsqrt(), self.q_edges)

    def encode(self, x, keys=None):
        """Encoder pass. Returns (encoder tokens with CLS, predictor memory over the full
        grid, encoder patch tokens, patch tokens per frame, hidden-site mask (B, SITES) or None).
        keys (B, 2) [epoch, clip index]: per-clip mask generators (cfg clip_seeding)."""
        cfg = self.cfg
        if cfg['mask_ratio'] <= 0:
            tok = self.encoder(x)
            return tok, tok[:, 1:], tok[:, 1:], SITES, None
        b = x.shape[0]
        if keys is not None and opt(cfg, 'clip_seeding'):
            seed = int(getattr(self, 'clip_seed', 0))     # train_nlp sets it from --seed
            vis = torch.cat([tube_block_masks(1, cfg['mask_ratio'], cfg['mask_block_scale'], cfg['mask_block_aspect'],
                                              np.random.default_rng([seed, 1009, int(e), int(i)]))
                             for e, i in keys.tolist()]).to(x.device, non_blocking=True)
        else:
            vis = tube_block_masks(b, cfg['mask_ratio'], cfg['mask_block_scale'], cfg['mask_block_aspect'],
                                   self.mask_rng).to(x.device, non_blocking=True)
        tok, ids = encode_visible(self.encoder, x, vis)
        patches = tok[:, 1:]
        d = patches.shape[-1]
        memory = self.mask_token.to(patches.dtype).expand(b, x.shape[2] * SITES, d)
        memory = memory.scatter(1, ids.unsqueeze(-1).expand(-1, -1, d), patches)
        hidden = torch.ones(b, SITES, dtype=torch.bool, device=x.device).scatter_(1, vis, False)
        return tok, memory, patches, vis.shape[1], hidden

    def forward(self, x, z, targets=None, z_next=None, keys=None):
        """x: normalized B,C,T,H,W. z: teacher features B,T,S,D (unit norm, no grad); z_next: the shifted
        clip's teacher features when next_clip_weight > 0 (target of the horizon-0 branch).
        targets: A only, B,T-first_target,S,K codes for frames first_target..T-1."""
        cfg = self.cfg
        tok, memory, patches, per_frame, hidden = self.encode(x, keys)
        guard_only = opt(cfg, 'pred_weight') == 0
        # guard-only: no predictor, no targets (z may be None); the encoder path, the masked input and the
        # guard rows are the normal ones. A zero term keeps DDP's reducer from waiting on unused parameters.
        pred = {} if guard_only else self.predictor(memory)
        first, parts, total, wsum = self.first_target, {}, 0.0, 0.0
        if cfg['arm'] == 'Q' and not guard_only:
            codes = self.quantize(z)                                # B, T, S, q_dirs
            codes_next = self.quantize(z_next, update=False) if z_next is not None else None
            with torch.no_grad():
                c = codes[:, first:].reshape(-1, codes.shape[-1])
                cnt = torch.zeros(c.shape[1], cfg['q_bins'], device=c.device).scatter_add_(
                    1, c.T, torch.ones_like(c.T, dtype=torch.float))
                prob = cnt / cnt.sum(1, keepdim=True)
                parts['bin_entropy'] = (-(prob * prob.clamp_min(1e-12).log()).sum(1) / math.log(cfg['q_bins'])).mean()
        for h, p in pred.items():
            src = p[:, cfg['burnin']:]                              # sources t in [burnin, T-h)
            lo = cfg['burnin'] + h                                  # targets t+h in [burnin+h, T)
            if cfg['arm'] == 'A' and hidden is None:
                tgt = targets[:, lo - first:]
                loss = chunked_soft_ce(self.head, cfg['student_temp'], src.reshape(-1, src.shape[-1]),
                                       tgt.reshape(-1, tgt.shape[-1]), cfg['ce_rows'])
            elif cfg['arm'] == 'A':
                # hidden sites only; rows of the contiguous targets (B, T-first, S, K) by index
                b, f = src.shape[:2]
                bi, ti, si = torch.nonzero(hidden[:, None, :].expand(b, f, SITES), as_tuple=True)
                xi = (bi * f + ti) * SITES + si
                tix = (bi * targets.shape[1] + ti + lo - first) * SITES + si
                loss = chunked_soft_ce(self.head, cfg['student_temp'], src.reshape(-1, src.shape[-1]),
                                       targets.view(-1, targets.shape[-1]), cfg['ce_rows'], xi, tix)
            elif cfg['arm'] == 'Q':
                b, f = src.shape[:2]
                sel = (hidden[:, None, :].expand(b, f, SITES) if hidden is not None
                       else torch.ones(b, f, SITES, dtype=torch.bool, device=src.device))
                logits = self.head(src[sel]).float().view(-1, cfg['q_bins'])      # rows x dirs, bins
                cz = codes_next if (h == 0 and z_next is not None) else codes
                zz = z_next if (h == 0 and z_next is not None) else z
                tgt = cz[:, lo:][sel].reshape(-1)
                if opt(cfg, 'gate') == 'none':
                    loss = F.cross_entropy(logits, tgt)
                    parts[f'acc{h}'] = (logits.detach().argmax(-1) == tgt).float().mean()
                else:
                    nd = cfg['q_dirs']
                    row = F.cross_entropy(logits, tgt, reduction='none').view(-1, nd).mean(1)   # per token
                    unsolved = None
                    if opt(cfg, 'gate') == 'change_unsolved':
                        with torch.no_grad():
                            acc_p = (logits.argmax(-1) == tgt).float().view(-1, nd).mean(1)
                            acc_c = (codes[:, cfg['burnin']:cfg['num_frames'] - h][sel] == cz[:, lo:][sel]).float().mean(1)
                            uns = torch.zeros(b, f, SITES, dtype=torch.bool, device=src.device)
                            uns[sel] = (acc_p - acc_c) < opt(cfg, 'gate_margin') * (1 - acc_c)
                            unsolved = uns
                    keep = self._gate(x, z, zz, h, lo, sel, unsolved, parts)
                    g = keep[sel].float()
                    loss = (row * g).sum() / g.sum().clamp_min(1)
                    with torch.no_grad():
                        parts[f'gate_loss_dropped{h}'] = (row * (1 - g)).sum() / (1 - g).sum().clamp_min(1)
                        parts[f'acc{h}'] = ((logits.argmax(-1) == tgt).float().view(-1, nd).mean(1) * g).sum() / g.sum().clamp_min(1)
            else:
                zz = z_next if (h == 0 and z_next is not None) else z
                yhat = F.normalize(src.float(), dim=-1)
                err = (yhat - zz[:, lo:].float()).square().sum(-1)   # B, f, S
                if opt(cfg, 'gate') != 'none':
                    b, f = err.shape[:2]
                    hid = (hidden[:, None, :].expand(b, f, SITES) if hidden is not None
                           else torch.ones(b, f, SITES, dtype=torch.bool, device=err.device))
                    unsolved = None
                    if opt(cfg, 'gate') == 'change_unsolved':
                        with torch.no_grad():
                            y = zz[:, lo:].float()
                            e_copy = (y - z[:, cfg['burnin']:cfg['num_frames'] - h].float()).square().sum(-1)
                            unsolved = (e_copy - err.detach()) < opt(cfg, 'gate_margin') * e_copy
                    keep = self._gate(x, z, zz, h, lo, hid, unsolved, parts).float()
                    loss = (err * keep).sum() / keep.sum().clamp_min(1)
                    with torch.no_grad():
                        drop = hid.float() - keep
                        parts[f'gate_loss_dropped{h}'] = (err * drop).sum() / drop.sum().clamp_min(1)
                elif hidden is None:
                    loss = err.mean()
                else:
                    w = hidden[:, None, :].float()
                    loss = (err * w).sum() / (w.sum() * err.shape[1])
            w = 1.0 if h == cfg['horizons'][0] else cfg['aux_weight']
            if h == 0 and z_next is not None and combined_next_clip(cfg):
                w = opt(cfg, 'next_clip_weight')
            total, wsum = total + w * loss, wsum + w
            parts[f'h{h}'] = loss.detach()
        if guard_only:
            loss = 0.0 * sum(p.float().sum() for n, p in self.named_parameters()
                             if not n.startswith(('encoder.', 'straight_head.')))
        else:
            loss = total / wsum
            parts['prediction'] = loss.detach()
        if not guard_only and opt(cfg, 'pred_weight') != 1.0:
            loss = opt(cfg, 'pred_weight') * loss     # 0: guard only; the graph (and DDP's reducer) is kept
        if cfg['arm'] == 'A':
            zt = z[:, first:].reshape(-1, z.shape[-1])
            cl = chunked_soft_ce(self.cluster, cfg['cluster_temp'], zt,
                                 targets.reshape(-1, targets.shape[-1]), cfg['ce_rows'])
            loss = loss + cl                     # touches only the prototypes: z and targets are detached
            parts['cluster'] = cl.detach()
        if cfg['gamma'] > 0 and cfg['guard_rows'] == 'pooled':   # B's guard; also A' (A plus the guard)
            flat = patches[:, self.guard_first * per_frame:].reshape(-1, patches.shape[-1])
            pick = (torch.arange(len(flat), device=flat.device) if opt(cfg, 'guard_full')
                    else torch.randperm(len(flat), device=flat.device)[:cfg['coding_sample']])
            if cfg['guard'] == 'sigreg':
                reg = self.guard_value(flat[pick])
                loss = loss + cfg['gamma'] * reg
                parts['sigreg'] = reg.detach()
                parts['sigreg_per_n'] = reg.detach() / guard_n(flat[pick])   # comparable across row counts
                with torch.no_grad():                    # logged for comparison with the coding-rate runs
                    parts['coding_rate'] = coding_rate(flat[pick].detach(), cfg['coding_eps'])
            else:
                rate = coding_rate(flat[pick], cfg['coding_eps'])
                loss = loss - cfg['gamma'] * rate
                parts['coding_rate'] = rate.detach()
        elif cfg['gamma'] > 0:                   # SIGReg row variants (guard_terms)
            for k, (w, v, n) in self.guard_terms(patches, per_frame).items():
                parts[f'{k}_per_n'] = v.detach() / n
                loss = loss + w * v
                parts[k] = v.detach()
            with torch.no_grad():                        # the pooled test, logged for comparison
                flat = patches[:, self.guard_first * per_frame:].reshape(-1, patches.shape[-1]).detach()
                pick = torch.randperm(len(flat), device=flat.device)[:cfg['coding_sample']]
                if 'sigreg' not in parts:
                    parts['sigreg'] = sigreg(flat[pick], 0, cfg['sigreg_proj'], cfg['sigreg_knots'])
                    parts['sigreg_per_n'] = parts['sigreg'] / guard_n(flat[pick])
                parts['coding_rate'] = coding_rate(flat[pick], cfg['coding_eps'])
        if opt(cfg, 'straight') == 'on':
            st, logs = self.straight_term(patches, per_frame)
            parts.update(logs)
            loss = loss + opt(cfg, 'straight_weight') * st       # weight 0 (calibration): graph kept for DDP
        # CLS stays in the architecture (identical to the LeVJEPA arm) but not in the
        # objective; the zero term keeps DDP's reducer from waiting on its gradient.
        loss = loss + 0.0 * tok[:, 0].float().sum()
        return loss, parts


def calibrate_gamma(student, x, z, targets=None, scale=0.1, z_next=None, keys=None):
    """The guard weight (coding rate or SIGReg, cfg['guard']), as in wave 2: scale x
    ||d prediction / d encoder|| over ||d guard / d encoder||, both unclipped, on one batch
    of an unregularized run. Both gradients are averaged over ranks, as DDP applies them.
    The guard all-reduces its statistic with an autograd-aware all_reduce whose backward
    sums over ranks, so each rank's guard gradient is already the global one. Until
    2026-10-19 the guard gradients were summed instead, which made gamma world-size times
    too small (calibration.json files written before then: the applied guard was
    scale / world of the prediction gradient, 1/8 of the intended 0.1 on 8 GPUs).
    For A (A', A plus the guard) the loss also holds the cluster term, which reaches only
    the prototypes, not the encoder."""
    cfg = student.cfg
    assert cfg['gamma'] == 0 and (cfg['arm'] in ('B', 'Q') or targets is not None)
    params = list(student.encoder.parameters())
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, _ = student(x, z, targets, z_next, keys)
    g_pred = torch.autograd.grad(loss, params, allow_unused=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        _, _, patches, per_frame, _ = student.encode(x, keys)

    def norm(grads, average):
        v = torch.cat([(g if g is not None else torch.zeros_like(p)).float().flatten()
                       for g, p in zip(grads, params)])
        _all_reduce(v)
        if average:
            v /= world
        return float(v.norm())
    dn = norm(g_pred, True)
    extra = {}
    if opt(cfg, 'straight') == 'on' and not opt(cfg, 'straight_weight'):
        st, _ = student.straight_term(patches, per_frame)
        sn = norm(torch.autograd.grad(st, params, allow_unused=True, retain_graph=True), True)
        assert math.isfinite(sn) and sn > 0, sn
        extra = dict(straight_weight=scale * dn / sn, straight_grad_norm=sn, straight_term=float(st),
                     straight_weighting='scale x prediction gradient over the term gradient (own budget)')
    if cfg['guard_rows'] != 'pooled':
        # the training rows (Student.guard_terms); each term gets an equal share of the guard budget:
        # scale / n_terms x ||d prediction|| over its own gradient norm, so neither dominates and the
        # total guard gradient is at most scale x the prediction gradient, as in the pooled runs
        assert cfg['gamma_frame'] == 0
        terms = student.guard_terms(patches, per_frame)
        names = list(terms)
        out = dict(guard=cfg['guard'], guard_rows=cfg['guard_rows'], prediction_grad_norm=dn,
                   prediction_loss=float(loss), scale=scale, grad_average='mean over ranks (fixed 2026-10-19)',
                   term_weighting='each term scale / n_terms of the prediction gradient')
        for i, k in enumerate(names):
            v = terms[k][1]
            rn = norm(torch.autograd.grad(v, params, allow_unused=True, retain_graph=i < len(names) - 1), True)
            assert math.isfinite(rn) and rn > 0, (k, rn)
            out[f'{k}_grad_norm'], out[k] = rn, float(v)
            out[f'{k}_per_n'], out[f'{k}_n'] = float(v) / terms[k][2], terms[k][2]
            g = scale / len(names) * dn / rn
            out['gamma_frame' if k == 'sigreg_frame' and len(names) > 1 else 'gamma'] = g
        out.setdefault('gamma_frame', 0.0)
        assert math.isfinite(dn)
        return out | extra
    flat = patches[:, student.guard_first * per_frame:].reshape(-1, patches.shape[-1])
    pick = (torch.arange(len(flat), device=flat.device) if opt(cfg, 'guard_full')
            else torch.randperm(len(flat), device=flat.device)[:cfg['coding_sample']])
    rate = student.guard_value(flat[pick])
    g_rate = torch.autograd.grad(rate, params, allow_unused=True)
    rn = norm(g_rate, True)
    assert math.isfinite(dn) and math.isfinite(rn) and rn > 0
    return dict(gamma=scale * dn / rn, guard=cfg['guard'], prediction_grad_norm=dn, coding_grad_norm=rn,
                coding_rate=float(rate), prediction_loss=float(loss), scale=scale,
                **({'sigreg_per_n': float(rate) / guard_n(flat[pick]), 'sigreg_n': guard_n(flat[pick])}
                   if cfg['guard'] == 'sigreg' else {}),
                grad_average='mean over ranks (fixed 2026-10-19)') | extra


@torch.no_grad()
def batch_spread(z):
    """Where the variation of teacher features z (B, T, S, D; rank-local batch) lives, over the global
    batch (all ranks): shares of the total variance (mean squared distance to the mean row) that are
    between clips (spread of the per-clip means) and between positions (spread of the per-(t, s) means
    over the batch), and the effective ranks of the per-clip means (global B rows) and the per-frame
    means (global B x T rows). The pooled feature_erank cannot tell clips that collapse onto each other
    from clips that differ: these can. Collective: every rank must call it at the same step."""
    z = z.float()
    b, t, s, d = z.shape
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    sums = _all_reduce(torch.cat([z.sum((0, 1, 2)), z.square().sum().view(1), z.new_full((1,), b)]))
    nb = sums[-1]
    mu = sums[:d] / (nb * t * s)
    total = float(sums[d] / (nb * t * s) - mu.square().sum())
    pos = _all_reduce(z.sum(0)) / nb                                    # t, S, D
    fm = z.mean(2)                                                      # B, T, D
    if world > 1:
        g = [torch.empty_like(fm) for _ in range(world)]
        dist.all_gather(g, fm.contiguous())
        fm = torch.cat(g)
    cm = fm.mean(1)                                                     # B_global, D
    clip = float((cm - mu).square().sum(-1).mean())
    position = float((pos - mu).square().sum(-1).mean())
    return dict(var_between_clips=clip / total, var_between_positions=position / total,
                clip_mean_erank=effective_rank(cm, center=True),
                frame_mean_erank=effective_rank(fm.reshape(-1, d), center=True))


@torch.no_grad()
def effective_rank(x, center):
    """exp(entropy) of the normalized eigenvalue spectrum of x^T x (rows of x, fp32).
    Logged for the teacher's features (centered) and A's prototypes (unit rows, uncentered):
    A's collapse was the prototypes' rank falling from 368 to 42 of 384 over 150 epochs."""
    x = x.float()
    if center:
        x = x - x.mean(0)
    ev = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
    p = ev / ev.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))


@torch.no_grad()
def teacher_features(teacher, x, per_frame=False):
    """Unit-norm teacher features B, T, S, D of a normalized clip x (B, C, T, H, W): the clip
    encoded as one block-causal sequence, or with per_frame every frame encoded alone (T = 1)."""
    b = x.shape[0]
    if per_frame:
        x = x.transpose(1, 2).flatten(0, 1).unsqueeze(2)          # B*T, C, 1, H, W
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tok = teacher(x)[:, 1:]
    return F.normalize(tok.float(), dim=-1).reshape(b, -1, SITES, tok.shape[-1])


@torch.no_grad()
def update_teacher(teacher, encoder, momentum):
    t = [p for p in teacher.parameters()]
    s = [p.detach() for p in encoder.parameters()]
    torch._foreach_lerp_(t, s, 1.0 - momentum)


def teacher_momentum(cfg, progress):
    return 1.0 - (1.0 - cfg['ema_start']) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def learning_rate(cfg, step, steps_per_epoch):
    total = cfg['epochs'] * steps_per_epoch
    warm = cfg['warmup_epochs'] * steps_per_epoch
    peak, low = cfg['lr'], cfg['lr'] * cfg['min_lr_ratio']
    if step < warm:
        return peak * (step + 1) / warm
    if opt(cfg, 'lr_schedule') == 'wsd':
        total = opt(cfg, 'wsd_epochs') * steps_per_epoch
        decay = max(1, round(total * opt(cfg, 'wsd_decay_frac')))
        start, low = total - decay, opt(cfg, 'wsd_min_lr')
        if step < start:
            return peak
        p = min(1.0, (step - start + 1) / decay)
        return low + (peak - low) * 0.5 * (1.0 + math.cos(math.pi * p))
    p = min(1.0, (step - warm) / max(1, total - warm))
    return low + (peak - low) * 0.5 * (1.0 + math.cos(math.pi * p))


def compile_blocks(*modules):
    """torch.compile each LeVJEPA transformer block in place (nn.Module.compile): the block keeps its
    parameters and state_dict keys, so checkpoints, the EMA update and DDP are unchanged. Attention calls
    into _FlexF stay outside the compiled graphs (a graph break), everything else in the block is fused."""
    n = 0
    for mod in modules:
        for m in mod.modules():
            if isinstance(m, vit.Block):
                m.compile(dynamic=False)
                n += 1
    return n


def optimizers(student, cfg, fused=False):
    """Muon on transformer matrices (encoder and predictor blocks), AdamW elsewhere,
    AdamW at half the rate for the prototypes."""
    muon, decay, no_decay, cluster = [], [], [], []
    for n, p in student.named_parameters():
        if n.startswith('cluster.'):
            cluster.append(p)
        elif p.ndim == 2 and ('.blocks.' in n or '.trunk.' in n or '.branch.' in n):
            muon.append(p)
        elif p.ndim >= 2 and 'original0' not in n and n != 'mask_token':
            decay.append(p)
        else:
            no_decay.append(p)
    opts = [torch.optim.Muon(muon, lr=cfg['lr'], weight_decay=cfg['weight_decay'], momentum=0.95,
                             adjust_lr_fn='match_rms_adamw'),
            torch.optim.AdamW([dict(params=decay, weight_decay=cfg['weight_decay']),
                               dict(params=no_decay, weight_decay=0.0)], lr=cfg['lr'], betas=(0.9, 0.95),
                              fused=fused or None)]
    if cluster:
        opts.append(torch.optim.AdamW(cluster, lr=cfg['lr'] * cfg['cluster_lr_mult'],
                                      weight_decay=cfg['cluster_wd'], betas=(0.9, 0.95), fused=fused or None))
    return opts


def set_lr(opts, cfg, lr):
    for i, o in enumerate(opts):
        mult = cfg['cluster_lr_mult'] if i == 2 else 1.0
        for g in o.param_groups:
            g['lr'] = lr * mult
