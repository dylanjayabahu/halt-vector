"""Value-axis core (the one new reusable piece, à la rewards.py).

Pure, side-effect-free building blocks for constructing and reading a "value axis"
(Jiang/Kauvar/Lindsey, arXiv 2606.17056) on *our* model. Reimplements the paper's
difference-of-means recipe + projection in our pinned env (torch 2.5.1 /
transformers 4.48.3) - we do NOT import their code (incompatible deps; their repo
ships no construction code or data anyway).

What lives here (imported by build_value_axis.py and, later, project_value_axis.py):
  - all-layer hidden-state extraction from a single forward
  - char-span -> token-index mapping (to locate the contrast tokens)
  - per-item difference-of-means (Eq. 1) and axis accumulation
  - unit-normalization + cosine projection (Eq. 2)
  - rank-based AUROC for held-out validation (Fig 2a)

NO model loading, NO file IO, NO argparse here - callers own those.
"""
from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. Activation extraction
# ---------------------------------------------------------------------------
@torch.no_grad()
def all_layer_hidden(model, input_ids):
    """One forward with output_hidden_states. Returns a list of length n_layers,
    each a float32 numpy array [seq, hidden] = the residual-stream output of that
    layer (HF hidden_states[1:]; [0] is the embedding, dropped). Single sequence."""
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[1:]                      # drop embedding layer
    return [h[0].float().cpu().numpy() for h in hs]  # [n_layers] x [seq, hidden]


def n_layers_of(model):
    return model.config.num_hidden_layers


# ---------------------------------------------------------------------------
# 2. Token / char-span helpers
# ---------------------------------------------------------------------------
def token_indices_in_char_span(offset_mapping, char_lo, char_hi):
    """Token indices whose [start,end) offsets fall within [char_lo, char_hi).
    Special tokens (offset (0,0)) are skipped."""
    idx = []
    for t, (s, e) in enumerate(offset_mapping):
        if s == e:                                  # special / empty token
            continue
        if s >= char_lo and e <= char_hi:
            idx.append(t)
    return idx


def split_indices_at(offset_mapping, char_lo, char_hi, split_char):
    """Within [char_lo, char_hi), return (pre_idx, post_idx) = token indices before
    vs at/after `split_char` (the criterion-satisfying point). Eq. 1's T_pre / T_post."""
    pre, post = [], []
    for t, (s, e) in enumerate(offset_mapping):
        if s == e or s < char_lo or e > char_hi:
            continue
        (post if s >= split_char else pre).append(t)
    return pre, post


# ---------------------------------------------------------------------------
# 3. Difference-of-means axis (Eq. 1)
# ---------------------------------------------------------------------------
def per_item_diff(hidden_layers, pos_idx, neg_idx):
    """For one item: per-layer (mean over pos tokens - mean over neg tokens).
    Returns [n_layers, hidden], or None if either side is empty."""
    if not pos_idx or not neg_idx:
        return None
    diffs = []
    for h in hidden_layers:                         # h: [seq, hidden]
        diffs.append(h[pos_idx].mean(0) - h[neg_idx].mean(0))
    return np.stack(diffs, 0)                        # [n_layers, hidden]


def accumulate_axis(per_item_diffs):
    """Mean the per-item diffs over items -> the value axis [n_layers, hidden]
    (Eq. 1's outer average over the contrast set C)."""
    arr = np.stack([d for d in per_item_diffs if d is not None], 0)
    return arr.mean(0)                               # [n_layers, hidden]


def unit(v, axis=-1, eps=1e-8):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.clip(n, eps, None)


# ---------------------------------------------------------------------------
# 4. Projection (Eq. 2) + validation (Fig 2a)
# ---------------------------------------------------------------------------
def project_tokens(hidden_layer, axis_unit_layer):
    """Cosine similarity of each token's activation with the (unit) axis, for one
    layer. hidden_layer [seq, hidden], axis_unit_layer [hidden] -> [seq]."""
    h = hidden_layer
    hn = h / np.clip(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8, None)
    return hn @ axis_unit_layer


def auroc(scores, labels):
    """Rank-based AUROC = P(score|pos > score|neg). NaN-safe; NaN if a class empty.
    numpy-native - accepts np.float32/float64 (a Python isinstance(float) filter would
    silently drop np.float32 projections and return NaN everywhere)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    m = np.isfinite(s) & np.isfinite(y)
    s, y = s[m], y[m]
    if s.size == 0:
        return float("nan")
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    # average-tie 1-based ranks: a group of `cnt` values ending at cumulative `csum`
    # occupies ranks (csum-cnt+1 .. csum), mean = (csum-cnt+1 + csum)/2.
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = (csum - cnt + 1 + csum) / 2.0
    ranks = avg[inv]
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def auroc_by_layer(token_scores_by_layer, token_labels):
    """token_scores_by_layer: [n_layers] each a 1-D array of per-token projections
    (concatenated across validation items); token_labels: matching 1/0 (post/pre).
    Returns a list of AUROC per layer."""
    return [auroc(scores, token_labels) for scores in token_scores_by_layer]


def best_layer(aurocs):
    """Index of the layer whose AUROC is furthest from 0.5 (most separating)."""
    powers = [abs(a - 0.5) if a == a else -1.0 for a in aurocs]
    return int(np.argmax(powers))


def cosine_between(axis_a_layer, axis_b_layer):
    """Cosine similarity between two axes at one layer (for the Axis-G vs Axis-M
    alignment headline)."""
    a, b = axis_a_layer, axis_b_layer
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    return float(a @ b / (na * nb))
