"""Depth-local sections for the embedding pipeline (notebook 27).

Aeterna's third entry (public LB 0.6818 -> 0.7369, github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition,
docs/experiments.md and docs/top-five-research.md) runs the public graph separately on 6,400-row sections with a
256-row halo at each end, joins traces of neighbouring sections one to one when their pair F in the overlap is
>= 0.65, and then scores every curve in every 1,600-row band with a window classifier (curve features over the
whole curve + inside the band), cutting rejected bands out of the curve. Only the merge guard
(`embed.ParallelTraceGuard`) and the window classifier's form and fitted weights (`research/window_pruning.py`,
`research/window_validity.json` -> `vendor/aeterna_window_filter.json`) are public; the section decoder and the
stitching here are our own implementation of that description.

Section boundaries fall on multiples of 6,400 rows, i.e. on metric window borders, where cutting a curve is free.
"""
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from . import embed as EM
from .geometry import resample_piece

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW_JSON = os.path.join(HERE, "vendor", "aeterna_window_filter.json")
CORE, HALO, STITCH_F, TAU = 6400, 256, 0.65, 4.0
WINDOW = 1600


# ---------------------------------------------------------------- geometry helpers

def to_parts(curve):
    """Competition-format curve (list of [x, y] / None) -> list of (k, 2) float arrays."""
    out, cur = [], []
    for p in curve:
        if p is None:
            if cur:
                out.append(np.asarray(cur, float))
            cur = []
        else:
            cur.append(p)
    if cur:
        out.append(np.asarray(cur, float))
    return out


def from_parts(parts):
    """List of (k, 2) arrays -> competition-format curve with None between parts (empty list if no part)."""
    out = []
    for p in parts:
        if len(p) < 2:
            continue
        if out:
            out.append(None)
        out.extend(np.asarray(p, float).tolist())
    return out


def clip_to_depth(parts, top, bottom):
    """Aeterna's `clip_to_depth` (`research/window_pruning.py`, Apache-2.0): clip parts to the closed row range
    [top, bottom], interpolating the end points, without bridging excursions out of the range or existing gaps."""
    pieces = []
    for part in parts:
        part = np.asarray(part, float)
        if len(part) < 2:
            continue
        y = part[:, 1]
        if y.max() < top or y.min() > bottom:
            continue
        if y.min() >= top and y.max() <= bottom:
            pieces.append(part)
            continue
        a, b = part[:-1], part[1:]
        dy = b[:, 1] - a[:, 1]
        moving = dy != 0
        t, u = np.zeros(len(dy)), np.ones(len(dy))
        t[moving] = (top - a[moving, 1]) / dy[moving]
        u[moving] = (bottom - a[moving, 1]) / dy[moving]
        lo, hi = np.maximum(np.minimum(t, u), 0), np.minimum(np.maximum(t, u), 1)
        inside = (lo < hi) & (moving | ((a[:, 1] >= top) & (a[:, 1] <= bottom)))
        idx = np.flatnonzero(inside)
        if not len(idx):
            continue
        split = (np.diff(idx) > 1) | (hi[idx[:-1]] < 1) | (lo[idx[1:]] > 0)
        for g in np.split(idx, np.flatnonzero(split) + 1):
            f, l = g[0], g[-1]
            start = a[f] + lo[f] * (b[f] - a[f])
            end = a[l] + hi[l] * (b[l] - a[l])
            pieces.append(np.vstack((start, b[g[:-1]], end)))
    return pieces


def _points(parts):
    ps = [resample_piece(p, 1.0) for p in parts if len(p) > 1]
    return np.concatenate(ps) if ps else np.zeros((0, 2))


def pair_f(pa, pb, tau=TAU):
    """F of two point sets: harmonic mean of the share of each within tau px of the other (the metric's pair F)."""
    if not len(pa) or not len(pb):
        return 0.0
    ra = (cKDTree(pb).query(pa, distance_upper_bound=tau)[0] <= tau).mean()
    rb = (cKDTree(pa).query(pb, distance_upper_bound=tau)[0] <= tau).mean()
    return 2 * ra * rb / (ra + rb) if ra + rb else 0.0


# ---------------------------------------------------------------- section decoder

def section_curves(prob, feats, params=None, guard=True, core=CORE, halo=HALO, stitch_f=STITCH_F):
    """Run the public graph on every `core`-row section (+ `halo` rows each side), clip each section's curves to
    its core rows and join curves of neighbouring sections one to one (Hungarian on the pair F of their points in
    the 2 x halo overlap, F >= stitch_f). Returns competition-format curves (parts limited like the metric)."""
    H = prob.shape[0]
    py, px, pe = feats
    graph = EM.load_graph(guard=guard)["curves_v2"]
    p = {"GAP_MAX": 300, **(params or {})}
    order = np.argsort(py, kind="stable")
    py, px, pe = py[order], px[order], pe[order]
    secs = []                                     # per section: list of (core parts, overlap points top, bottom)
    for s in range(0, H, core):
        r0, r1 = max(0, s - halo), min(H, s + core + halo)
        lo, hi = np.searchsorted(py, r0, "left"), np.searchsorted(py, r1, "left")
        sub = (py[lo:hi] - r0, px[lo:hi], pe[lo:hi])
        out = []
        for c in graph(prob[r0:r1], sub, p):
            parts = [q + np.array([0.0, r0]) for q in to_parts(c)]
            kept = clip_to_depth(parts, s, min(s + core, H))
            if not kept:
                continue
            top = _points(clip_to_depth(parts, s - halo, s + halo)) if s > 0 else np.zeros((0, 2))
            bot = _points(clip_to_depth(parts, s + core - halo, s + core + halo)) if s + core < H else np.zeros((0, 2))
            out.append((kept, top, bot))
        secs.append(out)
    # union-find over (section, curve)
    ids = [(i, j) for i, sec in enumerate(secs) for j in range(len(sec))]
    parent = {k: k for k in ids}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i in range(len(secs) - 1):
        A, B = secs[i], secs[i + 1]
        ia = [j for j, c in enumerate(A) if len(c[2])]
        ib = [j for j, c in enumerate(B) if len(c[1])]
        if not ia or not ib:
            continue
        F = np.zeros((len(ia), len(ib)))
        for u, ja in enumerate(ia):
            ya = A[ja][2][:, 1]
            for v, jb in enumerate(ib):
                yb = B[jb][1][:, 1]
                if ya.max() < yb.min() or yb.max() < ya.min():
                    continue
                F[u, v] = pair_f(A[ja][2], B[jb][1])
        gi, gj = linear_sum_assignment(-F)
        for u, v in zip(gi, gj):
            if F[u, v] >= stitch_f:
                parent[find((i + 1, ib[v]))] = find((i, ia[u]))
    chains = {}
    for k in ids:                                  # ids are in section order -> parts stay in depth order
        chains.setdefault(find(k), []).extend(secs[k[0]][k[1]][0])
    curves = [from_parts(parts) for parts in chains.values()]
    return EM.limit_parts([c for c in curves if c])


# ---------------------------------------------------------------- window classifier

def window_model(path=WINDOW_JSON):
    return json.load(open(path))


def window_features(curves, prob, metric=None, width=WINDOW):
    """[(curve index, band index, 16 features)]: Aeterna's eight curve features (`embed.curve_features`) of the whole
    curve followed by the same eight inside the band [k * width, (k + 1) * width], for every band a curve enters."""
    sample = getattr(metric, "_sample", None)
    H = prob.shape[0]
    rows = []
    for i, c in enumerate(curves):
        parts = [q for q in (to_parts(c) if c and not isinstance(c[0], np.ndarray) else c) if len(q) > 1]
        if not parts:
            continue
        g, _ = EM.curve_features(parts, prob, sample)
        first = max(0, int(min(q[:, 1].min() for q in parts)) // width)
        last = min((H - 1) // width, int(max(q[:, 1].max() for q in parts)) // width)
        for k in range(first, last + 1):
            loc = clip_to_depth(parts, k * width, (k + 1) * width)
            if loc:
                f, _ = EM.curve_features(loc, prob, sample)
                rows.append((i, k, list(g) + list(f)))
    return rows


def window_proba(X, model):
    """Published logistic window model (`aeterna_window_filter.json`) on (n, 16) features."""
    beta, mu, sd = (np.asarray(model[k], float) for k in ("beta", "mu", "sd"))
    z = (np.asarray(X, float) - mu) / sd
    return 1 / (1 + np.exp(-(beta[0] + z @ beta[1:])))


def drop_windows(curves, reject, width=WINDOW, return_index=False):
    """Cut the bands {(curve index, band)} in `reject` out of the curves (explicit gaps, ids kept; curves with
    nothing left are dropped). `return_index`: also the input index of every output curve."""
    by = {}
    for i, k in reject:
        by.setdefault(i, []).append(k)
    out, idx = [], []
    for i, c in enumerate(curves):
        if i not in by:
            out.append(c)
            idx.append(i)
            continue
        parts = to_parts(c)
        end = max(q[:, 1].max() for q in parts)
        kept, top = [], -np.inf
        for k in sorted(by[i]):
            if top < k * width:
                kept.extend(clip_to_depth(parts, top, k * width))
            top = (k + 1) * width
        if top < end:
            kept.extend(clip_to_depth(parts, top, end))
        c2 = from_parts(kept)
        if c2:
            out.append(c2)
            idx.append(i)
    return (EM.limit_parts(out), idx) if return_index else EM.limit_parts(out)


def window_prune(curves, prob, model=None, threshold=None, metric=None, proba=None):
    """Window classifier: drop every (curve, band) with P < threshold. `proba(X) -> P` overrides the published
    logistic model (for our refit ones)."""
    model = model or window_model()
    thr = model["threshold"] if threshold is None else threshold
    rows = window_features(curves, prob, metric)
    if not rows:
        return curves
    X = np.array([r[2] for r in rows])
    P = proba(X) if proba is not None else window_proba(X, model)
    return drop_windows(curves, [(r[0], r[1]) for r, q in zip(rows, P) if q < thr])


def cap_curves(curves, prob, max_curves=300, metric=None):
    """Keep at most `max_curves` curves, by Aeterna's P(match) (highest first, input order kept)."""
    if len(curves) <= max_curves:
        return curves
    p = EM.match_probas([to_parts(c) for c in curves], prob, metric=metric)
    keep = np.sort(np.argsort(-p, kind="stable")[:max_curves])
    return [curves[i] for i in keep]


# ---------------------------------------------------------------- labels / helpers for notebook 27

def window_labels(curves, gt, zone, with_f=False):
    """{(curve index, window): 1 if the metric's matching pairs that in-zone piece with a truth curve, else 0} for
    every (curve, window) the metric sees (pieces >= 50 points in the zone, rule "piece").
    `with_f`: also {(curve index, window): F of its matched pair (0 if unmatched)} and {window: truth curves}."""
    from . import data as D
    from .coincide import _F, _match
    from .evaluate import window_points
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    zone = D.parse_zone(zone) if isinstance(zone, str) else zone
    cs = [to_parts(c) for c in curves]
    gw, pw = window_points(gt, zone), window_points(cs, zone)
    out, fv = {}, {}
    for w, P in pw.items():
        G = gw.get(w, [])
        hit = {}
        if G:
            F, _ = _F(G, P)
            hit = {P[p][0]: float(F[g, p]) for g, p in _match(F).items()}
        out.update({(k, w): int(k in hit) for k, _ in P})
        fv.update({(k, w): hit.get(k, 0.0) for k, _ in P})
    if with_f:
        return out, fv, {w: len(G) for w, G in gw.items()}
    return out


# ---------------------------------------------------------------- per-window selection (notebook 29)

def band_pairs(curves, ik, width=WINDOW, tau=TAU, min_share=0.05):
    """Overlap between candidates inside the same band: arrays (a, b, s) of row indices into `ik` (a list of
    (curve index, band)) with s = share of row a's band points (1 px resampling) within `tau` px of row b's, for
    pairs in one band with s >= `min_share`. Duplicates and fragments of one trace show up as large s."""
    parts = {}
    pts = []
    for i, k in ik:
        if i not in parts:
            parts[i] = to_parts(curves[i]) if curves[i] and not isinstance(curves[i][0], np.ndarray) else curves[i]
        pts.append(_points(clip_to_depth(parts[i], k * width, (k + 1) * width)))
    by = {}
    for r, (_, k) in enumerate(ik):
        if len(pts[r]):
            by.setdefault(k, []).append(r)
    A, B, S = [], [], []
    trees = {}
    for rs in by.values():
        if len(rs) < 2:
            continue
        lo = np.array([pts[r].min(0) for r in rs])
        hi = np.array([pts[r].max(0) for r in rs])
        near = ((lo[:, None] <= hi[None] + tau) & (lo[None] <= hi[:, None] + tau)).all(-1)
        np.fill_diagonal(near, False)
        for x, y in zip(*np.nonzero(near)):
            a, b = rs[x], rs[y]
            if b not in trees:
                trees[b] = cKDTree(pts[b])
            s = float((trees[b].query(pts[a], distance_upper_bound=tau + 1e-6)[0] <= tau).mean())
            if s >= min_share:
                A.append(a); B.append(b); S.append(s)
    return np.array(A, np.int32), np.array(B, np.int32), np.array(S, np.float32)


CTX = ["p1", "rank", "gap_max", "sum_p", "n_band", "cov_hi", "cov_lo", "covers_hi"]


def context_features(k, P, pairs):
    """Window-context features per row, given rows' bands `k` and first-stage P(match) `P`: P itself, its rank in the
    band (0 = best), P - max P of the band, sum of P and number of candidates in the band, the largest share of the
    row covered by a higher-P / lower-P candidate of the band, and the largest share of a higher-P candidate that the
    row covers (from `band_pairs`)."""
    k, P = np.asarray(k), np.asarray(P, float)
    n = len(P)
    out = np.zeros((n, len(CTX)))
    out[:, 0] = P
    if not n:
        return out
    order = np.lexsort((-P, k))
    ks = k[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    sizes = np.diff(np.r_[starts, n])
    rank = np.arange(n) - np.repeat(starts, sizes)
    out[order, 1] = rank
    mx = np.maximum.reduceat(P[order], starts)
    sm = np.add.reduceat(P[order], starts)
    out[order, 2] = P[order] - np.repeat(mx, sizes)
    out[order, 3] = np.repeat(sm, sizes)
    out[order, 4] = np.repeat(sizes, sizes)
    a, b, s = pairs
    if len(a):
        hi = P[b] > P[a]
        np.maximum.at(out[:, 5], a[hi], s[hi])
        np.maximum.at(out[:, 6], a[~hi], s[~hi])
        # covers_hi of row r: largest share of a higher-P row q that lies near r -> pairs (a=q, b=r) with P[q] > P[r]
        lo = P[a] > P[b]
        np.maximum.at(out[:, 7], b[lo], s[lo])
    return out


def epq_keep(k, P, scale=1.0, add=0.0):
    """Expected-score selection per band: with E[truth curves] ~ N = scale * sum(P) + add, keep the top m candidates
    of the band (by P) that maximise sum(P of kept) / (N + m), the expected window score under
    score = sum F / (0.5 * (truth + kept)). Sparse bands get a higher bar than crowded ones."""
    k, P = np.asarray(k), np.asarray(P, float)
    keep = np.zeros(len(P), bool)
    if not len(P):
        return keep
    order = np.lexsort((-P, k))
    ks = k[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    ends = np.r_[starts[1:], len(P)]
    for s0, e0 in zip(starts, ends):
        p = P[order[s0:e0]]
        cs = np.cumsum(p)
        m = int(np.argmax(cs / (scale * cs[-1] + add + np.arange(1, len(p) + 1)))) + 1
        keep[order[s0:s0 + m]] = True
    return keep


def proxy_score(wells, keep):
    """Fast stand-in for the official score of a per-row keep mask, from the labelled rows: per window with truth,
    sum F of kept matched rows / (0.5 * (truth curves + kept rows the metric sees)); mean over windows, then wells.
    `wells`: {well: {"k", "y", "f", "ngt"}}, `keep`: {well: bool mask}. Ignores re-matching after drops."""
    out = []
    for w, r in wells.items():
        k, y, f, m = np.asarray(r["k"]), np.asarray(r["y"]), np.asarray(r["f"]), np.asarray(keep[w], bool)
        seen = (y >= 0) & m
        sc = []
        for win, ng in r["ngt"].items():
            sel = seen & (k == win)
            d = 0.5 * (ng + sel.sum())
            sc.append(f[sel].sum() / d if d else 0.0)
        out.append(np.mean(sc) if sc else np.nan)
    return float(np.nanmean(out))


def ranked_index(curves, prob, metric=None, **kw):
    """Indices of the curves Aeterna's ranked filter keeps (`embed.ranked_filter`, input order)."""
    kept = {id(c) for c in EM.ranked_filter(curves, prob, metric=metric, **kw)}
    return [i for i, c in enumerate(curves) if id(c) in kept]


def load_window_card(path, name=None):
    """{"model", "threshold", "pool", "params"} of a refit window classifier saved by `scripts/sections_hpc.py`
    (card.pkl; `name` = one of its refit variants, default the best one)."""
    import pickle
    card = pickle.load(open(path, "rb"))
    r = card["refit"][name or card["best"]]
    return {"model": r["model"], "threshold": r["threshold"], "pool": r["pool"], "params": card["params"]}


def refit_proba(m, X):
    """P(matched) of a refit window model (logistic, or the logistic + HGB average) on (n, 16) features."""
    if not len(X):
        return np.zeros(0)
    p = m["lr"].predict_proba(X)[:, 1]
    if m["kind"] == "avg":
        p = 0.5 * p + 0.5 * m["hgb"].predict_proba(X)[:, 1]
    return p


def finish_sections(curves, prob, rows, P, threshold, metric=None, max_curves=300):
    """Window pruning (drop every (curve, band) with P < threshold; `rows` from `window_features`) and the curve
    cap by P(match) of the pruned curves: the test-time version of sections_hpc's `build` (all-candidates pool)."""
    rej = [(int(r[0]), int(r[1])) for r, p in zip(rows, P) if p < threshold]
    cs = drop_windows(curves, rej) if rej else curves
    return cap_curves(cs, prob, max_curves, metric) if len(cs) > max_curves else cs


def section_job(prob, feats, params, card, metric=None):
    """One test well: sections + window features + refit window classifier (all candidates) + cap ->
    (final curves in competition format, number of candidates)."""
    cs = section_curves(prob, feats, params, guard=True)
    rows = window_features(cs, prob, metric)
    P = refit_proba(card["model"], np.array([r[2] for r in rows], float).reshape(-1, 16))
    return finish_sections(cs, prob, rows, P, card["threshold"], metric), len(cs)
