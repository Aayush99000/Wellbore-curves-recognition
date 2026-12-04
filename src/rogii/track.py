"""Mask -> curves by tracking horizontal runs from top to bottom.

Annotated curves never go upward, so in every row a curve occupies one horizontal *run* of mask pixels
(a wide run is a horizontal swing). This replaces the baseline's skeleton, which shatters jagged curves
into millions of tiny chains that the metric then drops (pieces < 50 px).

1. runs:     every row of the mask -> its runs [x0, x1];
2. links:    runs in consecutive rows that touch (8-connectivity);
3. segments: maximal chains where each link is one-to-one (no other run touches) -> long pieces;
4. junctions: where segments meet (two curves touch, cross or branch) the incoming curves are matched to
   the outgoing segments (Hungarian) by extrapolated position and colour. Extra incoming curves *share*
   an outgoing segment (two curves on top of each other); extra outgoing segments start new curves;
5. gaps:     curve ends are joined to curve starts further down (small dx, similar colour), with null;
6. points:   per run its centre, or both ends if it is wide; vertices on straight runs dropped.

With `emb` (sparse per-pixel embeddings from a U-Net embedding head, see `rogii.model`) every segment also
gets the mean embedding of its pixels; the distance between embeddings is added to the junction cost
(`w_emb` px per unit) and gates gap links (`gap_emb`). Segments without embedded pixels fall back to
position and colour only.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFAULTS = dict(
    K=20,             # rows used for a segment's end position / slope
    dy_max=100,       # cap on extrapolation distance (rows)
    slope_max=2.0,    # cap on |dx/dy| used for extrapolation
    w_col=0.15,       # cost per unit of RGB distance (px-equivalent)
    share_max=40.0,   # extra incoming curves share an outgoing segment only if |dx| <= this (px); else they end
    share=True,       # allow sharing at all
    dedup_tails=True, # trim shared tails that run to the end alongside another curve
    swap_dead_ends=True,
    share_min_len=50, # ... and only for curves with >= this many rows on segments of their own (a short branch of
                      # a jagged stroke that rejoins its curve must end there, not live on as a duplicate)
    loop_max=300,     # branch curves up to this many own rows that merge back are folded into their parent
    gap_link=True,
    bridge_max=40,    # gaps up to this many rows are bridged with a straight segment instead of a null
    gap_max=1500, gap_dx=6.0, gap_dx_slope=0.06, gap_col=110.0,
    w_emb=10.0,       # junction cost per unit of embedding distance (px-equivalent); curves are trained ~3 apart
    gap_emb=1.5,      # gap links only between segments whose embeddings are closer than this
    w_gap_emb=2.0,    # gap-link cost per unit of embedding distance
    gap_p_min=0.5,    # with a learned linker: gap links need at least this probability
    wide=6,           # runs wider than this emit both ends
    simplify=True,    # drop vertices on straight runs
    min_len=50.0,
    max_curves=300,
)


def mask_runs(mask, chunk=20000):
    """Runs of True pixels per row: (y, x0, x1) int arrays, sorted by y then x0."""
    H, W = mask.shape
    ys, x0s, x1s = [], [], []
    for r0 in range(0, H, chunk):
        m = mask[r0:r0 + chunk].astype(np.int8)
        z = np.zeros((m.shape[0], 1), np.int8)
        d = np.diff(np.concatenate([z, m, z], 1), axis=1)
        sy, sx = np.nonzero(d == 1)
        _, ex = np.nonzero(d == -1)
        ys.append(sy + r0); x0s.append(sx); x1s.append(ex - 1)
    return np.concatenate(ys), np.concatenate(x0s), np.concatenate(x1s)


def run_links(y, x0, x1):
    """Edges (a, b): run a in row r touches run b in row r + 1."""
    big = np.int64(1 << 21)
    S = y.astype(np.int64) * big + x0
    E = y.astype(np.int64) * big + x1
    nxt = (y.astype(np.int64) + 1) * big
    lo = np.searchsorted(E, nxt + x0 - 1, side="left")
    hi = np.searchsorted(S, nxt + x1 + 1, side="right")
    cnt = np.maximum(hi - lo, 0)
    a = np.repeat(np.arange(len(y)), cnt)
    b = (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)) + np.repeat(lo, cnt)
    return a, b


class _Segs:
    """Segments: chains of runs with one-to-one links."""

    def __init__(self, y, x0, x1, a, b, image, K, wide=6, slope_max=2.0, emb=None):
        n = len(y)
        outd = np.bincount(a, minlength=n)
        ind = np.bincount(b, minlength=n)
        chain = (outd[a] == 1) & (ind[b] == 1)
        _, lab = connected_components(coo_matrix((np.ones(chain.sum(), np.int8), (a[chain], b[chain])), shape=(n, n)),
                                      directed=False)
        order = np.lexsort((y, lab))
        self.order, self.lab = order, lab
        sl = lab[order]
        starts = np.flatnonzero(np.r_[True, sl[1:] != sl[:-1]])
        ends = np.r_[starts[1:], n] - 1
        self.n = len(starts)
        # segment ids renumbered to 0..n-1 in `order` positions
        sid = np.empty(n, np.int64)
        sid[order] = np.repeat(np.arange(self.n), ends - starts + 1)
        self.sid = sid
        self.first, self.last = starts, ends
        self.top = y[order[starts]]
        self.bot = y[order[ends]]
        self.len = ends - starts + 1
        xc = (x0 + x1) / 2.0
        xs = xc[order]
        # positions from narrow runs only (a wide run is a swing or two curves side by side); fall back to all
        nw = ((x1 - x0)[order] <= wide).astype(float)
        cw, cx = np.r_[0.0, np.cumsum(nw)], np.r_[0.0, np.cumsum(xs * nw)]
        ca = np.r_[0.0, np.cumsum(xs)]

        def mean(i, j):
            w = cw[j] - cw[i]
            return np.where(w > 0, (cx[j] - cx[i]) / np.maximum(w, 1e-9), (ca[j] - ca[i]) / np.maximum(j - i, 1))
        k = np.minimum(K, self.len)
        self.x_top = mean(starts, starts + k)
        self.x_bot = mean(ends + 1 - k, ends + 1)
        k2 = np.minimum(K, self.len // 2)
        has = k2 >= 5
        self.slope_top = np.clip(np.where(has, (mean(starts + k2, starts + 2 * k2) - mean(starts, starts + k2)) / np.maximum(k2, 1), 0.0), -slope_max, slope_max)
        self.slope_bot = np.clip(np.where(has, (mean(ends + 1 - k2, ends + 1) - mean(ends + 1 - 2 * k2, ends + 1 - k2)) / np.maximum(k2, 1), 0.0), -slope_max, slope_max)
        if image is not None:      # mean colour at the centres of narrow runs (wide ones may be two curves or a swing)
            col = image[y[order], np.clip(np.rint(xs).astype(int), 0, image.shape[1] - 1)].astype(float)
            seg_of = np.repeat(np.arange(self.n), self.len)
            narrow = ((x1 - x0)[order] <= 4).astype(float)
            wsum = np.bincount(seg_of, weights=narrow, minlength=self.n)
            use = np.where(wsum[seg_of] > 0, narrow, 1.0)
            tot = np.bincount(seg_of, weights=use, minlength=self.n)
            self.col = np.stack([np.bincount(seg_of, weights=col[:, c] * use, minlength=self.n) for c in range(3)], 1) / tot[:, None]
        else:
            self.col = np.zeros((self.n, 3))
        self.emb, self.has_emb = None, np.zeros(self.n, bool)
        if emb is not None and len(emb[0]):
            py, px, pe = emb
            big = np.int64(1 << 21)
            key = py.astype(np.int64) * big + px.astype(np.int64)
            r = np.searchsorted(y.astype(np.int64) * big + x0, key, side="right") - 1
            ok = r >= 0
            r = np.clip(r, 0, len(y) - 1)
            ok &= (y[r] == py) & (px <= x1[r])
            sg = sid[r[ok]]
            v = pe[ok].astype(np.float64)
            cnt = np.bincount(sg, minlength=self.n).astype(float)
            self.emb = np.stack([np.bincount(sg, weights=v[:, d], minlength=self.n) for d in range(v.shape[1])], 1)
            self.has_emb = cnt > 0
            self.emb[self.has_emb] /= cnt[self.has_emb, None]
        self.y, self.x0, self.x1 = y, x0, x1

    def emb_dist(self, i, j):
        """Embedding distance between segments i and j (arrays broadcast); 0 where either has none."""
        if self.emb is None:
            return np.zeros(np.broadcast(np.asarray(i), np.asarray(j)).shape)
        d = np.linalg.norm(self.emb[i] - self.emb[j], axis=-1)
        return np.where(self.has_emb[i] & self.has_emb[j], d, 0.0)

    def points(self, s, wide):
        idx = self.order[self.first[s]:self.last[s] + 1]
        y, x0, x1 = self.y[idx], self.x0[idx], self.x1[idx]
        w = x1 - x0
        two = w > wide
        n = np.where(two, 2, 1)
        py = np.repeat(y, n).astype(float)
        px = np.repeat((x0 + x1) / 2.0, n)
        pos = np.cumsum(n) - n
        px[pos[two]] = x0[two]
        px[pos[two] + 1] = x1[two]
        return np.column_stack([px, py])


JUNCTION_FEATURES_V1 = ["dx_abs", "dx", "dy", "slope_in", "slope_out", "slope_diff", "col", "log_len_in",
                        "log_len_out", "n_in", "n_out", "dx_minus_row_min", "dx_minus_col_min", "col_minus_row_min",
                        "x_out"]
# v2 (appended): support / width / ink share of both segments, colour of the incoming curve's last K rows vs the
# outgoing segment's first K rows, extrapolation over a long (<= 100 row) baseline, and the bridge through the
# junction (probability, mask, ink of the incoming curve's colour). -1 where the input is missing.
JUNCTION_FEATURES = JUNCTION_FEATURES_V1 + ["sup_in", "sup_out", "wid_in", "wid_out", "col_local", "dx_long",
                                            "slope_long_diff", "ink_in", "ink_out", "br_mean", "br_mask", "br_ink"]
GAP_FEATURES_V1 = ["gap", "dx", "dx_rel", "col", "slope_end", "slope_start", "slope_diff", "log_len_end",
                   "log_len_start", "n_cand", "dx_minus_min", "x_end"]
# v2 (appended, so a linker trained on the first 12 still works): competition for the start, curve-level
# length, segment width / support, and what lies on the straight bridge from the end to the start
# (probability map, mask, ink of the curve's colour). -1 where the input is missing (no prob / image).
GAP_FEATURES = GAP_FEATURES_V1 + ["dx_signed", "same_window", "n_cand_rev", "dx_minus_min_rev",
                                  "log_len_start_curve", "wid_end", "wid_start", "sup_end", "sup_start",
                                  "br_mean", "br_min", "br_frac10", "br_frac50", "br_mask", "br_ink"]
BRIDGE_SAMPLES, BRIDGE_HALF, INK_COL, BRIDGE_CHUNK, LONG_K = 32, 3, 60, 4096, 100


def track_curves(mask, image=None, return_info=False, emb=None, linker=None, collect=None, prob=None, **kw):
    """Curves (lists of (k, 2) [x, y] pieces) from a boolean mask. `image` (H, W, 3) adds colour cues,
    `emb` = (rows, cols, values) per-pixel embeddings adds instance cues. `linker` (see `rogii.linker`)
    replaces the hand-set junction and gap costs by learned probabilities; `collect` (a dict) receives the
    candidate decisions and their features, for training such a linker. `prob` (H, W) uint8, the map the
    mask was cut from, feeds the linker features (support, probability along bridges)."""
    return track_runs(*mask_runs(mask), image=image, return_info=return_info, emb=emb, linker=linker,
                      collect=collect, mask=mask, prob=prob, **kw)


def _seg_extra(S, prob, image, K, slope_max):
    """Per-segment statistics for the linker features (computed once per well, cached on S)."""
    if getattr(S, "extra", None) is not None:
        return S.extra
    idx = S.order
    seg_of = np.repeat(np.arange(S.n), S.len)
    xs = (S.x0[idx] + S.x1[idx]) / 2.0
    e = {"wid": np.bincount(seg_of, weights=(S.x1[idx] - S.x0[idx] + 1).astype(float), minlength=S.n) / S.len}
    if prob is not None:
        xi = np.clip(np.rint(xs).astype(int), 0, prob.shape[1] - 1)
        e["sup"] = np.bincount(seg_of, weights=prob[S.y[idx], xi].astype(float), minlength=S.n) / S.len / 255.0
    else:
        e["sup"] = np.full(S.n, -1.0)
    first, last = S.first, S.last
    if image is not None:
        xi = np.clip(np.rint(xs).astype(int), 0, image.shape[1] - 1)
        pix = image[S.y[idx], xi].astype(float)                                   # centre pixel of every run
        H, W = image.shape[:2]
        bg = np.median(image[::max(1, H // 400), ::max(1, W // 100)].reshape(-1, 3), axis=0)
        ink = (np.linalg.norm(pix - bg, axis=1) > INK_COL).astype(float)
        e["ink"] = np.bincount(seg_of, weights=ink, minlength=S.n) / S.len
        cs = np.vstack([np.zeros((1, 3)), np.cumsum(pix, axis=0)])
        k = np.minimum(K, S.len)
        e["col_top"] = (cs[first + k] - cs[first]) / k[:, None]
        e["col_bot"] = (cs[last + 1] - cs[last + 1 - k]) / k[:, None]
    else:
        e["ink"] = np.full(S.n, -1.0)
        e["col_top"] = e["col_bot"] = np.zeros((S.n, 3))
    cx = np.r_[0.0, np.cumsum(xs)]

    def mean(i, j):
        return (cx[j] - cx[i]) / np.maximum(j - i, 1)
    kl = np.minimum(LONG_K, S.len // 2)
    k1 = np.maximum(kl, 1)
    has = kl >= 5
    e["x_top_l"] = mean(first, first + k1)
    e["x_bot_l"] = mean(last + 1 - k1, last + 1)
    # windows clipped to the segment's own runs (short segments would reach past the end of the run arrays;
    # their slope is 0 anyway: `has` needs >= 10 rows, where 2 * k1 <= len)
    hi = np.minimum(first + 2 * k1, last + 1)
    lo = np.maximum(last + 1 - 2 * k1, first)
    e["sl_top_l"] = np.clip(np.where(has, (mean(np.minimum(first + k1, hi), hi) - e["x_top_l"]) / k1, 0.0), -slope_max, slope_max)
    e["sl_bot_l"] = np.clip(np.where(has, (e["x_bot_l"] - mean(lo, np.maximum(last + 1 - k1, lo))) / k1, 0.0), -slope_max, slope_max)
    e["k_l"] = k1.astype(float)
    S.extra = e
    return e


def _bridge(S, a, b, col_seg, mask, prob, image):
    """(m, 6) samples on the straight line from the centre of segment a's last run to the centre of segment
    b's first run (a above b): probability mean / min / share >= 0.1 / share >= 0.5, mask share, share of
    rows with ink close to segment col_seg's colour; within +-BRIDGE_HALF px. -1 where an input is missing."""
    m = len(a)
    br = np.full((m, 6), -1.0)
    ref = mask if mask is not None else prob
    if ref is None or m == 0:
        return br
    H, W = ref.shape[:2]
    idx = S.order
    ia, ib = idx[S.last[a]], idx[S.first[b]]
    xa, xb = (S.x0[ia] + S.x1[ia]) / 2.0, (S.x0[ib] + S.x1[ib]) / 2.0
    by = S.bot[a].astype(float)
    gap = S.top[b] - by
    t = (np.arange(BRIDGE_SAMPLES) + 0.5) / BRIDGE_SAMPLES
    ox = np.arange(-BRIDGE_HALF, BRIDGE_HALF + 1)
    col = np.rint(S.col).astype(np.int32)
    for c0 in range(0, m, BRIDGE_CHUNK):          # bounded memory: crowded wells have 10^5-10^6 candidates
        s = slice(c0, c0 + BRIDGE_CHUNK)
        ry = np.clip(np.rint(by[s, None] + t * gap[s, None]).astype(np.int64), 0, H - 1)          # (k, T)
        rx = xa[s, None] + t * (xb[s] - xa[s])[:, None]
        px = np.clip(np.rint(rx[:, :, None] + ox).astype(np.int64), 0, W - 1)                     # (k, T, 7)
        py = np.broadcast_to(ry[:, :, None], px.shape)
        if prob is not None:
            v = prob[py, px].max(2)
            br[s, 0] = v.mean(1) / 255.0
            br[s, 1] = v.min(1) / 255.0
            br[s, 2] = (v >= 26).mean(1)
            br[s, 3] = (v >= 128).mean(1)
        if mask is not None:
            br[s, 4] = mask[py, px].any(2).mean(1)
        if image is not None:
            d2 = ((image[py, px].astype(np.int32) - col[col_seg[s]][:, None, None, :]) ** 2).sum(3)
            br[s, 5] = (d2.min(2) <= INK_COL ** 2).mean(1)
    return br


def _junction_extra(S, ex, O, Tt, DYr, mask, prob, image):
    """The v2 columns of JUNCTION_FEATURES for (incoming own segment O, outgoing segment Tt) rows."""
    xo = ex["x_bot_l"][O] + ex["sl_bot_l"][O] * (DYr + ex["k_l"][O] / 2)
    xt = ex["x_top_l"][Tt] - ex["sl_top_l"][Tt] * ex["k_l"][Tt] / 2
    cl = np.linalg.norm(ex["col_bot"][O] - ex["col_top"][Tt], axis=1) if image is not None else np.full(len(O), -1.0)
    br = _bridge(S, O, Tt, O, mask, prob, image)
    return np.column_stack([ex["sup"][O], ex["sup"][Tt], ex["wid"][O], ex["wid"][Tt], cl, np.abs(xo - xt),
                            np.abs(ex["sl_bot_l"][O] - ex["sl_top_l"][Tt]), ex["ink"][O], ex["ink"][Tt],
                            br[:, 0], br[:, 4], br[:, 5]])


def _gap_features(S, gid, cc, ee, last, sg, sc, gap, dx, sdx, lim, cd, own_len, mask, prob, image, ex):
    """Feature rows (GAP_FEATURES) of gap candidates: end curve cc (own segment ee, last segment last)
    -> start segment sg of start curve sc. gid groups the rows by end curve (contiguous)."""
    cnt = np.bincount(gid)
    off = np.r_[0, np.cumsum(cnt)[:-1]]
    dmin = np.minimum.reduceat(dx, off)[gid]
    _, sinv, scnt = np.unique(sg, return_inverse=True, return_counts=True)
    rmin = np.full(len(scnt), np.inf)
    np.minimum.at(rmin, sinv, dx)
    olen = np.asarray(own_len, float)
    by = S.bot[last].astype(float)
    ty = S.top[sg].astype(float)
    F = [gap, dx, dx / lim, cd, S.slope_bot[ee], S.slope_top[sg], np.abs(S.slope_top[sg] - S.slope_bot[ee]),
         np.log1p(olen[cc]), np.log1p(S.len[sg]), cnt[gid].astype(float), dx - dmin, S.x_bot[ee],
         sdx, (by // 1600 == ty // 1600).astype(float), scnt[sinv].astype(float), dx - rmin[sinv],
         np.log1p(olen[sc]), ex["wid"][ee], ex["wid"][sg], ex["sup"][ee], ex["sup"][sg]]
    return np.column_stack(F + [_bridge(S, last, sg, ee, mask, prob, image)])


def track_runs(y, x0, x1, image=None, return_info=False, emb=None, linker=None, collect=None, mask=None,
               prob=None, **kw):
    """`track_curves` on runs given directly: (y, x0, x1) int arrays sorted by y then x0, disjoint per row."""
    p = {**DEFAULTS, **kw}
    info = {"runs": int(len(y)), "segments": 0, "events": 0, "curves": 0, "gap_links": 0}
    if len(y) == 0:
        return ([], info) if return_info else []
    a, b = run_links(y, x0, x1)
    S = _Segs(y, x0, x1, a, b, image, p["K"], p["wide"], p["slope_max"], emb=emb)
    info["segments"] = int(S.n)
    if collect is not None:
        collect.update(S=S, J=[], G=[])

    # junction events: components of (bottom of segment) -- (top of segment) links that are not chain links
    nc = ~((np.bincount(a, minlength=len(y))[a] == 1) & (np.bincount(b, minlength=len(y))[b] == 1))
    sa, sb = S.sid[a[nc]], S.sid[b[nc]]
    pairs = np.unique(np.column_stack([sa, sb]), axis=0) if len(sa) else np.zeros((0, 2), np.int64)
    has_top_event = np.zeros(S.n, bool)
    has_bot_event = np.zeros(S.n, bool)
    events = []
    if len(pairs):
        has_bot_event[pairs[:, 0]] = True
        has_top_event[pairs[:, 1]] = True
        nodes = np.r_[2 * pairs[:, 0], 2 * pairs[:, 1] + 1]
        un, inv = np.unique(nodes, return_inverse=True)
        m = len(pairs)
        _, comp = connected_components(coo_matrix((np.ones(m, np.int8), (inv[:m], inv[m:])), shape=(len(un), len(un))),
                                       directed=False)
        order = np.argsort(comp, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(comp[order])) + 1)
        for g in groups:
            nd = un[g]
            ins = (nd[nd % 2 == 0] // 2).tolist()
            outs = (nd[nd % 2 == 1] // 2).tolist()
            events.append((int(S.top[outs[0]]), ins, outs))
        events.sort(key=lambda e: e[0])
    info["events"] = len(events)

    # curves: lists of segments; per segment the curves passing through it
    seg_curves = [[] for _ in range(S.n)]
    curves, own, own_len = [], [], []   # own[c] = last segment the curve had to itself; own_len[c] = rows on own segments
    ended, parent, bpos = [], [], []    # parent: the curve a branch-born curve split from; bpos: index in the
                                        # parent's segment list of the parent's own continuation at that branch

    def new_curve(t, par=-1):
        seg_curves[t].append(len(curves)); curves.append([int(t)]); own.append(int(t)); own_len.append(0)
        ended.append(False); parent.append(par)
        bpos.append(len(curves[par]) - 1 if par >= 0 and curves[par] and curves[par][-1] != t else -1)
    for s in np.flatnonzero(~has_top_event):
        new_curve(s)
        own_len[-1] = int(S.len[s])

    K, dymax, wcol, wemb = p["K"], p["dy_max"], p["w_col"], p["w_emb"]
    mj = getattr(linker, "mj", None)          # v2 junction columns only when recorded or used by the linker
    need_jx = collect is not None or (mj is not None and mj.n_features_in_ > len(JUNCTION_FEATURES_V1))
    for ye, ins, outs in events:
        cin = []
        for s in ins:
            for c in seg_curves[s]:
                o = s if len(seg_curves[s]) == 1 else own[c]
                cin.append((c, o))
        if not cin:
            continue
        cin = list(dict.fromkeys(cin))
        n, m = len(cin), len(outs)
        C, P, SD, CD = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
        DY = np.zeros(n)
        for i, (c, o) in enumerate(cin):
            dy = min(ye - S.bot[o] + K, dymax)        # from the centre of o's last K rows to t's first K
            DY[i] = ye - S.bot[o]
            xp = S.x_bot[o] + S.slope_bot[o] * dy
            for j, t in enumerate(outs):
                SD[i, j] = xp - S.x_top[t]
                P[i, j] = abs(SD[i, j])
                CD[i, j] = float(np.linalg.norm(S.col[o] - S.col[t]))
                C[i, j] = P[i, j] + wcol * CD[i, j] + wemb * float(S.emb_dist(o, t))
        if collect is not None or (linker is not None and n * m > 1):
            oo = np.array([o for _, o in cin]); tt = np.array(outs)
            O, Tt = np.repeat(oo, m), np.tile(tt, n)
            F = np.column_stack([P.ravel(), SD.ravel(), np.repeat(DY, m), S.slope_bot[O], S.slope_top[Tt],
                                 np.abs(S.slope_bot[O] - S.slope_top[Tt]), CD.ravel(),
                                 np.log1p(np.repeat([own_len[c] for c, _ in cin], m)), np.log1p(S.len[Tt]),
                                 np.full(n * m, n), np.full(n * m, m), (P - P.min(1, keepdims=True)).ravel(),
                                 (P - P.min(0, keepdims=True)).ravel(), (CD - CD.min(1, keepdims=True)).ravel(),
                                 S.x_top[Tt]])
            if need_jx:
                F = np.column_stack([F, _junction_extra(S, _seg_extra(S, prob, image, K, p["slope_max"]), O, Tt,
                                                        np.repeat(DY, m), mask, prob, image)])
            if collect is not None:
                collect["J"].append((O, Tt, F))
            if linker is not None and n * m > 1:      # a single candidate pair needs no score
                C = -np.log(np.clip(linker.junction(F).reshape(n, m), 1e-4, 1.0))
        if n > m:      # merge: established curves get the outgoing segments first
            young = np.array([own_len[c] < p["share_min_len"] for c, _ in cin])
            ri, cj = linear_sum_assignment(C + 1e6 * young[:, None])
        else:
            ri, cj = linear_sum_assignment(C)
        assigned = {}
        for i, j in zip(ri, cj):
            assigned[i] = j
        for i in range(n):
            if i in assigned:
                continue
            j = int(np.argmin(P[i]))       # the merged segment's colour is a mix: share by position only
            if p["share"] and P[i, j] <= p["share_max"] and own_len[cin[i][0]] >= p["share_min_len"]:
                assigned[i] = j
            else:
                ended[cin[i][0]] = True
        got = set(assigned.values())
        for i, j in assigned.items():
            c = cin[i][0]
            curves[c].append(int(outs[j])); seg_curves[outs[j]].append(c)
        for j, t in enumerate(outs):
            if j not in got:
                par = cin[int(np.argmin(C[:, j]))][0]
                new_curve(t, par if not ended[par] else -1)
        for t in outs:
            if len(seg_curves[t]) == 1:
                c = seg_curves[t][0]
                own[c] = int(t); own_len[c] += int(S.len[t])

    # dead-end arms: if a curve branched and the arm it kept dead-ends within loop_max rows while the other
    # branch lives on, the other branch was the real continuation (e.g. a big horizontal jump drawn over a few
    # rows): swap them, so the short arm becomes the branch
    if p["swap_dead_ends"]:
        children = {}
        for e in range(len(curves)):
            if parent[e] >= 0:
                children.setdefault(parent[e], []).append(e)
        for d in range(len(curves)):
            c, k = parent[d], bpos[d]
            if c < 0 or k < 0 or k >= len(curves[c]):
                continue
            arm = curves[c][k:]
            if has_bot_event[arm[-1]] or ended[c] or set(arm) & set(curves[d]):
                continue
            arm_rows = int(sum(S.len[t] for t in arm))
            d_rows = int(sum(S.len[t] for t in curves[d]))
            if arm_rows > p["loop_max"] or d_rows <= arm_rows:
                continue
            for t in arm:
                seg_curves[t] = [d if x == c else x for x in seg_curves[t]]
            for t in curves[d]:
                seg_curves[t] = [c if x == d else x for x in seg_curves[t]]
            curves[c], curves[d] = curves[c][:k] + curves[d], arm
            own_len[c], own_len[d] = own_len[c] - arm_rows + own_len[d], arm_rows
            own[c], own[d] = own[d], arm[-1]
            ended[c], ended[d] = ended[d], True
            bpos[d] = -1
            # branches born on the arm now hang off d; branches born on d's old segments now hang off c
            ch_c, ch_d = children.get(c, []), children.get(d, [])
            new_c, new_d = [], []
            for e in ch_c:
                if e == d:
                    continue
                if bpos[e] >= k:
                    parent[e], bpos[e] = d, bpos[e] - k; new_d.append(e)
                else:
                    new_c.append(e)
            for e in ch_d:
                parent[e], bpos[e] = c, (bpos[e] + k if bpos[e] >= 0 else -1); new_c.append(e)
            children[c], children[d] = new_c, new_d

    # duplicate tails: a curve that shares every segment from some point to its end with another curve is a
    # duplicate there (two curves rarely run on top of each other to the end); keep only the most established
    if p["dedup_tails"]:
        for c in sorted(range(len(curves)), key=lambda c: own_len[c]):
            segs = curves[c]
            i = len(segs)
            while i > 1 and len(seg_curves[segs[i - 1]]) > 1:
                i -= 1
            if i == len(segs):
                continue
            if own_len[c] >= max(own_len[d] for d in seg_curves[segs[-1]]):
                continue
            for t in segs[i:]:
                if c in seg_curves[t]:
                    seg_curves[t].remove(c)
            curves[c] = segs[:i]
            ended[c] = True

    # gap linking: open ends -> starts (curves whose first segment has no junction above) further down
    nxt = {}
    if p["gap_link"] and len(curves) > 1:
        ends_ = [c for c in range(len(curves)) if not ended[c] and not has_bot_event[curves[c][-1]]]
        starts_ = np.array([c for c in range(len(curves)) if not has_top_event[curves[c][0]]])
        if len(ends_) and len(starts_):
            st_seg = np.array([curves[c][0] for c in starts_])
            ty = S.top[st_seg].astype(float)
            ob = np.argsort(ty); tys = ty[ob]
            cand, R = [], []
            for c in ends_:
                e = own[c] if len(seg_curves[curves[c][-1]]) > 1 else curves[c][-1]
                by = float(S.bot[curves[c][-1]])
                js = ob[np.searchsorted(tys, by + 1):np.searchsorted(tys, by + p["gap_max"], side="right")]
                if len(js) == 0:
                    continue
                gap = ty[js] - by
                xp = S.x_bot[e] + S.slope_bot[e] * np.minimum(gap + K, dymax)
                sdx = S.x_top[st_seg[js]] - xp
                dx = np.abs(sdx)
                cd = np.linalg.norm(S.col[st_seg[js]] - S.col[e], axis=1)
                ed = S.emb_dist(st_seg[js], e)
                lim = p["gap_dx"] + p["gap_dx_slope"] * gap
                ok = (dx <= lim) & (cd <= p["gap_col"]) & (ed <= p["gap_emb"]) & (starts_[js] != c)
                if ok.any():
                    R.append((c, e, js[ok], gap[ok], dx[ok], sdx[ok], lim[ok], cd[ok], ed[ok]))
            if R:
                k_ = np.array([len(r[2]) for r in R])
                gid = np.repeat(np.arange(len(R)), k_)
                cc = np.repeat([r[0] for r in R], k_)
                ee = np.repeat([r[1] for r in R], k_)
                jj, gg, dd, sdd, ll, cdd, edd = (np.concatenate([r[i] for r in R]) for i in range(2, 9))
                sg = st_seg[jj]
                if linker is not None or collect is not None:
                    last = np.array([curves[c][-1] for c in cc], np.int64)
                    G = _gap_features(S, gid, cc, ee, last, sg, starts_[jj], gg, dd, sdd, ll, cdd, own_len,
                                      mask, prob, image, _seg_extra(S, prob, image, K, p["slope_max"]))
                    if collect is not None:
                        collect["G"].append((ee, sg, G))
                if linker is not None:
                    pg = linker.gap(G)
                    good = pg >= p["gap_p_min"]
                    cand = [(-float(np.log(max(q_, 1e-4))), int(c), int(starts_[j]))
                            for c, j, q_, g_ in zip(cc, jj, pg, good) if g_]
                else:
                    cand = [(d + 0.05 * g + 0.3 * q + p["w_gap_emb"] * h, int(c), int(starts_[j]))
                            for c, j, g, d, q, h in zip(cc, jj, gg, dd, cdd, edd)]
            cand.sort()
            has_n, has_p = set(), set()
            head = list(range(len(curves)))

            def root(x):
                while head[x] != x:
                    head[x] = head[head[x]]; x = head[x]
                return x
            for _, c, d in cand:
                if c in has_n or d in has_p or root(c) == root(d):
                    continue
                nxt[c] = d; has_n.add(c); has_p.add(d); head[root(d)] = root(c)
    info["gap_links"] = len(nxt)

    # loops and stubs: a short curve that branched off a curve and then merged again or dead-ended (a spike, a
    # doubled stroke, the stub of a jump) goes back into its parent as an extra piece, not a curve of its own
    absorbed, linked = {}, set(nxt) | set(nxt.values())
    for c in range(len(curves)):
        if parent[c] >= 0 and own_len[c] <= p["loop_max"] and c not in linked and (ended[c] or not has_bot_event[curves[c][-1]]):
            r = parent[c]
            while r in absorbed:
                r = absorbed[r]
            absorbed[c] = r
    info["loops"] = len(absorbed)

    # assemble: follow gap links; consecutive segments of a curve form one piece
    is_target = set(nxt.values())
    cache = {}

    def seg_pts(s):
        if s not in cache:
            cache[s] = S.points(s, p["wide"])
        return cache[s]

    def piece_of(cc):
        pts = np.concatenate([seg_pts(s) for s in curves[cc]])
        if p["simplify"] and len(pts) > 2:
            d = np.diff(pts, axis=0)
            pts = pts[np.r_[True, (d[1:] != d[:-1]).any(1), True]]
        return pts

    extra = {}
    for c, r in absorbed.items():
        extra.setdefault(r, []).append(c)
    out = []
    for c in range(len(curves)):
        if c in is_target or c in absorbed:
            continue
        main, extras, cur, prev = [], [], c, None
        while cur is not None:
            q = piece_of(cur)
            if prev is not None and S.top[curves[cur][0]] - S.bot[curves[prev][-1]] <= p["bridge_max"]:
                main[-1] = np.vstack([main[-1], q])      # short gap: join with a straight segment, no null
            else:
                main.append(q)
            extras += [piece_of(e) for e in extra.get(cur, [])]
            prev, cur = cur, nxt.get(cur)
        pieces = main + extras
        L = sum(float(np.hypot(*np.diff(q, axis=0).T).sum()) for q in pieces if len(q) > 1)
        if L >= p["min_len"]:
            out.append((L, pieces))
    out.sort(key=lambda t: -t[0])
    out = [pc for _, pc in out[:p["max_curves"]]]
    info["curves"] = len(out)
    return (out, info) if return_info else out


def cut_by_zone(curves, zone):
    """Oracle helper: split every curve into one curve per zone rectangle it passes through
    (annotators start a new curve at section / track boundaries). Uses the hidden zone, so it only
    measures how much knowing those boundaries would be worth."""
    z = np.asarray(zone, float).reshape(-1, 4)
    out = []
    for pieces in curves:
        parts = {}
        for q in pieces:
            q = np.asarray(q, float)
            if len(q) == 0:
                continue
            hit = (q[:, :1] >= z[:, 0]) & (q[:, :1] <= z[:, 2]) & (q[:, 1:2] >= z[:, 1]) & (q[:, 1:2] <= z[:, 3])
            rid = np.where(hit.any(1), hit.argmax(1), -1)
            cuts = np.flatnonzero(np.diff(rid)) + 1
            for r, seg in zip(np.split(rid, cuts), np.split(q, cuts)):
                if r[0] >= 0 and len(seg) >= 2:
                    parts.setdefault(int(r[0]), []).append(seg)
        out += list(parts.values())
    return out


def ink_classes(mask, image, max_k=6, merge_de=22.0, min_frac=0.01, light_L=82.0, sample=200000, seed=0):
    """Cluster the ink colours under the mask (k-means in Lab, close clusters merged, tiny ones dropped).
    Returns (per-pixel class for np.nonzero(mask) order with -1 = light / not ink, Lab centres)."""
    from scipy.cluster.vq import kmeans2
    from skimage.color import rgb2lab
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(0, int), np.zeros((0, 3))
    lab = rgb2lab(image[ys, xs][None].astype(np.uint8))[0]
    ink = lab[:, 0] < light_L
    if ink.sum() < 100:
        return np.where(ink, 0, -1), np.zeros((1, 3))
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(ink)
    pick = pool if len(pool) <= sample else rng.choice(pool, sample, replace=False)
    k = min(max_k, len(pick))
    cent, lbl = kmeans2(lab[pick], k, minit="++", seed=seed)
    size = np.bincount(lbl, minlength=k).astype(float)
    root = list(range(k))

    def r(i):
        while root[i] != i:
            i = root[i]
        return i
    for i in range(k):
        for j in range(i + 1, k):
            if size[i] and size[j] and np.linalg.norm(cent[i] - cent[j]) < merge_de:
                root[r(j)] = r(i)
    groups = {}
    for i in range(k):
        if size[i]:
            groups.setdefault(r(i), []).append(i)
    cents = np.array([np.average(cent[g], axis=0, weights=size[g]) for g in groups.values()])
    gsize = np.array([size[g].sum() for g in groups.values()])
    cents = cents[gsize >= min_frac * gsize.sum()]
    cls = np.argmin(((lab[:, None] - cents[None]) ** 2).sum(-1), 1)
    cls[~ink] = -1
    return cls, cents


def colour_runs(mask, image, **kw):
    """Runs of the mask split by ink colour: (y, x0, x1, class), sorted by y then x0.

    Every run is cut where the ink colour changes; light pixels inside a run take the colour of the nearest
    ink pixel of that run. Runs without any ink (dash gaps, light edges) take the colour of the runs they
    touch above and below (majority over each connected group of such runs)."""
    cls_px, cents = ink_classes(mask, image, **kw)
    y, x0, x1 = mask_runs(mask)
    n = len(y)
    if n == 0 or len(cents) <= 1:
        return y, x0, x1, np.zeros(n, int)
    # pixels of the runs in np.nonzero order (row-major) == runs sorted by (y, x0) expanded
    ln = x1 - x0 + 1
    rid = np.repeat(np.arange(n), ln)
    px = (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)) + np.repeat(x0, ln)
    c = cls_px.copy()
    # fill -1 inside runs: forward fill then backward fill, restricted to the run
    idx = np.where(c >= 0, np.arange(len(c)), -1)
    ff = np.maximum.accumulate(idx)
    ok = (ff >= 0) & (rid[np.maximum(ff, 0)] == rid)
    fwd = np.where(ok, c[np.maximum(ff, 0)], -1)
    idx_b = np.where(c >= 0, np.arange(len(c)), len(c))
    bb = np.minimum.accumulate(idx_b[::-1])[::-1]
    okb = (bb < len(c)) & (rid[np.minimum(bb, len(c) - 1)] == rid)
    bwd = np.where(okb, c[np.minimum(bb, len(c) - 1)], -1)
    dist_f = np.where(ok, np.arange(len(c)) - ff, 1 << 30)
    dist_b = np.where(okb, bb - np.arange(len(c)), 1 << 30)
    c = np.where(c >= 0, c, np.where(dist_f <= dist_b, fwd, bwd))
    # runs with no ink at all: label by touching runs
    run_lab = np.full(n, -1)
    has = np.bincount(rid, weights=(c >= 0), minlength=n) > 0
    if (~has).any():
        a, b = run_links(y, x0, x1)
        first_cls = np.full(n, -1)
        first_cls[rid[::-1]] = c[::-1]          # some class of each labelled run (for propagation)
        un = ~has
        both = un[a] & un[b]
        _, comp = connected_components(coo_matrix((np.ones(both.sum(), np.int8), (a[both], b[both])), shape=(n, n)),
                                       directed=False)
        e1 = un[a] & has[b]; e2 = un[b] & has[a]
        cc = np.r_[comp[a[e1]], comp[b[e2]]]
        kk = np.r_[first_cls[b[e1]], first_cls[a[e2]]]
        if len(cc):
            nk = len(cents)
            votes = np.zeros((comp.max() + 1, nk))
            np.add.at(votes, (cc, kk), 1)
            best = np.where(votes.sum(1) > 0, votes.argmax(1), -1)
            run_lab[un] = best[comp[un]]
        rows_un = un[rid]
        c = np.where(rows_un, run_lab[rid], c)
    # split runs where the class changes
    cut = np.r_[True, (rid[1:] != rid[:-1]) | (c[1:] != c[:-1])]
    st = np.flatnonzero(cut)
    en = np.r_[st[1:], len(c)] - 1
    return y[rid[st]], px[st], px[en], c[st]


def track_curves_layers(mask, image, return_info=False, layer_kw=None, **kw):
    """`track_curves` on every ink colour of the mask separately (see `colour_runs`); all curves together.
    Runs that could not be given a colour are tracked as one more layer."""
    y, x0, x1, cl = colour_runs(mask, image, **(layer_kw or {}))
    p = {**DEFAULTS, **kw}
    allc, infos = [], []
    for k in np.unique(cl):
        sel = cl == k
        cs, inf = track_runs(y[sel], x0[sel], x1[sel], image=image, return_info=True, **{**kw, "max_curves": 100000})
        allc += cs
        infos.append(inf)
    allc.sort(key=lambda c: -sum(float(np.hypot(*np.diff(q, axis=0).T).sum()) for q in c if len(q) > 1))
    allc = allc[:p["max_curves"]]
    info = {"layers": len(infos), "curves": len(allc),
            **{k: sum(i.get(k, 0) for i in infos) for k in ("runs", "segments", "events", "gap_links", "loops")}}
    return (allc, info) if return_info else allc
