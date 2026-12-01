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
    share_min_len=50, # ... and only for curves with >= this many rows on segments of their own (a short branch of
                      # a jagged stroke that rejoins its curve must end there, not live on as a duplicate)
    loop_max=300,     # branch curves up to this many own rows that merge back are folded into their parent
    gap_link=True,
    gap_max=1500, gap_dx=6.0, gap_dx_slope=0.06, gap_col=110.0,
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

    def __init__(self, y, x0, x1, a, b, image, K, wide=6, slope_max=2.0):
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
        self.y, self.x0, self.x1 = y, x0, x1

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


def track_curves(mask, image=None, return_info=False, **kw):
    """Curves (lists of (k, 2) [x, y] pieces) from a boolean mask. `image` (H, W, 3) adds colour cues."""
    p = {**DEFAULTS, **kw}
    y, x0, x1 = mask_runs(mask)
    info = {"runs": int(len(y)), "segments": 0, "events": 0, "curves": 0, "gap_links": 0}
    if len(y) == 0:
        return ([], info) if return_info else []
    a, b = run_links(y, x0, x1)
    S = _Segs(y, x0, x1, a, b, image, p["K"], p["wide"], p["slope_max"])
    info["segments"] = int(S.n)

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
    ended, parent = [], []              # parent: for a curve born at a branch, the curve it branched from

    def new_curve(t, par=-1):
        seg_curves[t].append(len(curves)); curves.append([int(t)]); own.append(int(t)); own_len.append(0)
        ended.append(False); parent.append(par)
    for s in np.flatnonzero(~has_top_event):
        new_curve(s)
        own_len[-1] = int(S.len[s])

    K, dymax, wcol = p["K"], p["dy_max"], p["w_col"]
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
        C, P = np.zeros((n, m)), np.zeros((n, m))
        for i, (c, o) in enumerate(cin):
            dy = min(ye - S.bot[o] + K, dymax)        # from the centre of o's last K rows to t's first K
            xp = S.x_bot[o] + S.slope_bot[o] * dy
            for j, t in enumerate(outs):
                P[i, j] = abs(xp - S.x_top[t])
                C[i, j] = P[i, j] + wcol * float(np.linalg.norm(S.col[o] - S.col[t]))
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
                new_curve(t, cin[int(np.argmin(C[:, j]))][0])
        for t in outs:
            if len(seg_curves[t]) == 1:
                c = seg_curves[t][0]
                own[c] = int(t); own_len[c] += int(S.len[t])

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
            cand = []
            for c in ends_:
                e = own[c] if len(seg_curves[curves[c][-1]]) > 1 else curves[c][-1]
                by = float(S.bot[curves[c][-1]])
                js = ob[np.searchsorted(tys, by + 1):np.searchsorted(tys, by + p["gap_max"], side="right")]
                if len(js) == 0:
                    continue
                gap = ty[js] - by
                xp = S.x_bot[e] + S.slope_bot[e] * np.minimum(gap + K, dymax)
                dx = np.abs(S.x_top[st_seg[js]] - xp)
                cd = np.linalg.norm(S.col[st_seg[js]] - S.col[e], axis=1)
                ok = (dx <= p["gap_dx"] + p["gap_dx_slope"] * gap) & (cd <= p["gap_col"]) & (starts_[js] != c)
                cand += [(d + 0.05 * g + 0.3 * q, c, int(starts_[j])) for j, g, d, q in zip(js[ok], gap[ok], dx[ok], cd[ok])]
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

    # loops: a short curve that branched off a curve and ended by merging again (a spike or a doubled stroke)
    # goes back into its parent as an extra piece instead of standing as a curve of its own
    absorbed, linked = {}, set(nxt) | set(nxt.values())
    for c in range(len(curves)):
        if parent[c] >= 0 and ended[c] and own_len[c] <= p["loop_max"] and c not in linked:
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
        pieces, cur = [], c
        while cur is not None:
            pieces.append(piece_of(cur))
            pieces += [piece_of(e) for e in extra.get(cur, [])]
            cur = nxt.get(cur)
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
