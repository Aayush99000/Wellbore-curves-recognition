"""From a binary curve mask to curves: skeleton -> chains -> linked curves.

`baseline_curves` is the post-processing of the public baseline notebook
(asimandia/rogii-baseline-unet-2gpu-local), reorganised but with the same logic and defaults:

1. thin the mask to a 1 px skeleton and build its 8-neighbour graph;
2. cut the skeleton into chains at junctions (degree >= 3) and simplify each chain (Douglas-Peucker, 1 px);
3. all chains of one connected skeleton component form one curve (pieces joined with null);
4. link components that continue each other further down (end of one -> start of another: small dx,
   gap <= gap_max rows, mean colour distance <= col_max), cheapest links first, one successor and one
   predecessor per component;
5. keep tracks with >= min_track skeleton pixels, the longest `max_curves` of them.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

BASELINE = dict(min_link=20, min_track=100, max_curves=300, gap_max=1500, col_max=110)


def skeleton_graph(mask):
    """Skeleton pixels (ys, xs, sorted by row then column) and their 8-neighbour edges (a, b)."""
    from skimage.morphology import skeletonize
    H, W = mask.shape
    ys, xs = np.nonzero(skeletonize(mask))
    key = ys.astype(np.int64) * W + xs
    n = len(key)
    if n == 0:
        return ys, xs, np.zeros(0, int), np.zeros(0, int)
    edges = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ok = (xs + dx >= 0) & (xs + dx < W) & (ys + dy < H)
        nk = key[ok] + dy * W + dx
        pos = np.searchsorted(key, nk)
        pos[pos >= n] = n - 1
        hit = key[pos] == nk
        edges.append((np.flatnonzero(ok)[hit], pos[hit]))
    a = np.concatenate([e[0] for e in edges])
    b = np.concatenate([e[1] for e in edges])
    return ys, xs, a, b


def baseline_curves(mask, image=None, link=True, min_link=20, min_track=100, max_curves=300,
                    gap_max=1500, col_max=110, return_info=False):
    """Curves (lists of (k, 2) float [x, y] pieces) from a boolean mask (H, W).
    `image` (H, W, 3) gives the colour used for linking; without it colour is ignored.
    `link=False` skips step 4 (one curve per skeleton component); `link="both"` returns
    (linked, unlinked) from a single skeleton pass."""
    from skimage.measure import approximate_polygon
    ys, xs, a, b = skeleton_graph(mask)
    n = len(ys)
    info = {"skeleton_px": int(n), "components": 0, "chains": 0, "links": 0}
    empty = ([], []) if link == "both" else []
    if n < min_link:
        return ((empty, info) if return_info else empty)
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    ncomp, comp = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    nj = (deg[a] < 3) & (deg[b] < 3)
    _, chain = connected_components(coo_matrix((np.ones(nj.sum(), np.int8), (a[nj], b[nj])), shape=(n, n)),
                                    directed=False)
    order = np.argsort(chain, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(chain[order])) + 1)
    size = np.bincount(comp)
    parts = {}
    for g in groups:
        if len(g) < 3 or deg[g[0]] >= 3 or size[comp[g[0]]] < min_link:
            continue
        pts = approximate_polygon(np.column_stack([xs[g], ys[g]]).astype(float), 1.0)
        if len(pts) >= 2:
            parts.setdefault(int(comp[g[0]]), []).append(pts)
    comps = np.array(sorted(parts))
    info["components"] = int(len(comps))
    info["chains"] = int(sum(len(v) for v in parts.values()))
    if len(comps) == 0:
        return ((empty, info) if return_info else empty)
    def assemble(root_of):
        tracks = {}
        for c in comps:
            tracks.setdefault(root_of(int(c)), []).append(int(c))
        items = [(sum(int(size[c]) for c in v), v) for v in tracks.values()]
        items = sorted([t for t in items if t[0] >= min_track], key=lambda t: -t[0])
        return [[p for c in v for p in parts[c]] for _, v in items[:max_curves]]

    unlinked = assemble(lambda c: c) if link == "both" else None
    root = {int(c): int(c) for c in comps}

    def find_root(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    if link and len(comps) > 1:
        o = np.argsort(comp, kind="stable")
        sc = comp[o]
        st = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        en = np.r_[st[1:], n] - 1
        first = dict(zip(sc[st].tolist(), o[st].tolist()))
        last = dict(zip(sc[st].tolist(), o[en].tolist()))
        fi = np.array([first[int(c)] for c in comps])
        la = np.array([last[int(c)] for c in comps])
        ty, tx, by, bx = ys[fi].astype(float), xs[fi].astype(float), ys[la].astype(float), xs[la].astype(float)
        if image is not None:
            colour = np.stack([np.bincount(comp, weights=image[ys, xs, k].astype(float), minlength=ncomp)
                               / np.maximum(size, 1) for k in range(3)], 1)[comps]
        else:
            colour = np.zeros((len(comps), 3))
        by_top = np.argsort(ty)
        tys = ty[by_top]
        cand = []
        for i in range(len(comps)):
            js = by_top[np.searchsorted(tys, by[i] - 15):np.searchsorted(tys, by[i] + gap_max, side="right")]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            m = (dx <= 12 + 0.06 * gap) & (cd <= col_max)
            cand += [(d + 0.05 * g_ + 0.3 * c, i, int(j)) for j, g_, d, c in zip(js[m], gap[m], dx[m], cd[m])]
        cand.sort()
        has_next, has_prev = set(), set()
        for _, i, j in cand:
            if i in has_next or j in has_prev:
                continue
            ri, rj = find_root(int(comps[i])), find_root(int(comps[j]))
            if ri == rj:
                continue
            root[ri] = rj
            has_next.add(i)
            has_prev.add(j)
            info["links"] += 1
    out = assemble(find_root)
    if link == "both":
        out = (out, unlinked)
    return (out, info) if return_info else out
