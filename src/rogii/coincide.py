"""Coincident truth curves: give the metric several curves along a shared path.

Notebook 18: in windows with 9-16 truth curves most missed curves are *coincident*: they lie within TAU of
another truth curve for most of their length (truth curves share paths, or are drawn on top of each other), and
one traced line can match only one of them (Hungarian matching). Two ways to add a second curve there:

- **copy**: a copy of a traced curve's piece in one window, as an extra curve (cuts at window borders are free
  in the metric). Right if a missed truth curve runs along the piece (F >= 0.5 with it); a wrong copy is one
  more false positive (0.5 in the window's denominator). Copies of different windows are packed into one
  submitted curve per "slot" (one piece per window), so they cost no curve budget;
- **extension**: a traced curve whose end touches another traced curve that runs past it (a branch: the
  tracker gave the shared path to only one of them) is continued along that host for L rows. Right if its
  truth curve goes on along the host.

Per well, on the final curves (after the curve filter):
- `diagnose(gt, curves, zone)`: per truth curve-window: matched, coincident share and partner, the best single
  traced curve (F; taken by another truth curve?), union coverage -> missed kinds "twin" (a copy of one traced
  curve would match), "partial" (covered, but by no single curve), "lost";
- `oracle_copies(gt, curves, zone, kinds)`: ceiling: for every missed covered truth curve, a copy of the best
  traced curve ("twin") or of the traced points within TAU of it ("partial");
- `copy_features(curves, p_filter, prob, image)` + `copy_labels(curves, gt, zone)`: copy candidates, one per
  (curve, window): `COPY_FEATURES_ALL` (`COPY_FEATURES` + bundle features `OV_FEATURES`: other traced curves
  along the piece), the number of missed truth curves a copy would match alone, and the number of copies in the
  best joint choice (a missed curve that several pieces could match counts once);
- `pick_copies(keys, X, model)`: which candidates to copy (threshold, optional crowded-window threshold and second
  copies);
- `branch_ends(curves)` + `extension_truth(gt, curves, ends)` + `extend(curves, ends, L)`: extension candidates,
  how far the end's truth curve really follows the host (`ok_rows`), and the extended curves;
- `apply_model(curves, p_filter, prob, image, model)`: inference (copies with p >= p_min, extensions of L rows);
- `well_data(args)`: pool worker for notebook 20.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from . import curvefilter as CF
from . import data as D
from .evaluate import PAIR_F_MIN, TAU, _cover, window_points
from .geometry import resample_piece

WIN = D.WINDOW
COPY_FEATURES = ["log_len_w", "share_w", "sup_w", "p10_w", "width_w", "width_ratio", "width_std_w", "col_std_w",
                 "ink_w", "dup_w", "ends_w", "n_curves_w", "crowd_w", "xspan_w", "x_rel_w", "p_filter"] + \
                ["c_" + f for f in CF.MODEL_FEATURES]
# overlap ("bundle") features: partners = other curves with >= 50 % of the piece's samples within 3 px of them
OV_FEATURES = ["ov_n", "ov_n20", "ov_share_max", "ov_rank", "ov_len_ratio", "ov_dp"]
COPY_FEATURES_ALL = COPY_FEATURES + OV_FEATURES      # columns of copy_features' X
END_FEATURES = ["log_len_k", "log_len_j", "dist", "through", "dslope", "p_k", "p_j", "rows_on"]


# ----------------------------------------------------------------------------------------------- helpers

def _pts(pieces, step=1.0):
    ps = [resample_piece(np.asarray(p, float), step) for p in pieces if len(p) > 1]
    return np.concatenate(ps) if ps else np.zeros((0, 2))


def _F(G, P):
    """F[g, p] and union coverage rec_any[g] for two window point lists [(index, points)]."""
    ng, npd = len(G), len(P)
    rec, rec_any = _cover(G, P, ng, npd, TAU)
    prc, _ = _cover(P, G, npd, ng, TAU)
    prc = prc.T
    return np.where(rec + prc > 0, 2 * rec * prc / np.maximum(rec + prc, 1e-12), 0.0), rec_any


def _match(F):
    """{truth row: prediction column} of the metric's matching (Hungarian on F, pairs with F >= PAIR_F_MIN)."""
    if F.size == 0:
        return {}
    gi, pi = linear_sum_assignment(-F)
    return {int(g): int(p) for g, p in zip(gi, pi) if F[g, p] >= PAIR_F_MIN}


def clip_rows(pieces, y0, y1):
    """The parts of the pieces with y0 <= y < y1 (a piece that leaves and re-enters becomes several)."""
    out = []
    for p in pieces:
        p = np.asarray(p, float)
        if len(p) < 2:
            continue
        m = (p[:, 1] >= y0) & (p[:, 1] < y1)
        idx = np.flatnonzero(m)
        if len(idx) < 2:
            continue
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(r) >= 2:
                out.append(p[r])
    return out


def _as_pieces(pts, max_gap=3.0):
    """Loose points -> pieces: sorted by row, one point per row, cut where rows jump by more than max_gap."""
    pts = pts[np.argsort(pts[:, 1], kind="stable")]
    _, first = np.unique(np.rint(pts[:, 1]), return_index=True)
    pts = pts[np.sort(first)]
    return [p for p in np.split(pts, np.flatnonzero(np.diff(pts[:, 1]) > max_gap) + 1) if len(p) >= 2]


def pack_slots(per_window):
    """{window: [copy (list of pieces), ...]} -> curves: slot i holds the i-th copy of every window."""
    slots = []
    for w in sorted(per_window):
        for i, c in enumerate(per_window[w]):
            if i == len(slots):
                slots.append([])
            slots[i].extend(c)
    return [s for s in slots if s]


def copies(curves, keys):
    """Copies of curve k's pieces in window w for every (k, w) in keys, packed into slot curves."""
    per = {}
    for k, w in keys:
        c = clip_rows(curves[k], w * WIN, (w + 1) * WIN)
        if c:
            per.setdefault(w, []).append(c)
    return pack_slots(per)


# ----------------------------------------------------------------------------------------------- diagnosis

def _partner(q, G, g):
    """(share of q within TAU of another truth curve of the window, that curve's row in G or -1)."""
    others = [(k, p) for k, (_, p) in enumerate(G) if k != g]
    if not others:
        return 0.0, -1
    pts = np.concatenate([p for _, p in others])
    own = np.concatenate([np.full(len(p), k) for k, p in others])
    d, i = cKDTree(pts).query(q, distance_upper_bound=TAU + 1e-6)
    ok = np.isfinite(d)
    if not ok.any():
        return 0.0, -1
    return float(ok.mean()), int(np.bincount(own[i[ok]]).argmax())


def diagnose(gt, curves, zone, wid=None):
    """One dict per truth curve-window (windows of the zone, rule "piece")."""
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    zone = D.parse_zone(zone)
    gw, pw = window_points(gt, zone), window_points(curves, zone)
    rows = []
    for w, G in gw.items():
        P = pw.get(w, [])
        F, rec_any = _F(G, P)
        m = _match(F)
        owner = {p: g for g, p in m.items()}
        for g, (gi, q) in enumerate(G):
            coinc, partner = _partner(q, G, g)
            b = int(F[g].argmax()) if P else -1
            rows.append({"id": wid, "window": w, "curve": int(gi), "n_gt": len(G), "n_pred": len(P),
                         "matched": g in m, "coincident": coinc, "partner_matched": partner in m,
                         "best_f": float(F[g, b]) if P else 0.0, "best_taken": b >= 0 and owner.get(b, g) != g,
                         "best_is_partners": b >= 0 and partner >= 0 and m.get(partner) == b,
                         "covered": float(rec_any[g]) if P else 0.0, "n_pts": len(q)})
    return rows


def miss_kind(d):
    """'matched' / 'lost' / 'twin' / 'partial' for diagnose rows (DataFrame)."""
    return np.select([d["matched"], d["covered"] < 0.5, d["best_f"] >= PAIR_F_MIN],
                     ["matched", "lost", "twin"], "partial")


def oracle_copies(gt, curves, zone, kinds=("twin", "partial")):
    """Ceiling of copies: for every missed truth curve of a window that the traced curves cover (>= 50 %), a copy
    of the best single traced curve if that one would match ("twin"), else of the traced points within TAU of it
    ("partial"). Returns slot curves to add."""
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    zone = D.parse_zone(zone)
    gw, pw = window_points(gt, zone), window_points(curves, zone)
    per = {}
    for w, G in gw.items():
        P = pw.get(w, [])
        if not P:
            continue
        F, rec_any = _F(G, P)
        m = _match(F)
        allp = None
        for g, (_, q) in enumerate(G):
            if g in m or rec_any[g] < 0.5:
                continue
            b = int(F[g].argmax())
            if F[g, b] >= PAIR_F_MIN:
                if "twin" in kinds:
                    per.setdefault(w, []).append(_as_pieces(P[b][1], max_gap=3.0))
            elif "partial" in kinds:
                allp = np.concatenate([p for _, p in P]) if allp is None else allp
                d, _ = cKDTree(q).query(allp, distance_upper_bound=TAU + 1e-6)
                sel = allp[np.isfinite(d)]
                if len(sel) >= 50:
                    per.setdefault(w, []).append(_as_pieces(sel))
    return pack_slots(per)


# ----------------------------------------------------------------------------------------------- copies

def _overlaps(tree, own, win, r=3.0):
    """{(k, w): {j: samples of k in window w within r of curve j}} for j != k."""
    pr = tree.query_pairs(r, output_type="ndarray")
    if len(pr) == 0:
        return {}
    pr = pr[own[pr[:, 0]] != own[pr[:, 1]]]
    if len(pr) == 0:
        return {}
    both = np.concatenate([pr, pr[:, ::-1]])
    key = np.unique(np.column_stack([both[:, 0], own[both[:, 1]]]), axis=0)      # (sample, other curve)
    cnt = pd.DataFrame({"k": own[key[:, 0]], "w": win[key[:, 0]], "j": key[:, 1]}).groupby(["k", "w", "j"]).size()
    out = {}
    for (k, w, j), c in cnt.items():
        out.setdefault((int(k), int(w)), {})[int(j)] = int(c)
    return out


def copy_features(curves, p_filter, prob, image):
    """(keys [(k, w)], X (n, len(COPY_FEATURES_ALL)) float32): one candidate per curve and window it has samples
    in."""
    n = len(curves)
    if n == 0:
        return [], np.zeros((0, len(COPY_FEATURES_ALL)), np.float32)
    H, W = prob.shape
    C = CF.curve_features(curves, prob, image, None)[:, [CF.CURVE_FEATURES.index(f) for f in CF.MODEL_FEATURES]]
    wcol = CF.MODEL_FEATURES.index("width_mean")
    bg = np.median(image[::max(1, H // 400), ::max(1, W // 100)].reshape(-1, 3), axis=0).astype(float)
    S = [CF._samples(c) for c in curves]
    lens = np.array([CF._length(c) for c in curves])
    if not any(len(s) for s in S):
        return [], np.zeros((0, len(COPY_FEATURES_ALL)), np.float32)
    allp = np.concatenate([s for s in S if len(s)])
    own = np.concatenate([np.full(len(s), k) for k, s in enumerate(S)])
    tree = cKDTree(allp)
    xi = np.clip(np.rint(allp[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(allp[:, 1]).astype(int), 0, H - 1)
    d, j = tree.query(allp, k=6, distance_upper_bound=3.0)
    jj = np.where(np.isfinite(d), j, 0)
    dup = (np.isfinite(d) & (own[jj] != own[:, None])).any(1)
    # ends of other curves' pieces within 6 px of a sample
    E, eown = [], []
    for k, c in enumerate(curves):
        for p in c:
            p = np.asarray(p, float)
            if len(p) > 1:
                E += [p[0], p[-1]]; eown += [k, k]
    win = np.floor(allp[:, 1] / WIN).astype(int)
    ov = _overlaps(tree, own, win)
    pf = np.asarray(p_filter, float)
    ends = {}
    if E:
        for e, near in zip(eown, tree.query_ball_point(np.asarray(E), r=6.0)):
            for i in near:
                if own[i] != e:
                    ends.setdefault((int(own[i]), int(win[i])), set()).add(e)
    col = image[yi, xi].astype(float)
    df = pd.DataFrame({"k": own, "w": win, "x": allp[:, 0], "pv": prob[yi, xi] / 255.0,
                       "wd": CF._width(prob, allp[:, 0], allp[:, 1]), "dup": dup,
                       "c0": col[:, 0], "c1": col[:, 1], "c2": col[:, 2]})
    g = df.groupby(["k", "w"], sort=True)
    a = g.agg(cnt=("x", "size"), xm=("x", "mean"), xmin=("x", "min"), xmax=("x", "max"), sup=("pv", "mean"),
              p10=("pv", lambda v: float(np.quantile(v, 0.1))), wd=("wd", "mean"), wds=("wd", "std"),
              dup=("dup", "mean"), c0=("c0", "mean"), c1=("c1", "mean"), c2=("c2", "mean"),
              s0=("c0", "std"), s1=("c1", "std"), s2=("c2", "std")).reset_index()
    a["len_w"] = a["cnt"] * CF.STEP
    present = a[a["len_w"] >= 50]
    nw = present.groupby("w").size()
    keys, rows = [], []
    by_w = {w: (grp["k"].values, grp["xm"].values) for w, grp in present.groupby("w")}
    cnt_kw = {(int(k), int(w)): int(c) for k, w, c in zip(a["k"], a["w"], a["cnt"])}
    for r in a.itertuples(index=False):
        k, w = int(r.k), int(r.w)
        ks, xs = by_w.get(w, (np.zeros(0, int), np.zeros(0)))
        crowd = int(((ks != k) & (np.abs(xs - r.xm) <= 50)).sum())
        ink = float(np.linalg.norm(np.array([r.c0, r.c1, r.c2]) - bg))
        # bundle: other curves that run along this piece
        sh = {j: c / r.cnt for j, c in ov.get((k, w), {}).items()}
        part = [j for j, s in sh.items() if s >= 0.5]
        plen = [cnt_kw.get((j, w), 0) for j in part]
        keys.append((k, w))
        rows.append([np.log1p(r.len_w), r.len_w / max(lens[k], 1.0), r.sup, r.p10, r.wd,
                     r.wd / max(float(C[k, wcol]), 1.0), 0.0 if np.isnan(r.wds) else r.wds,
                     float(np.nanmean([r.s0, r.s1, r.s2])) if r.cnt > 1 else 0.0, ink, r.dup,
                     len(ends.get((k, w), ())), int(nw.get(w, 0)), crowd, r.xmax - r.xmin, r.xm / W,
                     float(pf[k])] + list(C[k]) +
                    [len(part), sum(s >= 0.2 for s in sh.values()), max(sh.values(), default=0.0),
                     sum(c > r.cnt for c in plen), r.cnt / max([r.cnt] + plen),
                     float(pf[k] - max((pf[j] for j in part), default=0.0))])
    return keys, np.nan_to_num(np.asarray(rows, np.float32))


def copy_labels(curves, gt, zone, max_copies=3):
    """{(k, w): (n, f, n_sel)} for the in-zone (curve, window) pieces the metric sees: n = missed truth curves of
    the window (unmatched by the metric's matching) that a copy of the piece would match (F >= 0.5), f = best F
    with one, n_sel = copies of the piece in the best joint choice (Hungarian between the missed truth curves and
    up to `max_copies` copies of every piece): a missed curve that several pieces could match counts for one."""
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    zone = D.parse_zone(zone)
    gw, pw = window_points(gt, zone), window_points(curves, zone)
    out = {}
    for w, P in pw.items():
        G = gw.get(w, [])
        if not G:
            out.update({(k, w): (0, 0.0, 0) for k, _ in P})
            continue
        F, _ = _F(G, P)
        m = _match(F)
        fn = [g for g in range(len(G)) if g not in m]
        sel = np.zeros(len(P), int)
        if fn:
            Ff = F[fn]
            cols = np.flatnonzero((Ff >= PAIR_F_MIN).any(0))
            if len(cols):
                rep = np.repeat(cols, max_copies)
                gi, pi = linear_sum_assignment(-Ff[:, rep])
                ok = Ff[:, rep][gi, pi] >= PAIR_F_MIN
                np.add.at(sel, rep[pi[ok]], 1)
        for col, (k, _) in enumerate(P):
            f = F[fn, col] if fn else np.zeros(0)
            out[(k, w)] = (int((f >= PAIR_F_MIN).sum()), float(f.max()) if len(f) else 0.0, int(sel[col]))
    return out


# ----------------------------------------------------------------------------------------------- extensions

def branch_ends(curves, p_filter=None, r=6.0, min_rows=30, step=2.0):
    """Ends of curves that touch another curve: a list of dicts (k, side -1 top / +1 bottom, x, y, host j, dist,
    through = the host runs >= min_rows past the end on both sides, i.e. a branch, not an end-to-end touch) with
    `END_FEATURES`. Only ends whose host goes on >= min_rows rows beyond them."""
    S = [_pts(c, step) for c in curves]
    if sum(len(s) for s in S) == 0:
        return []
    allp = np.concatenate([s for s in S if len(s)])
    own = np.concatenate([np.full(len(s), k) for k, s in enumerate(S)])
    tree = cKDTree(allp)
    lo = np.array([s[:, 1].min() if len(s) else np.inf for s in S])
    hi = np.array([s[:, 1].max() if len(s) else -np.inf for s in S])
    lens = np.array([CF._length(c) for c in curves])
    pf = np.ones(len(curves)) if p_filter is None else np.asarray(p_filter, float)
    out = []
    for k, s in enumerate(S):
        if len(s) < 2:
            continue
        for side in (-1, 1):
            e = s[s[:, 1].argmin()] if side < 0 else s[s[:, 1].argmax()]
            near = [i for i in tree.query_ball_point(e, r) if own[i] != k]
            if not near:
                continue
            dd = np.hypot(*(allp[near] - e).T)
            j = int(own[near[int(dd.argmin())]])
            if (side > 0 and hi[j] < e[1] + min_rows) or (side < 0 and lo[j] > e[1] - min_rows):
                continue
            through = bool(lo[j] < e[1] - min_rows and hi[j] > e[1] + min_rows)
            # slope (dx / dy) of k over its last 40 rows vs the host's next 40 rows
            tk = s[(s[:, 1] >= e[1] - 40) & (s[:, 1] <= e[1])] if side > 0 else s[(s[:, 1] <= e[1] + 40) & (s[:, 1] >= e[1])]
            h = S[j]
            th = h[(h[:, 1] > e[1]) & (h[:, 1] <= e[1] + 40)] if side > 0 else h[(h[:, 1] < e[1]) & (h[:, 1] >= e[1] - 40)]
            def slope(t):
                return float(np.polyfit(t[:, 1], t[:, 0], 1)[0]) if len(t) >= 3 and np.ptp(t[:, 1]) > 0 else 0.0
            rows_on = (hi[j] - e[1]) if side > 0 else (e[1] - lo[j])
            out.append({"k": k, "side": side, "x": float(e[0]), "y": float(e[1]), "j": j, "dist": float(dd.min()),
                        "through": through, "log_len_k": float(np.log1p(lens[k])), "log_len_j": float(np.log1p(lens[j])),
                        "dslope": abs(slope(tk) - slope(th)), "p_k": float(pf[k]), "p_j": float(pf[j]),
                        "rows_on": float(rows_on)})
    return out


def extension_truth(gt, curves, ends, tail=200, max_miss=10):
    """For every end (in place): g = the truth curve that covers the end's last `tail` rows of its curve (-1 if
    none covers half), ok_rows = rows from the end along the host that stay within TAU of g (gaps of up to
    max_miss host points allowed)."""
    gt = D.parse_curves(gt) if isinstance(gt, str) else gt
    G = [_pts(c, 1.0) for c in gt]
    if not ends:
        return ends
    if sum(len(g) for g in G) == 0:
        for e in ends:
            e["g"], e["ok_rows"] = -1, 0.0
        return ends
    allg = np.concatenate([g for g in G if len(g)])
    gown = np.concatenate([np.full(len(g), k) for k, g in enumerate(G)])
    gtree = cKDTree(allg)
    cache = {}
    for e in ends:
        e["g"], e["ok_rows"] = -1, 0.0
        s = cache.setdefault(e["k"], _pts(curves[e["k"]], 1.0))
        t = s[s[:, 1] >= e["y"] - tail] if e["side"] > 0 else s[s[:, 1] <= e["y"] + tail]
        if len(t) == 0:
            continue
        d, i = gtree.query(t, distance_upper_bound=TAU + 1e-6)
        ok = np.isfinite(d)
        if ok.mean() < 0.5:
            continue
        g = int(np.bincount(gown[i[ok]]).argmax())
        e["g"] = g
        h = cache.setdefault(e["j"], _pts(curves[e["j"]], 1.0))
        cont = h[h[:, 1] > e["y"]] if e["side"] > 0 else h[h[:, 1] < e["y"]]
        if len(cont) == 0:
            continue
        cont = cont[np.argsort(cont[:, 1] * e["side"], kind="stable")]
        on = cKDTree(G[g]).query(cont, distance_upper_bound=TAU + 1e-6)[0] <= TAU
        last, miss = -1, 0
        for idx, o in enumerate(on):
            if o:
                last, miss = idx, 0
            else:
                miss += 1
                if miss > max_miss:
                    break
        if last >= 0:
            e["ok_rows"] = float(abs(cont[last, 1] - e["y"]))
    return ends


def extend(curves, ends, L=None):
    """Curves with every end continued along its host for L rows (an end's own "L" overrides; <= 0 = no
    extension): the host's pieces in those rows are added to the curve."""
    out = [list(c) for c in curves]
    for e in ends:
        Lk = e.get("L", L)
        if not Lk or Lk <= 0:
            continue
        if e["side"] > 0:
            ext = clip_rows(curves[e["j"]], e["y"] + 0.5, e["y"] + Lk + 0.5)
        else:
            ext = clip_rows(curves[e["j"]], e["y"] - Lk - 0.5, e["y"] - 0.5)
        out[e["k"]].extend(ext)
    return out


# ----------------------------------------------------------------------------------------------- inference

def _proba(clf, X, features):
    cols = [COPY_FEATURES_ALL.index(f) for f in features]
    return clf.predict_proba(X[:, cols])[:, 1]


def pick_copies(keys, X, model):
    """The (k, w) keys to copy (a key twice = two copies) for candidates (keys, X = copy_features' X):
    model = {"clf", "features" (default COPY_FEATURES), "p_min", optional "p_min_crowd" + "crowd_n" (threshold for
    windows with >= crowd_n traced curves), optional "clf2" + "features2" + "p2_min" (a second copy of a picked
    piece)}."""
    if model.get("clf") is None or not len(keys):
        return []
    X = np.asarray(X, np.float32)
    p = _proba(model["clf"], X, model.get("features") or COPY_FEATURES)
    thr = np.full(len(keys), float(model["p_min"]))
    if model.get("p_min_crowd") is not None:
        crowded = X[:, COPY_FEATURES_ALL.index("n_curves_w")] >= model.get("crowd_n", 9)
        thr[crowded] = float(model["p_min_crowd"])
    pick = p >= thr
    out = [keys[i] for i in np.flatnonzero(pick)]
    if model.get("clf2") is not None:
        p2 = _proba(model["clf2"], X, model.get("features2") or model.get("features") or COPY_FEATURES)
        out += [keys[i] for i in np.flatnonzero(pick & (p2 >= float(model["p2_min"])))]
    return out


def apply_model(curves, p_filter, prob, image, model):
    """model = {"clf": classifier or None, "p_min": float, "extend_L": rows or 0, ... (see pick_copies)}: the curves
    with branch ends extended (through-branches only) plus the window copies the classifier picks."""
    out = curves
    if model.get("extend_L"):
        out = extend(curves, [e for e in branch_ends(curves, p_filter) if e["through"]], model["extend_L"])
    if model.get("clf") is not None and curves:
        keys, X = copy_features(curves, p_filter, prob, image)
        out = list(out) + copies(curves, pick_copies(keys, X, model))
    return out


_CF = {}


def well_data(args):
    """Pool worker: (image path, .npz map, truth JSON, zone JSON, threshold, tracker kwargs, linker path, curve
    filter path, keep curves) -> {"curves" (if kept), "p", "keys", "X", "lab" [(n, f) or (-1, 0) off-zone],
    "ends", "diag"}; None on error."""
    import pickle
    from threadpoolctl import threadpool_limits
    from . import linker as L, track as T
    from .infer import load_prob
    path, npz, gt, zone, thr, kw, lk, cf_path, keep = args
    try:
        if cf_path not in _CF:
            _CF[cf_path] = pickle.load(open(cf_path, "rb"))
        prob = load_prob(npz)[0]
        image = D.load_image(path)
        with threadpool_limits(1):
            raw = T.track_curves(prob >= int(round(thr * 255)), image, linker=L._resolve(lk), prob=prob,
                                 **{**(kw or {}), "max_curves": 10 ** 6})
            curves, p = CF.filter_curves(raw, prob, image, _CF[cf_path], return_p=True)
            keys, X = copy_features(curves, p, prob, image)
        lab = copy_labels(curves, gt, zone)
        ends = extension_truth(gt, curves, branch_ends(curves, p))
        return {"curves": curves if keep else None, "p": p, "keys": keys, "X": X,
                "lab": [lab.get(kw_, (-1, 0.0, -1)) for kw_ in keys], "ends": ends, "diag": diagnose(gt, curves, zone)}
    except Exception as e:  # noqa: BLE001
        import traceback
        print("well_data failed", path, repr(e)[:200], traceback.format_exc()[-600:], flush=True)
        return None
