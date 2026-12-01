"""A transparent re-implementation of Curve-PQ that also says *why* a window lost points.

The official metric.py ships as a compiled blob, so this follows its description:
curves are resampled every 1 px, clipped to the zone and cut into 1600-row windows; every continuous piece
with < 50 points in a window is dropped, and in each window a
curve counts if it keeps >= 50 points; for every (truth, prediction) pair
    precision = share of the prediction's points within TAU px of the truth curve,
    recall    = share of the truth curve's points within TAU px of the prediction,
    F = harmonic mean; Hungarian matching on F keeps pairs with F >= 0.5;
    window score = sum(F) / (TP + 0.5 FN + 0.5 FP); well = mean over windows; total = mean over wells.
Check it against metric.score (notebook 03) before trusting absolute numbers; the breakdown columns
are what it is for.

Breakdown per window (on top of TP / FN / FP):
- fn_found:  missed truth curves whose pixels the prediction does cover (>= 50 % of points within TAU of
             some predicted curve) -> a grouping problem (split or merged), not a detection problem
- fn_lost:   missed truth curves that are mostly not covered -> detection problem
- fp_on_truth: unmatched predictions lying mostly on truth curves -> fragments / duplicates
- fp_off_truth: unmatched predictions mostly away from every truth curve -> false detections
             (or real but unannotated curves)
- split:     truth curves covered (>= 20 % each) by two or more predicted curves
- merge:     predicted curves that cover >= 20 % of two or more truth curves
- weak_tp:   matched pairs with F < 0.8
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .data import WINDOW, parse_curves, parse_zone
from .geometry import in_zone, resample_piece

TAU, MIN_LEN, PAIR_F_MIN = 4.0, 50, 0.5
PART = 0.2          # "covers a meaningful part" for split / merge
FOUND = 0.5         # "mostly covered" for fn_found / fp_on_truth


RULE = "piece"      # how MIN_LEN is applied; "piece" matches metric.py to ~1e-4 (notebook 03)
RULES = ("curve", "piece", "piece_raw")


def _runs(pts, keep):
    """Split (m, 2) points into maximal runs where `keep` is True."""
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return []
    return np.split(pts[idx], np.flatnonzero(np.diff(idx) > 1) + 1)


def window_points(curves, zone, window=WINDOW, min_len=MIN_LEN, rule=None):
    """{window: [(curve index, (m, 2) points), ...]} after 1 px resampling and zone clipping.

    `rule` says where the MIN_LEN filter applies:
    - "curve":     a curve counts in a window if it keeps >= min_len points there;
    - "piece":     additionally, every continuous run (piece between nulls, clipped to the zone, cut at
                   window borders) with < min_len points is dropped first;
    - "piece_raw": pieces shorter than min_len px (before clipping) are dropped, then the "curve" rule.
    """
    rule = rule or RULE
    out = {}
    for k, pieces in enumerate(curves):
        if rule == "piece_raw":
            pieces = [p for p in pieces if len(p) > 1 and float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) >= min_len]
        pts = []
        for p in pieces:
            if not len(p):
                continue
            q = resample_piece(p, 1.0)
            if rule == "piece":
                wq = np.floor(q[:, 1] / window)
                keep = in_zone(q, zone)
                for r in _runs(np.column_stack([q, wq]), keep):
                    for s in np.split(r, np.flatnonzero(np.diff(r[:, 2])) + 1):
                        if len(s) >= min_len:
                            pts.append(s[:, :2])
            else:
                pts.append(q)
        if not pts:
            continue
        pts = np.concatenate(pts)
        if rule != "piece":
            pts = pts[in_zone(pts, zone)]
        if len(pts) == 0:
            continue
        w = np.floor(pts[:, 1] / window).astype(int)
        order = np.argsort(w, kind="stable")
        w, pts = w[order], pts[order]
        cuts = np.flatnonzero(np.diff(w)) + 1
        for wi, q in zip(np.split(w, cuts), np.split(pts, cuts)):
            if len(q) >= min_len:
                out.setdefault(int(wi[0]), []).append((k, q))
    return out


def _cover(src, dst, ns, nd, tau):
    """cov[i, j] = share of points of src curve i within tau of dst curve j; any[i] = share near any dst."""
    cov = np.zeros((ns, nd))
    anyc = np.zeros(ns)
    if ns == 0 or nd == 0:
        return cov, anyc
    # nearest-neighbour distance from every src point to each dst curve, only for curve pairs whose
    # bounding boxes come within tau (most pairs in a window sit in different tracks)
    lo_s = np.array([q.min(0) for _, q in src]); hi_s = np.array([q.max(0) for _, q in src])
    lo_d = np.array([q.min(0) for _, q in dst]); hi_d = np.array([q.max(0) for _, q in dst])
    near = ((lo_s[:, None] <= hi_d[None] + tau) & (lo_d[None] <= hi_s[:, None] + tau)).all(-1)
    trees = {}
    for i, (_, q) in enumerate(src):
        js = np.flatnonzero(near[i])
        if len(js) == 0:
            continue
        best = np.full(len(q), np.inf)
        for j in js:
            if j not in trees:
                trees[j] = cKDTree(dst[j][1])
            d, _ = trees[j].query(q, distance_upper_bound=tau + 1e-6)
            ok = d <= tau
            cov[i, j] = ok.mean()
            best = np.minimum(best, d)
        anyc[i] = (best <= tau).mean()
    return cov, anyc


def score_window(gt, pr, tau=TAU):
    """Score and breakdown of one window. gt, pr: lists of (curve index, points)."""
    ng, npd = len(gt), len(pr)
    rec, rec_any = _cover(gt, pr, ng, npd, tau)       # rec[g, p]: share of g near p
    prc, prc_any = _cover(pr, gt, npd, ng, tau)       # prc[p, g]: share of p near g
    prc = prc.T                                       # -> [g, p]
    F = np.where(rec + prc > 0, 2 * rec * prc / np.maximum(rec + prc, 1e-12), 0.0)
    tp_g, tp_p, f_tp = [], [], []
    if ng and npd:
        gi, pi = linear_sum_assignment(-F)
        keep = F[gi, pi] >= PAIR_F_MIN
        tp_g, tp_p, f_tp = gi[keep], pi[keep], F[gi, pi][keep]
    tp = len(f_tp)
    fn_idx = np.setdiff1d(np.arange(ng), tp_g)
    fp_idx = np.setdiff1d(np.arange(npd), tp_p)
    denom = tp + 0.5 * len(fn_idx) + 0.5 * len(fp_idx)
    return {
        "n_gt": ng, "n_pred": npd, "tp": tp, "fn": len(fn_idx), "fp": len(fp_idx),
        "sum_f": float(np.sum(f_tp)), "score": float(np.sum(f_tp) / denom) if denom else np.nan,
        "fn_found": int((rec_any[fn_idx] >= FOUND).sum()) if ng else 0,
        "fn_lost": int((rec_any[fn_idx] < FOUND).sum()) if ng else 0,
        "fp_on_truth": int((prc_any[fp_idx] >= FOUND).sum()) if npd else 0,
        "fp_off_truth": int((prc_any[fp_idx] < FOUND).sum()) if npd else 0,
        "split": int(((rec >= PART).sum(1) >= 2).sum()) if ng and npd else 0,
        "merge": int(((rec >= PART).sum(0) >= 2).sum()) if ng and npd else 0,
        "weak_tp": int((np.asarray(f_tp) < 0.8).sum()),
        "mean_recall_px": float(rec_any.mean()) if ng else np.nan,
        "mean_precision_px": float(prc_any.mean()) if npd else np.nan,
    }


def breakdown_well(gt_curves, pred_curves, zone, wid=None, rule=None):
    """Per-window DataFrame for one well, over every window that holds a truth or a predicted curve
    (`has_gt` tells which). Curves may be JSON strings or parsed lists of pieces."""
    if isinstance(gt_curves, str):
        gt_curves = parse_curves(gt_curves)
    if isinstance(pred_curves, str):
        pred_curves = parse_curves(pred_curves)
    zone = parse_zone(zone)
    gw, pw = window_points(gt_curves, zone, rule=rule), window_points(pred_curves, zone, rule=rule)
    rows = []
    for w in sorted(set(gw) | set(pw)):
        r = score_window(gw.get(w, []), pw.get(w, []))
        r["id"], r["window"], r["has_gt"] = wid, w, w in gw
        rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["id", "window", "has_gt", "score"])
    cols = ["id", "window", "has_gt"] + [c for c in rows[0] if c not in ("id", "window", "has_gt")]
    return pd.DataFrame(rows, columns=cols)


def _bw(args):
    return breakdown_well(*args)


def breakdown(solution, submission, procs=1, rule=None):
    """Per-window breakdown for every well. solution: id, curves, zone; submission: id, curves."""
    sub = dict(zip(submission["id"], submission["curves"]))
    jobs = [(c, sub.get(i, "[]"), z, i, rule) for i, c, z in zip(solution["id"], solution["curves"], solution["zone"])]
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            parts = pool.map(_bw, jobs, chunksize=2)
    else:
        parts = [_bw(j) for j in jobs]
    return pd.concat(parts, ignore_index=True)


def summarize(win, pred_only_windows=False):
    """One-line summary of a per-window breakdown: score (mean of well means) and error counts.
    By default only windows with a truth curve count; `pred_only_windows=True` also counts windows
    that hold only predictions (they score 0)."""
    if not pred_only_windows:
        win = win[win["has_gt"]]
    well = win.groupby("id")["score"].mean()
    s = {"score": float(well.mean()), "wells": int(well.size), "windows": int(len(win))}
    for c in ("n_gt", "n_pred", "tp", "fn", "fp", "fn_found", "fn_lost", "fp_on_truth", "fp_off_truth",
              "split", "merge", "weak_tp"):
        s[c] = int(win[c].sum())
    s["mean_recall_px"] = float(win["mean_recall_px"].mean())
    s["mean_precision_px"] = float(win["mean_precision_px"].mean())
    return s
