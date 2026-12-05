"""Why do crowded windows lose points? Grouping diagnostics on traced curves vs the truth.

Notebook 16: windows with 9-16 truth curves score ~0.47 on predicted masks and only ~0.53 on TRUE masks, and
most missed curves there are "found" (their pixels are covered, but split over several predicted curves or
merged into one). Here, per truth curve and window:

- `curve_rows`: how its points are covered: share near any predicted curve, the predicted curves that cover
  it (>= 20 %), whether it is matched (Hungarian on F >= 0.5, as the metric), how much of it lies within TAU
  of another truth curve (coincident curves: one traced line can match only one of them), and every
  *handoff* along it (the nearest predicted curve changes from A to B for good): a **fragment** if A ends and B
  starts there (a gap the linker did not bridge), a **swap** if A goes on elsewhere and B came from elsewhere
  (identities exchanged at a crossing / touch), a **branch** if only one of them goes on;
- `oracle_regroup`: the predicted points re-grouped by the truth curve they lie on, window by window (cuts at
  window borders are free in the metric): the ceiling of perfect grouping with the same traced pixels.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .data import parse_curves, parse_zone
from .evaluate import PAIR_F_MIN, TAU, _cover, breakdown_well, window_points

MIN_RUN = 20        # points: shorter runs of one nearest predicted curve are flicker, not a handoff
GO_ON = 30          # rows: a curve "goes on" if it has points this far past the handoff


def _labels(q, curves, tau=TAU):
    """Nearest curve index (position in `curves`, a list of (id, points)) within tau of every point of q; -1 if none."""
    if not curves:
        return np.full(len(q), -1)
    pts = np.concatenate([c for _, c in curves])
    ids = np.concatenate([np.full(len(c), i) for i, (_, c) in enumerate(curves)])
    d, j = cKDTree(pts).query(q, distance_upper_bound=tau + 1e-6)
    out = np.full(len(q), -1)
    ok = np.isfinite(d)
    out[ok] = ids[j[ok]]
    return out


def _runs(lab):
    """[(label, start, end)] runs of equal labels, -1 dropped, runs shorter than MIN_RUN dropped, neighbours merged."""
    cuts = np.flatnonzero(np.diff(lab)) + 1
    runs = [(int(lab[s]), s, e) for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(lab)]) if lab[s] >= 0 and e - s >= MIN_RUN]
    out = []
    for r in runs:
        if out and out[-1][0] == r[0]:
            out[-1] = (r[0], out[-1][1], r[2])
        else:
            out.append(r)
    return out


def curve_rows(gt_curves, pred_curves, zone, wid=None):
    """One dict per (truth curve, window) of the well (windows inside the zone, rule "piece")."""
    gt_curves = parse_curves(gt_curves) if isinstance(gt_curves, str) else gt_curves
    pred_curves = parse_curves(pred_curves) if isinstance(pred_curves, str) else pred_curves
    zone = parse_zone(zone)
    gw, pw = window_points(gt_curves, zone), window_points(pred_curves, zone)
    rows = []
    for w, G in gw.items():
        P = pw.get(w, [])
        ng, npd = len(G), len(P)
        rec, rec_any = _cover(G, P, ng, npd, TAU)
        prc, _ = _cover(P, G, npd, ng, TAU)
        prc = prc.T
        F = np.where(rec + prc > 0, 2 * rec * prc / np.maximum(rec + prc, 1e-12), 0.0)
        matched = np.zeros(ng, bool)
        if ng and npd:
            gi, pi = linear_sum_assignment(-F)
            matched[gi[F[gi, pi] >= PAIR_F_MIN]] = True
        ylo = [q[:, 1].min() for _, q in P]; yhi = [q[:, 1].max() for _, q in P]
        for g, (ci, q) in enumerate(G):
            q = q[np.argsort(q[:, 1], kind="stable")]
            others = [G[k] for k in range(ng) if k != g]
            coinc = float((_labels(q, others) >= 0).mean()) if others else 0.0
            runs = _runs(_labels(q, P))
            frag = swap = branch = 0
            gaps = []
            for (a, _, ea), (b, sb, _) in zip(runs[:-1], runs[1:]):
                yh = q[sb, 1]
                a_on, b_before = yhi[a] > yh + GO_ON, ylo[b] < yh - GO_ON
                if a_on and b_before:
                    swap += 1
                elif not a_on and not b_before:
                    frag += 1; gaps.append(float(ylo[b] - yhi[a]))
                else:
                    branch += 1
            rows.append({"id": wid, "window": w, "curve": int(ci), "n_gt": ng, "n_pred": npd, "matched": bool(matched[g]),
                         "best_f": float(F[g].max()) if npd else 0.0, "covered": float(rec_any[g]) if npd else 0.0,
                         "n_cover": int((rec[g] >= 0.2).sum()) if npd else 0, "coincident": coinc,
                         "handoffs": max(len(runs) - 1, 0), "fragment": frag, "swap": swap, "branch": branch,
                         "max_gap": max(gaps) if gaps else np.nan, "n_pts": len(q)})
    return rows


def oracle_regroup(gt_curves, pred_curves, zone, max_gap=3.0):
    """Predicted points re-grouped by truth curve, per window: points within TAU of a truth curve join that curve's
    group (nearest truth), points off every truth take the group of the nearest on-truth point of the same traced
    curve, traced curves wholly off the truth keep their own group; one output curve per group and window (pieces
    cut where rows jump by more than `max_gap`, at most one point per row)."""
    gt_curves = parse_curves(gt_curves) if isinstance(gt_curves, str) else gt_curves
    pred_curves = parse_curves(pred_curves) if isinstance(pred_curves, str) else pred_curves
    zone = parse_zone(zone)
    gw, pw = window_points(gt_curves, zone), window_points(pred_curves, zone)
    out = []
    for w, P in pw.items():
        G = gw.get(w, [])
        groups = {}
        for k, (_, q) in enumerate(P):
            lab = _labels(q, G)
            on = np.flatnonzero(lab >= 0)
            if len(on):                                  # off-truth wobbles stay with their neighbours on the curve
                j = np.clip(np.searchsorted(on, np.arange(len(q))), 1, len(on) - 1) if len(on) > 1 else np.zeros(len(q), int)
                if len(on) > 1:
                    left, right = on[j - 1], on[j]
                    j = np.where(np.abs(np.arange(len(q)) - left) <= np.abs(right - np.arange(len(q))), j - 1, j)
                lab = lab[on[j]]
            for key in np.unique(lab):
                sel = q[lab == key]
                groups.setdefault(("g", int(key)) if key >= 0 else ("p", k), []).append(sel)
        for pts in groups.values():
            pts = np.concatenate(pts)
            pts = pts[np.argsort(pts[:, 1], kind="stable")]
            _, first = np.unique(np.rint(pts[:, 1]), return_index=True)
            pts = pts[np.sort(first)]
            cuts = np.flatnonzero(np.diff(pts[:, 1]) > max_gap) + 1
            pieces = [p for p in np.split(pts, cuts) if len(p) >= 2]
            if pieces:
                out.append(pieces)
    return out


def well_report(args):
    """Pool worker: (well id, truth JSON, prediction JSON, zone JSON) -> (window rows as traced, window rows
    after oracle regrouping, truth-curve rows)."""
    wid, gt_json, pred_json, zone_json = args
    try:
        gt, pr = parse_curves(gt_json), parse_curves(pred_json)
        base = breakdown_well(gt, pr, zone_json, wid)
        regroup = breakdown_well(gt, oracle_regroup(gt, pr, zone_json), zone_json, wid)
        return base, regroup, curve_rows(gt, pr, zone_json, wid)
    except Exception as e:  # noqa: BLE001
        print("well_report failed", wid, repr(e)[:200], flush=True)
        return None
