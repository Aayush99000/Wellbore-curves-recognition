"""Learned linking: replace the tracker's hand-set junction and gap costs by learned probabilities.

The tracker is a multi-object tracker in disguise (rows = time, segments = tracklets, junctions =
occlusions). At every junction it weighs (incoming curve, outgoing segment) pairs, and at every gap
(curve end, curve start further down) pairs. `track_curves(..., collect={})` records those candidates with
their features (`track.JUNCTION_FEATURES`, `track.GAP_FEATURES`); here every segment gets the annotated
curve it lies on, so every candidate gets a label (same curve or not), and two gradient-boosted classifiers
learn P(same curve). `track_curves(..., linker=Linker)` then uses -log P as the matching cost.

- `segment_labels(S, inst)`: annotated curve id per segment (0 = none, -1 = ambiguous);
- `collect_well(args)`: pool worker -> labelled junction / gap feature rows of one well;
- `Linker`: the two classifiers; `fit(XJ, yJ, XG, yG)`, `junction(F)`, `gap(F)`;
- `trace_well(args)`: pool worker -> JSON curves of one well, with the global linker (`set_global`).
"""
import os

import numpy as np

from . import data as D
from . import submit as S_
from . import track as T

_GLOBAL = {"linker": None}


def instance_map(curves, H, W, thickness=5):
    """uint8 (H, W): annotated curve index + 1 drawn `thickness` px wide (last drawn wins where they overlap)."""
    from .crops import draw_instances
    return draw_instances(curves, 0, 0, H, W, thickness=thickness, margin=0)


def segment_labels(S, inst, min_share=0.7):
    """Per segment: the annotated curve id most of its run centres fall on; 0 if none, -1 if no id has
    at least `min_share` of the labelled centres (segment on two curves at once)."""
    idx = S.order
    xc = ((S.x0[idx] + S.x1[idx]) // 2).astype(np.int64)
    ids = inst[S.y[idx], np.clip(xc, 0, inst.shape[1] - 1)].astype(np.int64)
    seg = np.repeat(np.arange(S.n), S.len)
    lab = np.zeros(S.n, np.int64)
    m = ids > 0
    if not m.any():
        return lab
    key = seg[m] * 1024 + ids[m]
    u, c = np.unique(key, return_counts=True)
    us, ui = u // 1024, u % 1024
    tot = np.bincount(us, weights=c, minlength=S.n)
    best = np.zeros(S.n); arg = np.zeros(S.n, np.int64)
    for s_, i_, c_ in zip(us, ui, c):
        if c_ > best[s_]:
            best[s_], arg[s_] = c_, i_
    has = tot > 0
    lab[has] = np.where(best[has] >= min_share * tot[has], arg[has], -1)
    return lab


def _rows(col, lab, spurious=None):
    """Labelled feature rows from a tracker `collect` dict. lab: per-segment curve id (>0), 0 none, -1 ambiguous.
    spurious: per-segment bool, True for unlabelled segments inside the zone (false detections): a pair of a
    labelled and a spurious segment is a negative (do not join a real curve into junk)."""
    out = []
    for key in ("J", "G"):
        rows = col[key]
        nf = len(T.JUNCTION_FEATURES if key == "J" else T.GAP_FEATURES)
        if not rows:
            out += [np.zeros((0, nf), np.float32), np.zeros(0, np.int8)]
            continue
        a = np.concatenate([r[0] for r in rows]); b = np.concatenate([r[1] for r in rows])
        X = np.concatenate([r[2] for r in rows])
        la, lb = lab[a], lab[b]
        ok = (la > 0) & (lb > 0)
        y = la == lb
        if spurious is not None:
            neg = ((la > 0) & spurious[b]) | (spurious[a] & (lb > 0))
            ok |= neg
            y = np.where(neg, False, y)
        out += [X[ok].astype(np.float32), y[ok].astype(np.int8)]
    return tuple(out)


def collect_well(args):
    """(image path, mask path, curves JSON, tracker kwargs) -> (XJ, yJ, XG, yG) on the true mask."""
    img_path, mask_path, curves_json, kw = args
    try:
        mask = D.load_mask(mask_path) > 0
        image = D.load_image(img_path)
        col = {}
        T.track_curves(mask, image, collect=col, **(kw or {}))
        lab = segment_labels(col["S"], instance_map(D.parse_curves(curves_json), *mask.shape))
        return _rows(col, lab)
    except Exception as e:  # noqa: BLE001
        print("collect failed", img_path, repr(e)[:200], flush=True)
        return None


def segments_in_zone(S, zone):
    """Per segment: True if most of its run centres lie inside the evaluation zone."""
    from .geometry import in_zone
    idx = S.order
    pts = np.column_stack([(S.x0[idx] + S.x1[idx]) / 2.0, S.y[idx]])
    inside = in_zone(pts, zone).astype(float)
    seg = np.repeat(np.arange(S.n), S.len)
    return np.bincount(seg, weights=inside, minlength=S.n) > 0.5 * S.len


def collect_pred_well(args):
    """(image path, .npz with "prob", curves JSON, zone JSON, threshold, tracker kwargs, delete npz) ->
    (XJ, yJ, XG, yG) on the PREDICTED mask: segments on an annotated curve get its id, unlabelled segments
    inside the zone are false detections (negatives), segments outside the zone are ignored."""
    img_path, npz, curves_json, zone_json, thr, kw, delete = args
    try:
        from threadpoolctl import threadpool_limits
        from .infer import load_prob
        prob = load_prob(npz)[0]
        if delete:
            os.remove(npz)
        image = D.load_image(img_path)
        col = {}
        with threadpool_limits(1):
            T.track_curves(prob >= int(round(thr * 255)), image, collect=col, prob=prob, **(kw or {}))
        S = col["S"]
        lab = segment_labels(S, instance_map(D.parse_curves(curves_json), *prob.shape))
        spurious = (lab == 0) & segments_in_zone(S, D.parse_zone(zone_json))
        return _rows(col, lab, spurious)
    except Exception as e:  # noqa: BLE001
        print("collect_pred failed", img_path, repr(e)[:200], flush=True)
        return None


class Linker:
    """P(same curve) for junction and gap candidates (two HistGradientBoosting classifiers)."""

    def __init__(self, **params):
        self.params = {"max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 1.0, **params}
        self.mj = self.mg = None

    def fit(self, XJ, yJ, XG, yG):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.mj = HistGradientBoostingClassifier(**self.params).fit(XJ, yJ) if len(np.unique(yJ)) > 1 else None
        self.mg = HistGradientBoostingClassifier(**self.params).fit(XG, yG) if len(np.unique(yG)) > 1 else None
        return self

    # feature lists only grow by appending (track.GAP_FEATURES_V1 -> GAP_FEATURES): a model uses the leading
    # columns it was trained on, so older pickled linkers keep working with a newer tracker
    def junction(self, F):
        if self.mj is None:
            return np.full(len(F), 0.5)
        return self.mj.predict_proba(np.asarray(F, np.float32)[:, :self.mj.n_features_in_])[:, 1]

    def gap(self, F):
        if self.mg is None:
            return np.full(len(F), 0.5)
        return self.mg.predict_proba(np.asarray(F, np.float32)[:, :self.mg.n_features_in_])[:, 1]


def _resolve(use):
    """use: False / True (the global linker) / a path to a pickled Linker (loaded once per process)."""
    if isinstance(use, str):
        if _GLOBAL.get("path") != use:
            import pickle
            _GLOBAL["file_linker"] = pickle.load(open(use, "rb")); _GLOBAL["path"] = use
        return _GLOBAL["file_linker"]
    return _GLOBAL["linker"] if use else None


def set_global(linker):
    """Make `linker` visible to `trace_well` workers forked afterwards."""
    _GLOBAL["linker"] = linker


def trace_well(args):
    """(image path, mask path or None, prob .npz or None, threshold, tracker kwargs, use linker) -> JSON."""
    img_path, mask_path, npz, thr, kw, use = args
    try:
        from threadpoolctl import threadpool_limits
        from .infer import load_prob
        image = D.load_image(img_path)
        prob = None if mask_path else load_prob(npz)[0]
        mask = D.load_mask(mask_path) > 0 if mask_path else prob >= int(round(thr * 255))
        # thousands of tiny predict calls: one thread each (OpenMP thread pools in forked workers thrash)
        with threadpool_limits(1):
            cs = T.track_curves(mask, image, linker=_resolve(use), prob=prob, **(kw or {}))
        return S_.to_json(cs)
    except Exception as e:  # noqa: BLE001
        print("trace failed", img_path, repr(e)[:200], flush=True)
        return "[]"


ORACLE_MODES = ("pred", "no_fp", "add_fn", "true")


def _dilate(m, r, block=16384):
    """Binary dilation by a (2r+1)^2 square, in row blocks (wells reach ~300k rows)."""
    import cv2
    out = np.zeros(m.shape, np.uint8)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    for y0 in range(0, m.shape[0], block):
        a, b = max(0, y0 - r), min(m.shape[0], y0 + block + r)
        d = cv2.dilate(m[a:b].astype(np.uint8), k)
        out[y0:min(m.shape[0], y0 + block)] = d[y0 - a:y0 - a + min(block, m.shape[0] - y0)]
    return out.astype(bool)


def oracle_prob(prob, true, mode, r=3):
    """Probability map with the model's errors partly replaced by the truth (mask ablations):
    "pred" as predicted; "no_fp" with every pixel farther than r px from a true curve pixel set to 0 (false
    detections removed); "add_fn" with every true curve pixel set to 255 (missed ink added); "true" the true
    mask alone (255 on curve pixels: the tracker's ceiling)."""
    if mode == "pred":
        return prob
    if true.shape != prob.shape:                       # defensive: crop / pad the mask to the map
        t = np.zeros(prob.shape, bool)
        h, w = min(true.shape[0], prob.shape[0]), min(true.shape[1], prob.shape[1])
        t[:h, :w] = true[:h, :w]
        true = t
    if mode == "no_fp":
        return np.where(_dilate(true, r), prob, 0).astype(np.uint8)
    if mode == "add_fn":
        return np.where(true, 255, prob).astype(np.uint8)
    if mode == "true":
        return true.astype(np.uint8) * 255
    raise ValueError(mode)


def track_stats(args):
    """Pool worker for pruning studies: (image path, .npz with "prob", thresholds, tracker kwargs, use linker
    [, true mask path, oracle mode]) -> {threshold: (curves, piece stats)} with the curve cap lifted, as
    `rogii.prune.track_stats`. With a mask path the map first goes through `oracle_prob`."""
    from threadpoolctl import threadpool_limits
    from . import prune as P
    path, npz, thresholds, kw, use = args[:5]
    mask_path, mode = (args[5], args[6]) if len(args) > 6 else (None, "pred")
    try:
        from .infer import load_prob
        prob = load_prob(npz)[0]
        if mode != "pred":
            prob = oracle_prob(prob, D.load_mask(mask_path), mode)
        image = D.load_image(path)
        out = {}
        with threadpool_limits(1):
            for t in thresholds:
                cs = T.track_curves(prob >= int(round(t * 255)), image, linker=_resolve(use), prob=prob,
                                    **{**(kw or {}), "max_curves": 10 ** 6})
                cs = [[np.asarray(q, np.float32) for q in c] for c in cs]
                out[t] = (cs, P.piece_stats(cs, prob))
        return out
    except Exception as e:  # noqa: BLE001
        print("track_stats failed", path, repr(e)[:200], flush=True)
        return {}
