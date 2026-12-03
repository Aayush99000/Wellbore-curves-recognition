"""Pruning weak traced curves.

Every extra curve inside the zone that matches nothing costs half a missed curve, and the 300-curve cap
already showed that the tracker's short curves are mostly false detections (removing the cap scored worse).
Here every piece of every curve gets its *support*: the mean predicted probability along the piece,
sampled every pixel. A policy then drops weak pieces, then weak or short curves, and keeps at most
`max_curves`, ranked by length x support.

- `piece_stats(curves, prob)`: per curve, per piece: (length px, support 0..1);
- `apply(curves, stats, policy)`: the pruned curves;
- `track_stats(args)`: pool worker for tuning: prediction file -> tracked curves + stats at several thresholds.
"""
import numpy as np

from .geometry import resample_piece

DEFAULT = dict(min_sup=0.0, min_len=50.0, piece_min_sup=0.0, piece_min_len=0.0, max_curves=300,
               rank="len_sup")    # "len_sup": length x support; "len": length only (what the plain cap does)


def piece_stats(curves, prob):
    """[[(length, support), ...] per piece] per curve; support = mean prob / 255 at 1 px samples."""
    H, W = prob.shape
    out = []
    for pieces in curves:
        st = []
        for p in pieces:
            p = np.asarray(p, float)
            if len(p) < 2:
                st.append((0.0, 0.0))
                continue
            q = resample_piece(p, 1.0)
            L = float(np.hypot(*np.diff(p, axis=0).T).sum())
            x = np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1)
            y = np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1)
            st.append((L, float(prob[y, x].mean()) / 255.0))
        out.append(st)
    return out


def apply(curves, stats, policy=None):
    """Drop pieces below piece_min_len / piece_min_sup, then curves below min_len / min_sup (support
    weighted by piece length), keep the `max_curves` best by length x support."""
    p = {**DEFAULT, **(policy or {})}
    kept = []
    for pieces, st in zip(curves, stats):
        keep = [(q, L, s) for q, (L, s) in zip(pieces, st)
                if L >= p["piece_min_len"] and s >= p["piece_min_sup"]]
        if not keep:
            continue
        L = sum(t[1] for t in keep)
        if L <= 0:
            continue
        sup = sum(t[1] * t[2] for t in keep) / L
        if L >= p["min_len"] and sup >= p["min_sup"]:
            kept.append((L * sup if p["rank"] == "len_sup" else L, [t[0] for t in keep]))
    kept.sort(key=lambda t: -t[0])
    return [c for _, c in kept[:int(p["max_curves"])]]


def track_stats(args):
    """Pool worker: (image path, .npz with "prob", thresholds, tracker kwargs) ->
    {threshold: (curves, stats)} with the tracker's own curve cap lifted. Errors give {}."""
    from . import data as D
    from . import track as T
    path, npz, thresholds, track_kw = args
    try:
        prob = np.load(npz)["prob"]
        image = D.load_image(path)
        out = {}
        for t in thresholds:
            cs = T.track_curves(prob >= int(round(t * 255)), image, **{**(track_kw or {}), "max_curves": 10 ** 6})
            cs = [[np.asarray(q, np.float32) for q in c] for c in cs]
            out[t] = (cs, piece_stats(cs, prob))
        return out
    except Exception as e:  # noqa: BLE001
        print("track_stats failed", path, repr(e)[:200], flush=True)
        return {}
