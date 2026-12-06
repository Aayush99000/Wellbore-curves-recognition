"""Whole-well inference: scans -> line probability (GPUs) -> curves (CPU workers) -> submission JSON.

The GPUs run in threads of the main process (one per GPU); the tracker runs in a process pool that must be
created *before* CUDA is touched (a CUDA context does not survive a fork). Probability maps go from the
GPU threads to the workers through .npz files in a scratch folder (with an embedding head also the sparse
per-pixel embeddings of the mask pixels).
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import data as D
from . import prune as P
from . import submit as S
from . import track as T


def save_compact(path, prob, lo=26):
    """Probability map (H, W) uint8 -> compressed .npz with only the pixels >= `lo` (default 0.1): a packed
    bitmask plus their values. A few MB per well instead of ~100 MB; `load_prob` restores the map (pixels
    below `lo` become 0, which leaves masks at any threshold >= lo and the support along curves unchanged
    in practice)."""
    keep = prob >= lo
    np.savez_compressed(path, shape=np.array(prob.shape, np.int64), bits=np.packbits(keep.ravel()),
                        vals=prob[keep])


def load_prob(path):
    """uint8 (H, W) probability from a .npz written by `save_compact` or holding a full "prob" array.
    Returns (prob, z) where z is the opened npz (for embeddings, if any)."""
    z = np.load(path)
    if "prob" in z.files:
        return z["prob"], z
    H, W = (int(v) for v in z["shape"])
    keep = np.unpackbits(z["bits"], count=H * W).astype(bool).reshape(H, W)
    prob = np.zeros((H, W), np.uint8)
    prob[keep] = z["vals"]
    return prob, z


_PICKLED = {}


def _pickled(path):
    """A pickled model found by file name under the inputs (else at `path`), loaded once per process."""
    if path not in _PICKLED:
        import pickle
        _PICKLED[path] = pickle.load(open(find_file(os.path.basename(path)) or path, "rb"))
    return _PICKLED[path]


def trace_npz(args):
    """Worker: (image path, .npz from the GPU part, threshold, tracker kwargs[, use embeddings]) -> (JSON, error).
    Keeps the .npz, so several tracker settings can reuse one prediction."""
    path, prob_path, threshold, track_kw = args[:4]
    use_emb = args[4] if len(args) > 4 else True
    try:
        prob, z = load_prob(prob_path)
        emb = (z["ey"], z["ex"], z["ev"]) if use_emb and "ev" in z.files else None
        image = D.load_image(path)
        kw = dict(track_kw or {})
        policy = kw.pop("prune", None)
        linker = None
        if kw.pop("use_linker", False):         # learned linker set by rogii.linker.set_global before the fork
            from . import linker as L
            linker = L._GLOBAL["linker"]
        cf = kw.pop("curve_filter", None)       # {"path": pickled {"clf", "policy"}}: learned filter (notebook 19)
        co = kw.pop("coincide", None)           # {"path": pickled {"clf", "p_min", "extend_L"}}: copies (notebook 20)
        if policy is not None or cf:            # trace without the cap, drop weak pieces / curves, then cap
            kw["max_curves"] = 10 ** 6
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):              # the classifiers too: OpenMP threads in 4 workers thrash
            cs = T.track_curves(prob >= int(round(threshold * 255)), image, emb=emb, linker=linker, prob=prob, **kw)
            if cf:
                from . import curvefilter as CF
                cs, pf = CF.filter_curves(cs, prob, image, _pickled(cf["path"]), return_p=True)
                if co:
                    from . import coincide as CO
                    cs = CO.apply_model(cs, pf, prob, image, _pickled(co["path"]))
        if policy is not None and not cf:
            cs = P.apply(cs, P.piece_stats(cs, prob), policy)
        return S.to_json(cs), ""
    except Exception as e:  # noqa: BLE001  (one bad well must not stop the submission)
        return "[]", repr(e)[:200]


def post(args):
    """Worker: probability file -> JSON curves for one well (the file is removed afterwards)."""
    out = trace_npz(args)
    try:
        os.remove(args[1])
    except OSError:
        pass
    return out


def run_wells(paths, nets, devices, pool, threshold, scratch="/tmp/prob", track_kw=None, log_every=50):
    """{path: (json, error)} for every image path. `nets[k]` lives on `devices[k]`."""
    from .model import n_emb, predict_well
    os.makedirs(scratch, exist_ok=True)
    use_emb = n_emb(nets[0]) > 0
    threads = [ThreadPoolExecutor(1) for _ in devices]

    def gpu_job(path, k):
        image = D.load_image(path)
        out = os.path.join(scratch, os.path.basename(path)[:-4] + ".npz")
        if use_emb:     # embeddings only where the tracker will look: the mask pixels
            prob, (ey, ex, ev) = predict_well(nets[k], image, devices[k], emb_thr=(int(round(threshold * 255)) - 0.5) / 255.0)
            np.savez(out, prob=prob, ey=ey, ex=ex, ev=ev)
        else:
            np.savez(out, prob=predict_well(nets[k], image, devices[k]))
        return out

    results, waiting, t0 = {}, [], time.time()
    chunk = max(2, 2 * len(devices) * 2)
    for c0 in range(0, len(paths), chunk):
        part = paths[c0:c0 + chunk]
        futs = [threads[i % len(devices)].submit(gpu_job, p, i % len(devices)) for i, p in enumerate(part)]
        for p, r in waiting:
            results[p] = r.get()
        waiting = [(p, pool.apply_async(post, ((p, f.result(), threshold, track_kw),))) for p, f in zip(part, futs)]
        done = c0 + len(part)
        if done % log_every < chunk:
            print(f"  {done}/{len(paths)} wells  {time.time() - t0:.0f} s", flush=True)
    for p, r in waiting:
        results[p] = r.get()
    return results


def map_wells(n_per_batch=25, n_hold=40):
    """The wells notebook 14a saves maps for: ({batch: [ids]} of linker-training wells b01-b11, batch-12 tuning
    ids = sample(40, rs 0) + sample(30, rs 1), batch-12 holdout ids = 40 of the rest, rs 3)."""
    import pandas as pd
    train = {}
    for b in range(1, 12):
        tag = f"b{b:02d}"
        train[tag] = list(D.load_curves_csv(tag).sample(frac=1.0, random_state=0).head(n_per_batch)["id"])
    b12 = D.load_curves_csv("b12")[["id"]]
    tune = pd.concat([b12.sample(min(40, len(b12)), random_state=0), b12.sample(min(30, len(b12)), random_state=1)])
    tune = tune.drop_duplicates("id")
    rest = b12[~b12["id"].isin(tune["id"])]
    hold = rest.sample(min(n_hold, len(rest)), random_state=3)
    return train, list(tune["id"]), list(hold["id"])


def find_file(name, root=None):
    root = root or D.input_root()
    for d, _, files in os.walk(root):
        if name in files:
            return os.path.join(d, name)
    return None


def load_card(root=None):
    p = find_file("model_card.json", root)
    return json.load(open(p)) if p else {}
