"""Whole-well inference: scans -> line probability (GPUs) -> curves (CPU workers) -> submission JSON.

The GPUs run in threads of the main process (one per GPU); the tracker runs in a process pool that must be
created *before* CUDA is touched (a CUDA context does not survive a fork). Probability maps go from the
GPU threads to the workers through .npy files in a scratch folder.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import data as D
from . import submit as S
from . import track as T


def post(args):
    """Worker: probability file -> JSON curves for one well."""
    path, prob_path, threshold, track_kw = args
    try:
        prob = np.load(prob_path)
        os.remove(prob_path)
        image = D.load_image(path)
        cs = T.track_curves(prob >= int(round(threshold * 255)), image, **(track_kw or {}))
        return S.to_json(cs), ""
    except Exception as e:  # noqa: BLE001  (one bad well must not stop the submission)
        return "[]", repr(e)[:200]


def run_wells(paths, nets, devices, pool, threshold, scratch="/tmp/prob", track_kw=None, log_every=50):
    """{path: (json, error)} for every image path. `nets[k]` lives on `devices[k]`."""
    from .model import predict_well
    os.makedirs(scratch, exist_ok=True)
    threads = [ThreadPoolExecutor(1) for _ in devices]

    def gpu_job(path, k):
        image = D.load_image(path)
        prob = predict_well(nets[k], image, devices[k])
        out = os.path.join(scratch, os.path.basename(path)[:-4] + ".npy")
        np.save(out, prob)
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


def find_file(name, root=None):
    root = root or D.input_root()
    for d, _, files in os.walk(root):
        if name in files:
            return os.path.join(d, name)
    return None


def load_card(root=None):
    p = find_file("model_card.json", root)
    return json.load(open(p)) if p else {}
