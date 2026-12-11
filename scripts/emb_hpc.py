"""Embedding pipeline on the test wells outside Kaggle (HPC GPU node), for notebook 24.

Same steps as the GPU part of notebook 24: the public embedding checkpoint (rogii.embed, SHA-256 checked) on the
GPU(s), the vendored graph (THR) and Aeterna's ranked pruning (cutoff) in a CPU pool forked before CUDA starts,
with the official metric module on sys.path (its resampler is what the ranked filter uses on Kaggle).

Writes {"EMB": {well: JSON}, "key": (THR, cutoff), "errors": {...}} to --out, every --save-every wells, and skips
wells already in --out, so a job that hits its time limit can be resubmitted. `--copy-features` also stores the copy
candidates of every well's curves (notebook 25, `embed.trace_copy_job`) as "COPYF": {well: (keys, X)}, for
notebook 26's copies of the embedding curves.

    python scripts/emb_hpc.py --test /path/to/rogii-wellbore-test --ckpt model.pt --out emb_test_24.pkl
"""
import argparse
import glob
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import data as D, embed as EM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="folder of asimandia/rogii-wellbore-test (unzipped)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=int, default=128)
    ap.add_argument("--cut", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--no-sha", action="store_true")
    ap.add_argument("--copy-features", action="store_true")
    a = ap.parse_args()

    metric_py = glob.glob(os.path.join(a.test, "**", "metric.py"), recursive=True)
    if metric_py:
        sys.path.insert(0, os.path.dirname(metric_py[0]))
        import metric  # noqa: F401  (workers inherit it; ranked_filter uses metric._sample)
    paths = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(a.test, "**", "*.tif"), recursive=True)}
    ss = glob.glob(os.path.join(a.test, "**", "sample_submission.csv"), recursive=True)
    ids = list(pd.read_csv(ss[0], dtype={"id": str})["id"]) if ss else sorted(paths)
    done = pickle.load(open(a.out, "rb")) if os.path.exists(a.out) else {"EMB": {}, "errors": {}}
    out = {"EMB": dict(done["EMB"]), "key": (a.thr, a.cut), "errors": {}}
    if a.copy_features:
        out["COPYF"] = dict(done.get("COPYF", {}))
        out["EMB"] = {w: js for w, js in out["EMB"].items() if w in out["COPYF"]}
    todo = [w for w in ids if w in paths and w not in out["EMB"]][:a.limit or None]
    nproc = a.procs or len(os.sched_getaffinity(0))
    scratch = os.path.join(a.scratch, f"emb_{os.getpid()}")
    os.makedirs(scratch, exist_ok=True)
    print(f"metric.py: {metric_py[:1]} | images {len(paths)}, ids {len(ids)}, already done {len(out['EMB'])}, "
          f"to do {len(todo)} | cpus {nproc}", flush=True)
    pool = mp.get_context("fork").Pool(nproc, maxtasksperchild=4)          # before CUDA

    import torch
    torch.backends.cudnn.allow_tf32 = False      # Kaggle's T4s have no TF32: keep Ampere+ numerics close to them
    torch.backends.cuda.matmul.allow_tf32 = False
    devices =[f"cuda:{k}" for k in range(torch.cuda.device_count())] or ["cpu"]
    nets = [EM.load_net(a.ckpt, d, check=(not a.no_sha) and k == 0) for k, d in enumerate(devices)]
    print("devices:", devices, [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())], flush=True)
    gpu = [ThreadPoolExecutor(1) for _ in devices]

    def gpu_job(w, k):
        t0 = time.time()
        try:
            prob, feats = EM.embedding_maps(nets[k], D.load_image(paths[w]), devices[k])
            path = os.path.join(scratch, f"{w}.npz")
            np.savez(path, prob=prob, y=feats[0], x=feats[1], e=feats[2])
            return path, time.time() - t0, None
        except Exception as ex:  # noqa: BLE001
            return None, time.time() - t0, repr(ex)[:300]

    def save():
        tmp = a.out + ".tmp"
        pickle.dump(out, open(tmp, "wb"))
        os.replace(tmp, a.out)

    t0, gt, ct = time.time(), [], []
    gq, cq, nxt, last = [], [], 0, 0

    def collect(w, r):
        res, sec, err = r.get()
        ct.append(sec)
        if err:
            out["errors"][w] = err
        elif a.copy_features:
            out["EMB"][w] = res["json"]
            out["COPYF"][w] = (res["keys"], res["X"])
        elif (a.thr, a.cut) in res:
            out["EMB"][w] = res[(a.thr, a.cut)]

    while nxt < len(todo) or gq or cq:
        while nxt < len(todo) and len(gq) < 2 * len(devices) and len(cq) < 2 * nproc:
            k = nxt % len(devices)
            gq.append((todo[nxt], gpu[k].submit(gpu_job, todo[nxt], k)))
            nxt += 1
        if gq and (len(cq) < 2 * nproc or not cq):
            w, f = gq.pop(0)
            path, sec, err = f.result()
            gt.append(sec)
            if err:
                out["errors"][w] = err
            else:
                job = (EM.trace_copy_job, (path, paths[w], a.thr, a.cut)) if a.copy_features else \
                    (EM.trace_job, (path, None, [a.thr], [a.cut]))
                cq.append((w, pool.apply_async(job[0], (job[1],))))
        elif cq:
            collect(*cq.pop(0))
        while cq and cq[0][1].ready():
            collect(*cq.pop(0))
        n = len(out["EMB"]) + len(out["errors"])
        if n - last >= a.save_every:
            last = n
            save()
            print(f"  {len(gt)}/{len(todo)} on GPU, {len(out['EMB'])} wells traced in total, errors "
                  f"{len(out['errors'])}, {time.time() - t0:.0f} s", flush=True)
    pool.close()
    save()
    print(f"done: {len(out['EMB'])} wells with curves, errors {len(out['errors'])} {list(out['errors'].items())[:3]}; "
          f"GPU median {np.median(gt or [0]):.1f} s / well, graph + filter median {np.median(ct or [0]):.1f} s / well, "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
