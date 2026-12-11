"""Batch-12 evaluation of a net2 checkpoint against the public ResNet-34 embedding checkpoint, through the same
downstream path (`embed.raw_curves` graph + `embed.ranked_filter`, THR 128, cutoff 0.4), official metric.

1. GPU: maps (uint8 probability + float16 embeddings of pixels >= 0.3) of the 68 tuning + 40 holdout wells of
   notebook 22 (`eval_wells.json` of scripts/prep_net2.py), kept in --maps (re-used by later runs);
   `--ckpt public` runs the public checkpoint (`embed.load_net`, SHA-256 checked) instead of a net2 checkpoint.
2. CPU pool (forked before CUDA): graph + ranked pruning for every (EMB_T, GAP_EMB_T) cell of the grid (the graph's
   embedding-distance thresholds; the unit-sphere 16-d embedding needs other values than the public 6-d one).
3. Official metric on the tuning wells for every cell -> best cell; holdout scored for every cell (reported, not used
   to choose). The public checkpoint's curves of notebook 22 (`base22.pkl`, THR 128 + ranked 0.4) are scored the same
   way, then a per-window breakdown (rogii.evaluate) by truth curves per window (1 / 2-3 / 4-8 / 9-16 / 17+).

Writes --out/{summary.json, grid.csv, buckets.csv, perwell.csv, curves.pkl}.

    python scripts/eval_net2.py --ckpt runs/m01/ema_20000.pt --data .../data --metric-dir .../test --out runs/m01/eval
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import data as D, embed as EM, evaluate as E  # noqa: E402

BUCKETS = ([0, 1, 3, 8, 16, 999], ["1", "2-3", "4-8", "9-16", "17+"])


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="net2 checkpoint (EMA weights used) or 'public'")
    ap.add_argument("--data", required=True, help="prep_net2 root: eval_wells.json, base22.pkl, train_curves_b12.csv, "
                                                  "train_images_b12/")
    ap.add_argument("--metric-dir", required=True, help="folder with the official metric.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default="", help="folder for the maps (default: --out/maps)")
    ap.add_argument("--thr", type=int, default=128)
    ap.add_argument("--cut", type=float, default=0.4)
    ap.add_argument("--emb-t", default="0.35,0.5,0.65", help="graph EMB_T values (touching / near chains)")
    ap.add_argument("--gap-emb-t", default="0.45,0.6,0.75", help="graph GAP_EMB_T values (vertical gaps)")
    ap.add_argument("--cells", default="", help="explicit cells 'a:b,c:d' instead of the EMB_T x GAP_EMB_T grid")
    ap.add_argument("--band", type=int, default=1536)
    ap.add_argument("--halo", type=int, default=128)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="wells per set (0 = all), for tests")
    ap.add_argument("--no-base", action="store_true", help="skip scoring the public checkpoint's notebook-22 curves")
    ap.add_argument("--keep-maps", type=int, default=1)
    ap.add_argument("--public-ckpt", default="/scratch/katoch.aa/rogii24/ckpt/model.pt")
    return ap.parse_args()


def trace_cells(args):
    """CPU worker: one well's maps -> {(EMB_T, GAP_EMB_T): ranked JSON} for every cell, + {"raw": raw JSON of the
    first cell} (raw graphs of every cell would not fit in memory for 108 wells)."""
    path, cells, thr, cut = args
    t0 = time.time()
    try:
        from threadpoolctl import threadpool_limits
        prob, feats = EM.load_maps(path)
        try:
            import metric
        except ImportError:
            metric = None
        out, model = {}, EM.ranked_model()
        with threadpool_limits(1):
            for k, (a, b) in enumerate(cells):
                p = {"THR": thr} if a is None else {"THR": thr, "EMB_T": a, "GAP_EMB_T": b}
                raw = EM.raw_curves(prob, feats, p)
                ranked = EM.ranked_filter(raw, prob, model, metric, score_threshold=cut)
                out[(a, b)] = json.dumps(ranked, separators=(",", ":"))
                if k == 0:
                    out["raw"] = json.dumps(raw, separators=(",", ":"))
        return out, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return {}, time.time() - t0, repr(ex)[:300]


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    maps_dir = a.maps or os.path.join(a.out, "maps")
    os.makedirs(maps_dir, exist_ok=True)
    os.environ["ROGII_INPUT"] = a.data
    sys.path.insert(0, a.metric_dir)
    import metric  # noqa: F401  (forked workers see it; ranked_filter uses metric._sample)
    ev = json.load(open(os.path.join(a.data, "eval_wells.json")))
    tune, hold = ev["tune"][:a.limit or None], ev["hold"][:a.limit or None]
    sets = {"tune": tune, "hold": hold}
    wells = tune + hold
    if a.cells:
        cells = [tuple(None if v == "default" else float(v) for v in c.split(":")) for c in a.cells.split(",")]
    else:
        cells = [(x, y) for x in map(float, a.emb_t.split(",")) for y in map(float, a.gap_emb_t.split(","))]
    if a.ckpt == "public":
        cells = [(None, None)] + [c for c in cells if c != (None, None)]
    nproc = a.procs or len(os.sched_getaffinity(0))
    print(f"wells tune {len(tune)} hold {len(hold)} | cells {cells} | THR {a.thr} cut {a.cut} | cpus {nproc}", flush=True)
    pool = mp.get_context("fork").Pool(nproc, maxtasksperchild=4)

    import torch
    from rogii import net2 as N2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.ckpt == "public":
        ck_path = a.ckpt
        net = EM.load_net(a.public_ckpt, dev)
        maps_fn = lambda img: EM.embedding_maps(net, img, dev)                                    # noqa: E731
        info = {"step": None, "cfg": "public ResNet-34"}
    else:
        ck_path = a.ckpt
        net, ck = N2.load_net2(a.ckpt, dev)
        maps_fn = lambda img: N2.embedding_maps2(net, img, dev, band=a.band, halo=a.halo)       # noqa: E731
        info = {"step": ck.get("step"), "cfg": ck.get("cfg")}
        del ck
    print(f"model {ck_path} {info} on {dev}", flush=True)
    gpu = ThreadPoolExecutor(1)

    def gpu_job(w):
        path = os.path.join(maps_dir, f"{w}.npz")
        if os.path.exists(path):
            return path, 0.0, None
        t0 = time.time()
        try:
            prob, (y, x, e) = maps_fn(D.load_image(D.train_image_path(w, "b12")))
            np.savez(path + ".tmp.npz", prob=prob, y=y.astype(np.int32), x=x.astype(np.int32), e=e.astype(np.float16))
            os.replace(path + ".tmp.npz", path)
            return path, time.time() - t0, None
        except Exception as ex:  # noqa: BLE001
            return None, time.time() - t0, repr(ex)[:300]

    t0 = time.time()
    res, gt, ct, errors = {}, [], [], {}
    futs = [(w, gpu.submit(gpu_job, w)) for w in wells]
    pend = []
    for k, (w, f) in enumerate(futs):
        path, sec, err = f.result()
        gt.append(sec)
        if err:
            errors[w] = err
            continue
        pend.append((w, pool.apply_async(trace_cells, ((path, cells, a.thr, a.cut),))))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(wells)} maps, {time.time() - t0:.0f} s", flush=True)
    for w, r in pend:
        out, sec, err = r.get()
        ct.append(sec)
        if err:
            errors[w] = err
        else:
            res[w] = out
    pool.close()
    print(f"maps + graph: {time.time() - t0:.0f} s; GPU median {np.median(gt):.1f} s / well, graph + filter median "
          f"{np.median(ct):.1f} s / well ({len(cells)} cells); errors {len(errors)} {list(errors.items())[:3]}", flush=True)
    del net
    if not a.keep_maps:
        for p in glob.glob(os.path.join(maps_dir, "*.npz")):
            os.remove(p)

    b12 = D.load_curves_csv("b12").set_index("id")

    def official(ids, js):
        sol = b12.loc[ids, ["curves", "zone"]].reset_index()
        sol["Usage"] = "Public"
        sub = pd.DataFrame({"id": ids, "curves": [js(w) for w in ids]})
        return float(metric.score(sol, sub, "id"))

    rows = []
    for k, c in enumerate(cells):
        r = {"EMB_T": c[0], "GAP_EMB_T": c[1]}
        for s, ids in sets.items():
            r[s] = official(ids, lambda w: res.get(w, {}).get(c, "[]"))
        if k == 0:
            for s, ids in sets.items():
                r[f"{s}_raw"] = official(ids, lambda w: res.get(w, {}).get("raw", "[]"))
        rows.append(r)
        print(f"  EMB_T {c[0]} GAP_EMB_T {c[1]}: ranked tune {r['tune']:.4f} hold {r['hold']:.4f}"
              + (f" | raw graph tune {r['tune_raw']:.4f} hold {r['hold_raw']:.4f}" if k == 0 else ""), flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(a.out, "grid.csv"), index=False)
    bi = int(grid["tune"].idxmax())
    best = (grid.at[bi, "EMB_T"], grid.at[bi, "GAP_EMB_T"])
    best = tuple(None if pd.isna(v) else float(v) for v in best)
    print(f"best cell on the tuning wells: {best}", flush=True)

    variants = {"model": lambda w: res.get(w, {}).get(best, "[]")}
    scores = {"model": {"tune": float(grid.at[bi, "tune"]), "hold": float(grid.at[bi, "hold"])}}
    if not a.no_base:
        base = pickle.load(open(os.path.join(a.data, "base22.pkl"), "rb"))
        variants["public"] = lambda w: base[w][(128, 0.4)]
        scores["public"] = {s: official(ids, variants["public"]) for s, ids in sets.items()}
    fw = EM.filter_wells()
    for v, js in variants.items():
        for s, ids in sets.items():
            rest = [w for w in ids if w not in fw]
            scores[v][f"{s} w/o filter wells"] = official(rest, js)
    print("official:", json.dumps(scores, indent=1), flush=True)

    win = []
    for v, js in variants.items():
        sol = b12.loc[wells, ["curves", "zone"]].reset_index()
        sub = pd.DataFrame({"id": wells, "curves": [js(w) for w in wells]})
        win.append(E.breakdown(sol, sub, procs=nproc).assign(variant=v))
    win = pd.concat(win, ignore_index=True)
    win = win[win["has_gt"]].copy()
    win["set"] = np.where(win["id"].isin(set(tune)), "tune", "hold")
    win["bucket"] = pd.cut(win["n_gt"], BUCKETS[0], labels=BUCKETS[1]).astype(str)
    by = win.groupby(["set", "bucket", "variant"], observed=True).agg(
        windows=("score", "size"), score=("score", "mean"), tp=("tp", "sum"), fn=("fn", "sum"), fp=("fp", "sum"),
        split=("split", "sum"), merge=("merge", "sum")).reset_index()
    by.to_csv(os.path.join(a.out, "buckets.csv"), index=False)
    print(by.pivot_table(index=["set", "bucket"], columns="variant", values=["score", "fn", "fp"]).round(4).to_string(),
          flush=True)
    per = win.groupby(["variant", "set", "id"])["score"].mean().unstack("variant").reset_index()
    per.to_csv(os.path.join(a.out, "perwell.csv"), index=False)
    if "public" in per:
        d = per["model"] - per["public"]
        print(f"per well model - public: mean {d.mean():+.4f}, wins {(d > 0.005).sum()} ties {(d.abs() <= 0.005).sum()} "
              f"losses {(d < -0.005).sum()}", flush=True)
    pickle.dump({"model": {w: variants["model"](w) for w in wells}, "best": best, "cells": cells, "tune": tune,
                 "hold": hold}, open(os.path.join(a.out, "curves.pkl"), "wb"))
    N2.save_json(os.path.join(a.out, "summary.json"), {
        "ckpt": ck_path, "model": info, "thr": a.thr, "cut": a.cut, "best_cell": best, "scores": scores,
        "grid": rows, "gpu_s_per_well": float(np.median(gt)), "cpu_s_per_well": float(np.median(ct)),
        "errors": errors, "minutes": (time.time() - t0) / 60})
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
