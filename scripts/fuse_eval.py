"""Map-level ensemble of two models on the batch-12 evaluation wells (notebook 30).

1. Fuse every well's maps (`embed.fuse_maps`: mean probability, both embeddings side by side, each scaled by 1 / its
   model's EMB_T) into --out/maps.
2. Public graph + Aeterna's ranked filter (THR 128, cutoff 0.4) on the fused maps for a few cells of the graph's
   embedding thresholds (EMB_T:GAP_EMB_T in the fused units, where both models at their own threshold = sqrt(2)),
   official metric on the tuning / holdout wells; best cell by the tuning wells -> --out/summary.json.

Then `scripts/sections_hpc.py --maps <out>/maps --emb-t .. --gap-emb-t ..` gives sections, window classifiers and
routing on the fused maps.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from rogii import embed as EM  # noqa: E402

G = {}


def fuse_job(w):
    a = EM.load_maps(os.path.join(G["a"], f"{w}.npz"))
    b = EM.load_maps(os.path.join(G["b"], f"{w}.npz"))
    prob, feats = EM.fuse_maps(a, b, G["sa"], G["sb"], G["wa"])
    EM.save_maps(os.path.join(G["out"], f"{w}.npz"), prob, feats)
    m = prob >= 128
    cov = np.zeros(prob.shape, bool)
    cov[feats[0], feats[1]] = True
    return w, {"mask_px": int(m.sum()), "embedded": float((cov & m).sum() / max(1, m.sum())),
               "a_px": int(len(a[1][0])), "b_px": int(len(b[1][0])), "both_px": int(len(feats[0]))}


def graph_job(args):
    from threadpoolctl import threadpool_limits
    import metric
    w, cells = args
    prob, feats = EM.load_maps(os.path.join(G["out"], f"{w}.npz"))
    out = {}
    with threadpool_limits(1):
        for et, gt in cells:
            cs = EM.raw_curves(prob, feats, {"EMB_T": et, "GAP_EMB_T": gt})
            out[(et, gt)] = json.dumps(EM.ranked_filter(cs, prob, metric=metric), separators=(",", ":"))
    return w, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="maps folder of model A (e.g. net2)")
    ap.add_argument("--b", required=True, help="maps folder of model B (e.g. the public checkpoint)")
    ap.add_argument("--scale-a", type=float, required=True, help="1 / model A's EMB_T")
    ap.add_argument("--scale-b", type=float, required=True, help="1 / model B's EMB_T")
    ap.add_argument("--weight-a", type=float, default=0.5, help="weight of A's probability")
    ap.add_argument("--data", required=True, help="dir with eval_wells.json and train_curves_b12.csv")
    ap.add_argument("--metric-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="1.0:0.82,1.2:1.0,1.41:1.16,1.6:1.3")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.metric_dir)
    import metric

    t0 = time.time()
    ev = json.load(open(os.path.join(a.data, "eval_wells.json")))
    TUNE, HOLD = list(ev["tune"]), list(ev["hold"])
    if a.limit:
        TUNE, HOLD = TUNE[:a.limit], HOLD[:a.limit]
    wells = TUNE + HOLD
    maps = os.path.join(a.out, "maps")
    os.makedirs(maps, exist_ok=True)
    G.update(a=a.a, b=a.b, sa=a.scale_a, sb=a.scale_b, wa=a.weight_a, out=maps)
    with mp.get_context("fork").Pool(a.procs) as pool:
        st = dict(pool.map(fuse_job, wells, chunksize=1))
    s = pd.DataFrame(st).T
    print(f"fused {len(wells)} wells in {time.time() - t0:.0f} s | share of mask pixels (p >= 0.5) with both "
          f"embeddings: median {s['embedded'].median():.3f} min {s['embedded'].min():.3f} | embedded px A "
          f"{s['a_px'].sum():.3g} B {s['b_px'].sum():.3g} both {s['both_px'].sum():.3g}", flush=True)

    cells = [tuple(float(v) for v in c.split(":")) for c in a.cells.split(",")]
    t1 = time.time()
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=4) as pool:
        R = dict(pool.map(graph_job, [(w, cells) for w in wells], chunksize=1))
    b12 = pd.read_csv(os.path.join(a.data, "train_curves_b12.csv")).set_index("id")

    def official(ids, js):
        sol = b12.loc[ids, ["curves", "zone"]].reset_index()
        sol["Usage"] = "Public"
        return metric.score(sol, pd.DataFrame({"id": ids, "curves": [js[w] for w in ids]}), "id")

    res = {}
    for c in cells:
        js = {w: R[w][c] for w in wells}
        res[f"{c[0]}:{c[1]}"] = {"tune": official(TUNE, js), "hold": official(HOLD, js)}
        print(f"graph + ranked, fused, EMB_T {c[0]} GAP_EMB_T {c[1]}: tune {res[f'{c[0]}:{c[1]}']['tune']:.4f} "
              f"hold {res[f'{c[0]}:{c[1]}']['hold']:.4f}", flush=True)
    best = max(res, key=lambda k: res[k]["tune"])
    json.dump({"cells": res, "best_cell": [float(v) for v in best.split(":")], "fuse": vars(a),
               "embedded_median": float(s["embedded"].median())}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"best cell by tune {best}: tune {res[best]['tune']:.4f} hold {res[best]['hold']:.4f} "
          f"({time.time() - t1:.0f} s graphs, {time.time() - t0:.0f} s total)", flush=True)


if __name__ == "__main__":
    main()
