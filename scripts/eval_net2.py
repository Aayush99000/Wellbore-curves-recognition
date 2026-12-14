"""Batch-12 evaluation of a net2 checkpoint against the public ResNet-34 embedding checkpoint, through the same
downstream path (`embed.raw_curves` graph + `embed.ranked_filter`, THR 128, cutoff 0.4), official metric.

1. GPU: maps (uint8 probability + float16 embeddings of pixels >= 0.3) of the 68 tuning + 40 holdout wells of
   notebook 22 (`eval_wells.json` of scripts/prep_net2.py), kept in --maps (re-used by later runs);
   `--ckpt public` runs the public checkpoint (`embed.load_net`, SHA-256 checked) instead of a net2 checkpoint.
2. CPU pool (forked before CUDA): graph + ranked pruning (THR 128, cutoff 0.4) for every (EMB_T, GAP_EMB_T) cell of
   the grid (the graph's embedding-distance thresholds; the unit-sphere 16-d embedding needs other values than the
   public 6-d one).
3. Official metric (`metric.score_per_well` over all 108 wells, set scores = mean of the set's well scores, exactly
   `metric.score` on that set) for every cell -> best cell by the tuning wells; the holdout is reported for every cell,
   never used to choose. The public checkpoint's curves of notebook 22 (`base22.pkl`, THR 128 + ranked 0.4) are
   scored the same way; scores also without the 48 wells Aeterna fit the ranked filter on (`embed.filter_wells`).
4. Secondary (does not change the comparison): at the best cell, a sweep of the graph's mask threshold THR x the
   ranked filter's cutoff (+ the raw graph), best by the tuning wells.
5. Per-window breakdown (rogii.evaluate) by truth curves per window (1 / 2-3 / 4-8 / 9-16 / 17+).

Writes --out/{summary.json, grid.csv, sweep.csv, buckets.csv, windows.csv.gz, perwell.csv (official per-well
scores), curves.pkl}.

    python scripts/eval_net2.py --ckpt runs/m01/ema_20000.pt --data .../data --metric-dir .../test --out runs/m01/eval

v2 (Kaggle): `--maps-only` makes the maps and stops (GPU notebook; `--part k/n` for one GPU each); `--flux 0,0.25,0.75`
makes one maps folder per DeepFlux blend alpha (`--maps`/a0, a0.25, ...: net2.flux_blend, one network pass) from a model
with an offset head; `--input-root` = where the competition files are (default --data; /kaggle/input on Kaggle). A run
whose maps are all cached needs no GPU.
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
    ap.add_argument("--emb-t", default="0.45,0.55,0.65", help="graph EMB_T values (touching / near chains)")
    ap.add_argument("--gap-emb-t", default="0.3,0.375,0.45,0.55", help="graph GAP_EMB_T values (vertical gaps)")
    ap.add_argument("--sweep-thr", default="96,112,128", help="secondary sweep at the best cell: THR values")
    ap.add_argument("--sweep-cut", default="0.2,0.3,0.4,0.5", help="secondary sweep: ranked cutoffs ('' = no sweep)")
    ap.add_argument("--cells", default="", help="explicit cells 'a:b,c:d' instead of the EMB_T x GAP_EMB_T grid")
    ap.add_argument("--band", type=int, default=1536)
    ap.add_argument("--halo", type=int, default=128)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="wells per set (0 = all), for tests")
    ap.add_argument("--no-base", action="store_true", help="skip scoring the public checkpoint's notebook-22 curves")
    ap.add_argument("--keep-maps", type=int, default=1)
    ap.add_argument("--public-ckpt", default="/scratch/katoch.aa/rogii24/ckpt/model.pt")
    ap.add_argument("--input-root", default="", help="competition files root (default: --data)")
    ap.add_argument("--maps-only", action="store_true", help="make the maps (GPU) and stop")
    ap.add_argument("--flux", default="", help="maps-only: DeepFlux blend alphas, one maps folder each (a<alpha>)")
    ap.add_argument("--part", default="", help="maps-only: k/n, wells k, k+n, ...")
    return ap.parse_args()


def maps_only(a, wells):
    """GPU: maps of `wells` (np.savez_compressed, embed.load_maps format) into --maps, or --maps/a<alpha> per alpha."""
    import torch
    from rogii import net2 as N2
    alphas = [float(v) for v in a.flux.split(",") if v.strip()] if a.flux else []
    base = a.maps or os.path.join(a.out, "maps")
    dirs = [os.path.join(base, f"a{al:g}") for al in alphas] if alphas else [base]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    fl = [({"alpha": al} if al > 0 else None) for al in alphas] if alphas else [None]
    if a.part:
        k, n = map(int, a.part.split("/"))
        wells = wells[k::n]
    dev = "cuda"
    net, ck = N2.load_net2(a.ckpt, dev)
    print(f"maps-only {a.ckpt} step {ck.get('step')} cfg {ck.get('cfg')} | {len(wells)} wells | alphas {alphas} -> {dirs}",
          flush=True)
    t0, gt = time.time(), []
    for i, w in enumerate(wells):
        outs = [os.path.join(d, f"{w}.npz") for d in dirs]
        if all(os.path.exists(o) for o in outs):
            continue
        t1 = time.time()
        cnt = getattr(net, "head_cnt", None) is not None        # v3: count classes saved as "c" (same pixels)
        res = N2.embedding_maps2(net, D.load_image(D.train_image_path(w, "b12")), dev, band=a.band, halo=a.halo, flux=fl,
                                 count=cnt)
        for o, (prob, (y, x, e), *c) in zip(outs, res):
            np.savez_compressed(o + ".tmp.npz", prob=prob, y=y.astype(np.int32), x=x.astype(np.int32),
                                e=e.astype(np.float16), **({"c": c[0]} if c else {}))
            os.replace(o + ".tmp.npz", o)
        gt.append(time.time() - t1)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(wells)} wells, {time.time() - t0:.0f} s", flush=True)
    print(f"maps done: {len(gt)} wells in {time.time() - t0:.0f} s, median {np.median(gt) if gt else 0:.1f} s / well",
          flush=True)


def trace_cells(args):
    """CPU worker: one well's maps -> {(EMB_T, GAP_EMB_T, THR, cutoff): JSON} for every cell x THR x cutoff;
    cutoff None = the raw graph (kept only when `raw` is set)."""
    path, cells, thrs, cuts, raw_too = args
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
            for a, b in cells:
                for thr in thrs:
                    p = {"THR": thr} if a is None else {"THR": thr, "EMB_T": a, "GAP_EMB_T": b}
                    raw = EM.raw_curves(prob, feats, p)
                    if raw_too:
                        out[(a, b, thr, None)] = json.dumps(raw, separators=(",", ":"))
                    for cut in cuts:
                        ranked = EM.ranked_filter(raw, prob, model, metric, score_threshold=cut)
                        out[(a, b, thr, cut)] = json.dumps(ranked, separators=(",", ":"))
        return out, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return {}, time.time() - t0, repr(ex)[:300]


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    maps_dir = a.maps or os.path.join(a.out, "maps")
    os.makedirs(maps_dir, exist_ok=True)
    os.environ["ROGII_INPUT"] = a.input_root or a.data
    ev = json.load(open(os.path.join(a.data, "eval_wells.json")))
    tune, hold = ev["tune"][:a.limit or None], ev["hold"][:a.limit or None]
    sets = {"tune": tune, "hold": hold}
    wells = tune + hold
    if a.maps_only:
        return maps_only(a, wells)
    sys.path.insert(0, a.metric_dir)
    import metric  # noqa: F401  (forked workers see it; ranked_filter uses metric._sample)
    if a.cells:
        cells = [tuple(None if v == "default" else float(v) for v in c.split(":")) for c in a.cells.split(",")]
    else:
        cells = [(x, y) for x in map(float, a.emb_t.split(",")) for y in map(float, a.gap_emb_t.split(","))]
    if a.ckpt == "public":
        cells = [(None, None)] + [c for c in cells if c != (None, None)]
    nproc = a.procs or len(os.sched_getaffinity(0))
    print(f"wells tune {len(tune)} hold {len(hold)} | cells {cells} | THR {a.thr} cut {a.cut} | cpus {nproc}", flush=True)
    pool = mp.get_context("fork").Pool(nproc, maxtasksperchild=16)

    import torch
    from rogii import net2 as N2
    missing = [w for w in wells if not os.path.exists(os.path.join(maps_dir, f"{w}.npz"))]
    dev = "cuda" if torch.cuda.is_available() and missing else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net, maps_fn = None, None
    if not missing:
        ck_path = a.ckpt
        if a.ckpt == "public":
            info = {"step": None, "cfg": "public ResNet-34"}
        elif not os.path.isfile(a.ckpt):                   # e.g. the maps folder itself (maps made elsewhere)
            info = {"step": None, "cfg": a.ckpt}
        else:
            ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
            info = {"step": ck.get("step"), "cfg": ck.get("cfg")}
            del ck
        print("all maps cached in", maps_dir, flush=True)
    elif a.ckpt == "public":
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
    paths, gt, errors = {}, [], {}
    thr0, cut0 = a.thr, a.cut

    def collect(pend):
        """Results of (well, task) jobs merged per well; CPU seconds summed per well."""
        out, secs = {}, {}
        for w, r in pend:
            o, sec, err = r.get()
            secs[w] = secs.get(w, 0.0) + sec
            if err:
                errors[w] = err
            else:
                out.setdefault(w, {}).update(o)
        return out, list(secs.values())

    # one CPU task per (well, cell): the heaviest wells take minutes per cell, so a task per well would leave the
    # pool waiting for them; heaviest wells first when their maps are cached
    order = sorted(wells, key=lambda w: -os.path.getsize(os.path.join(maps_dir, f"{w}.npz"))) if not missing \
        else wells
    futs = [(w, gpu.submit(gpu_job, w)) for w in order]
    pend = []
    for k, (w, f) in enumerate(futs):
        path, sec, err = f.result()
        gt.append(sec)
        if err:
            errors[w] = err
            continue
        paths[w] = path
        pend += [(w, pool.apply_async(trace_cells, ((path, [c], [thr0], [cut0], False),))) for c in cells]
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(wells)} maps, {time.time() - t0:.0f} s", flush=True)
    res, ct = collect(pend)
    print(f"maps + graph: {time.time() - t0:.0f} s; GPU median {np.median(gt):.1f} s / well, graph + filter median "
          f"{np.median(ct):.1f} s / well ({len(cells)} cells, max {max(ct, default=0):.0f} s); errors {len(errors)} "
          f"{list(errors.items())[:3]}", flush=True)
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    b12 = D.load_curves_csv("b12").set_index("id")
    sol_all = b12.loc[wells, ["curves", "zone"]].reset_index()
    fw = EM.filter_wells()

    def per_well(js):
        """Official per-well scores of all wells in one call (the metric's own pool); a set's score is the mean of
        its wells' scores, i.e. exactly metric.score on that set."""
        sub = pd.DataFrame({"id": wells, "curves": [js(w) for w in wells]})
        return metric.score_per_well(sol_all, sub, "id")

    def set_scores(pw):
        r = {}
        for tag, keep in (("", lambda w: True), (" w/o filter wells", lambda w: w not in fw)):
            for s_, ids in sets.items():
                v = [pw[w] for w in ids if pw.get(w) is not None and keep(w)]
                r[s_ + tag] = float(np.mean(v)) if v else float("nan")
        return r

    def fmt(r):
        return (f"tune {r['tune']:.4f} hold {r['hold']:.4f} | w/o filter wells tune {r['tune w/o filter wells']:.4f} "
                f"hold {r['hold w/o filter wells']:.4f}")

    # 1. grid of the graph's embedding thresholds at THR 128 / cutoff 0.4 -> best cell by the tuning wells
    rows, PW = [], {}
    for c in cells:
        key = (c[0], c[1], thr0, cut0)
        PW[key] = per_well(lambda w: res.get(w, {}).get(key, "[]"))
        rows.append({"EMB_T": c[0], "GAP_EMB_T": c[1], "THR": thr0, "cut": cut0, **set_scores(PW[key])})
        print(f"  EMB_T {c[0]} GAP_EMB_T {c[1]}: ranked {fmt(rows[-1])}", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(a.out, "grid.csv"), index=False)
    best = cells[int(grid["tune"].idxmax())]
    best_key = (best[0], best[1], thr0, cut0)
    print(f"best cell on the tuning wells: EMB_T {best[0]} GAP_EMB_T {best[1]}", flush=True)

    variants = {"model": lambda w: res.get(w, {}).get(best_key, "[]")}
    perwell = {"model": PW[best_key]}
    if not a.no_base:
        base = pickle.load(open(os.path.join(a.data, "base22.pkl"), "rb"))
        variants["public"] = lambda w: base[w][(128, 0.4)]
        perwell["public"] = per_well(variants["public"])

    # 2. secondary: THR x cutoff (+ raw graph) at the best cell
    thrs = [int(v) for v in a.sweep_thr.split(",") if v.strip()]
    cuts = [float(v) for v in a.sweep_cut.split(",") if v.strip()]
    sweep_rows, sweep_best = [], None
    if thrs and cuts and paths:
        t1 = time.time()
        sres, _ = collect([(w, pool.apply_async(trace_cells, ((paths[w], [best], [t], cuts, True),)))
                           for w in order if w in paths for t in thrs])
        SPW = {}
        for thr in thrs:
            for cut in [None] + cuts:
                key = (best[0], best[1], thr, cut)
                SPW[key] = PW[key] if key in PW else per_well(lambda w: sres.get(w, {}).get(key, "[]"))
                sweep_rows.append({"THR": thr, "cut": "raw" if cut is None else cut, **set_scores(SPW[key])})
                print(f"  sweep THR {thr} {'raw graph' if cut is None else f'cutoff {cut}'}: {fmt(sweep_rows[-1])}",
                      flush=True)
        sweep = pd.DataFrame(sweep_rows)
        sweep.to_csv(os.path.join(a.out, "sweep.csv"), index=False)
        si = int(sweep["tune"].idxmax())
        sweep_best = (int(sweep.at[si, "THR"]), None if sweep.at[si, "cut"] == "raw" else float(sweep.at[si, "cut"]))
        sk = (best[0], best[1], *sweep_best)
        print(f"sweep: best on the tuning wells THR {sweep_best[0]} cutoff {sweep_best[1]} ({time.time() - t1:.0f} s)",
              flush=True)
        if sk != best_key:
            variants["model_sweep"] = lambda w: sres.get(w, {}).get(sk, "[]")
            perwell["model_sweep"] = SPW[sk]
    pool.close()
    if not a.keep_maps:
        for q in glob.glob(os.path.join(maps_dir, "*.npz")):
            os.remove(q)

    scores = {v: set_scores(pw) for v, pw in perwell.items()}
    print("official:", json.dumps(scores, indent=1), flush=True)

    # 3. per-window breakdown by truth curves per window
    win = []
    for v, js in variants.items():
        sub = pd.DataFrame({"id": wells, "curves": [js(w) for w in wells]})
        win.append(E.breakdown(sol_all, sub, procs=nproc).assign(variant=v))
    win = pd.concat(win, ignore_index=True)
    win = win[win["has_gt"]].copy()
    win["set"] = np.where(win["id"].isin(set(tune)), "tune", "hold")
    win["bucket"] = pd.cut(win["n_gt"], BUCKETS[0], labels=BUCKETS[1]).astype(str)
    by = win.groupby(["set", "bucket", "variant"], observed=True).agg(
        windows=("score", "size"), score=("score", "mean"), tp=("tp", "sum"), fn=("fn", "sum"), fp=("fp", "sum"),
        split=("split", "sum"), merge=("merge", "sum")).reset_index()
    by.to_csv(os.path.join(a.out, "buckets.csv"), index=False)
    win.to_csv(os.path.join(a.out, "windows.csv.gz"), index=False)
    print(by.pivot_table(index=["set", "bucket"], columns="variant", values=["score", "fn", "fp"]).round(4).to_string(),
          flush=True)
    per = pd.DataFrame(perwell)
    per.index.name = "id"
    per = per.reset_index()
    per.insert(1, "set", np.where(per["id"].isin(set(tune)), "tune", "hold"))
    per.to_csv(os.path.join(a.out, "perwell.csv"), index=False)
    if "public" in per:
        for s_ in ["tune", "hold"]:
            q = per[per["set"] == s_].dropna(subset=["model", "public"])
            d = q["model"] - q["public"]
            print(f"per well model - public ({s_}): mean {d.mean():+.4f}, wins {(d > 0.005).sum()} ties "
                  f"{(d.abs() <= 0.005).sum()} losses {(d < -0.005).sum()}", flush=True)
    pickle.dump({"model": {w: variants["model"](w) for w in wells}, "best": best, "cells": cells, "tune": tune,
                 "hold": hold, "sweep_best": sweep_best,
                 "model_sweep": {w: variants["model_sweep"](w) for w in wells} if "model_sweep" in variants else None},
                open(os.path.join(a.out, "curves.pkl"), "wb"))
    N2.save_json(os.path.join(a.out, "summary.json"), {
        "ckpt": ck_path, "model": info, "thr": thr0, "cut": cut0, "best_cell": best, "scores": scores,
        "grid": rows, "sweep": sweep_rows, "sweep_best": sweep_best, "gpu_s_per_well": float(np.median(gt)),
        "cpu_s_per_well": float(np.median(ct)), "errors": errors, "minutes": (time.time() - t0) / 60})
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
