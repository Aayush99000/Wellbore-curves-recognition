"""Batch-12 evaluation of a query-model (qcurve) checkpoint with the official metric, comparable with net2 v2
(standalone select 0.8192 tune / 0.7457 holdout) and m11 (routed 0.7594 holdout).

1. GPU: every well of the 68 tune + 40 holdout set (`eval_wells.json`) in non-overlapping 1,600-row windows aligned
   with the metric's windows, plus 32 rows of context (white beyond the image), full width padded to 32; EMA weights.
2. CPU pool (forked before CUDA): each window's queries with sigmoid(cls) >= the lowest threshold -> per-row runs
   -> polylines (`qcurve.decode.decode_window`). The per-window detections (score, quality, pieces) are kept in
   raw.pkl, so thresholds can be re-tuned without the GPU.
3. Per class threshold: stitch windows, cap 300 curves per well (highest score x length first), official
   `metric.score_per_well` -> set means; best threshold by the tune wells, holdout reported for every threshold.
4. Per-window breakdown (rogii.evaluate) at the best threshold, by truth curves per window.

Writes --out/{summary.json, thresholds.csv, perwell.csv, buckets.csv, raw.pkl, curves.pkl}.

    python scripts/eval_qcurve.py --ckpt runs/q_pilot/ema_2000.pt --data .../data --metric-dir .../test --out runs/q_pilot/eval
"""
import argparse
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
from rogii import data as D, evaluate as E  # noqa: E402
from rogii.qcurve import decode as QD, targets as QT  # noqa: E402

BUCKETS = ([0, 1, 3, 8, 16, 999], ["1", "2-3", "4-8", "9-16", "17+"])
MAX_CURVES = 300


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="train_qcurve checkpoint (ema_*.pt or last.pt; EMA weights used)")
    ap.add_argument("--data", required=True, help="root with eval_wells.json, train_curves_b12.csv, train_images_b12/")
    ap.add_argument("--metric-dir", required=True, help="folder with the official metric.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-p", default="0.05,0.1,0.2,0.3,0.4,0.5,0.6", help="class thresholds to score")
    ap.add_argument("--batch", type=int, default=4, help="windows per forward pass")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="wells per set (0 = all), for tests")
    ap.add_argument("--max-windows", type=int, default=0, help="windows per well (0 = all), for CPU tests")
    ap.add_argument("--raw-weights", action="store_true", help="use the raw (not EMA) weights")
    ap.add_argument("--decode", default="{}", help="JSON kwargs for decode.rows_to_curves (wide, max_gap, ...)")
    return ap.parse_args()


def decode_task(args):
    """CPU worker: one window's selected masks -> [(score, quality, pieces in well coordinates)]."""
    masks, probs, qual, y_top, row0, row1, kw = args
    t0 = time.time()
    try:
        out = []
        for q in range(len(probs)):
            for _, pieces in QD.decode_window(masks[q:q + 1].astype(np.float32), probs[q:q + 1], y_top, keep_p=0.0,
                                              row0=row0, row1=row1, **kw):
                out.append((float(probs[q]), float(qual[q]), pieces))
        return out, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return [], time.time() - t0, repr(ex)[:300]


def well_curves(windows, keep_p, W):
    """Per-window detections -> stitched curves (lists of integer pieces) above `keep_p`, at most MAX_CURVES."""
    wins = [[(s, pieces) for s, _, pieces in win if s >= keep_p] for win in windows]
    cur = QD.stitch(wins)
    cur.sort(key=lambda c: -c[0] * sum(len(p) for p in c[1]))
    out = []
    for _, pieces in cur[:MAX_CURVES]:
        ps = [np.column_stack([np.clip(np.rint(p[:, 0]), 0, W - 1), np.rint(p[:, 1])]).astype(int)
              for p in pieces if len(p)]
        if ps:
            out.append(ps)
    return out


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    os.environ["ROGII_INPUT"] = a.data
    ev = json.load(open(os.path.join(a.data, "eval_wells.json")))
    tune, hold = ev["tune"][:a.limit or None], ev["hold"][:a.limit or None]
    sets = {"tune": tune, "hold": hold}
    wells = tune + hold
    thresholds = sorted(float(v) for v in a.keep_p.split(","))
    kw = json.loads(a.decode)
    nproc = a.procs or len(os.sched_getaffinity(0))
    sys.path.insert(0, a.metric_dir)
    import metric  # noqa: F401
    pool = mp.get_context("fork").Pool(max(nproc - 2, 1), maxtasksperchild=64)

    import torch
    from rogii.qcurve import model as QM
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    state = ck["model"] if a.raw_weights or "ema" not in ck else ck["ema"]
    net = QM.build(ck["cfg"], pretrained=False)
    net.load_state_dict(state)
    net = net.to(dev).eval().to(memory_format=torch.channels_last)
    info = {"step": ck.get("step"), "cfg": ck.get("cfg"), "weights": "raw" if a.raw_weights else "ema"}
    del ck, state
    print(f"model {a.ckpt} {info} on {dev} | wells tune {len(tune)} hold {len(hold)} | thresholds {thresholds} | "
          f"cpus {nproc}", flush=True)

    loader = ThreadPoolExecutor(2)
    futs = {w: loader.submit(D.load_image, D.train_image_path(w, "b12")) for w in wells[:2]}
    t0 = time.time()
    raw, sizes, gpu_s, errors, pend = {}, {}, [], {}, []
    for k, w in enumerate(wells):
        img = futs.pop(w).result()
        if k + 2 < len(wells):
            futs[wells[k + 2]] = loader.submit(D.load_image, D.train_image_path(wells[k + 2], "b12"))
        H, W = img.shape[:2]
        sizes[w] = (H, W)
        Wp = QT.pad32(W)
        wins = QD.window_rows(H)[:a.max_windows or None]
        t1 = time.time()
        tasks = []
        for b0 in range(0, len(wins), a.batch):
            chunk = wins[b0:b0 + a.batch]
            h = chunk[0][1]
            x = np.full((len(chunk), h, Wp, 3), 255, np.uint8)
            for j, (y_top, _, _, _) in enumerate(chunk):
                s0, s1 = max(y_top, 0), min(y_top + h, H)
                x[j, s0 - y_top:s1 - y_top, :W] = img[s0:s1]
            xt = torch.from_numpy(x).permute(0, 3, 1, 2).to(dev).contiguous(memory_format=torch.channels_last)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(xt, all_layers=False)
            probs = torch.sigmoid(out["logits"].float()).cpu().numpy()
            qual = torch.sigmoid(out["qual"].float()).cpu().numpy()
            for j, (y_top, _, row0, row1) in enumerate(chunk):
                sel = np.nonzero(probs[j] >= thresholds[0])[0]
                m = out["masks"][j, torch.from_numpy(sel).to(dev)].to(torch.float16).cpu().numpy() if len(sel) \
                    else np.zeros((0, 1, 1), np.float16)
                tasks.append(pool.apply_async(decode_task, ((m, probs[j, sel], qual[j, sel], y_top, row0, row1, kw),)))
            del out, xt
        gpu_s.append(time.time() - t1)
        pend.append((w, tasks))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(wells)} wells, {time.time() - t0:.0f} s (GPU median {np.median(gpu_s):.1f} s / well)",
                  flush=True)
    cpu_s = []
    for w, tasks in pend:
        raw[w] = []
        for t in tasks:
            dets, sec, err = t.get()
            cpu_s.append(sec)
            if err:
                errors[w] = err
            raw[w].append(dets)
    pool.close()
    print(f"inference + decode: {time.time() - t0:.0f} s; GPU median {np.median(gpu_s):.1f} s / well, decode median "
          f"{np.median(cpu_s):.2f} s / window; errors {len(errors)} {list(errors.items())[:3]}", flush=True)
    pickle.dump({"raw": raw, "sizes": sizes, "info": info, "tune": tune, "hold": hold},
                open(os.path.join(a.out, "raw.pkl"), "wb"))
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    b12 = D.load_curves_csv("b12").set_index("id")
    sol_all = b12.loc[wells, ["curves", "zone"]].reset_index()

    def set_scores(pw):
        return {s_: float(np.mean([pw[w] for w in ids if pw.get(w) is not None])) for s_, ids in sets.items()}

    rows, PW, CUR = [], {}, {}
    for t in thresholds:
        CUR[t] = {w: well_curves(raw[w], t, sizes[w][1]) for w in wells}
        sub = pd.DataFrame({"id": wells, "curves": [D.curves_to_json(CUR[t][w]) for w in wells]})
        PW[t] = metric.score_per_well(sol_all, sub, "id")
        n = [len(CUR[t][w]) for w in wells]
        rows.append({"keep_p": t, **set_scores(PW[t]), "curves_per_well": float(np.mean(n)),
                     "wells_at_cap": int(sum(v >= MAX_CURVES for v in n))})
        print(f"  keep_p {t:.2f}: tune {rows[-1]['tune']:.4f} hold {rows[-1]['hold']:.4f} | curves / well "
              f"{rows[-1]['curves_per_well']:.1f}, at cap {rows[-1]['wells_at_cap']}", flush=True)
    th = pd.DataFrame(rows)
    th.to_csv(os.path.join(a.out, "thresholds.csv"), index=False)
    best = float(th.at[int(th["tune"].idxmax()), "keep_p"])
    scores = set_scores(PW[best])
    print(f"best threshold on the tune wells: {best} -> tune {scores['tune']:.4f} hold {scores['hold']:.4f} "
          f"(net2 v2 standalone select: 0.8192 / 0.7457)", flush=True)

    sub = pd.DataFrame({"id": wells, "curves": [D.curves_to_json(CUR[best][w]) for w in wells]})
    win = E.breakdown(sol_all, sub, procs=nproc)
    win = win[win["has_gt"]].copy()
    win["set"] = np.where(win["id"].isin(set(tune)), "tune", "hold")
    win["bucket"] = pd.cut(win["n_gt"], BUCKETS[0], labels=BUCKETS[1]).astype(str)
    by = win.groupby(["set", "bucket"], observed=True).agg(
        windows=("score", "size"), score=("score", "mean"), tp=("tp", "sum"), fn=("fn", "sum"), fp=("fp", "sum"),
        split=("split", "sum"), merge=("merge", "sum")).reset_index()
    by.to_csv(os.path.join(a.out, "buckets.csv"), index=False)
    print(by.round(4).to_string(index=False), flush=True)
    per = pd.DataFrame({"id": wells, "set": ["tune" if w in set(tune) else "hold" for w in wells],
                        **{f"p{t:g}": [PW[t].get(w) for w in wells] for t in thresholds}})
    per.to_csv(os.path.join(a.out, "perwell.csv"), index=False)
    pickle.dump({"best": best, "curves": CUR[best]}, open(os.path.join(a.out, "curves.pkl"), "wb"))
    json.dump({"ckpt": a.ckpt, "model": info, "best_keep_p": best, "scores": scores, "thresholds": rows,
               "decode": kw, "gpu_s_per_well": float(np.median(gpu_s)), "errors": errors,
               "minutes": (time.time() - t0) / 60}, open(os.path.join(a.out, "summary.json"), "w"), indent=1,
              default=str)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
