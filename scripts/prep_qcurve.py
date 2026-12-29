"""Training data of the query model (rogii.qcurve) on the HPC, resumable.

Steps:
  wells   one row per train well with a zone: id, batch, split (train / val; batch 12 = "eval", never trained on),
          height and width (from the TIFF header), zone JSON -> {root}/qcurve/wells.csv
  polys   every well's polylines (net2.polys_write format) -> {root}/qcurve/polys.f32 / .npz
  strips  full-width strips of --strip-h rows (the trainer takes a random --crop-h window of each) cut from the scans
          into binary shards (net2.ShardWriter; part "img" = RGB PNG), centred on zone rows; half of them on the rows
          with the most curves. Index: {root}/qcurve/strips/index.csv (id, batch, split, y0, h, w, shard, offsets)

    python scripts/prep_qcurve.py --root /scratch/katoch.aa/rogii_m/data --steps wells,polys,strips --procs 16
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import data as D, net2 as N2  # noqa: E402

BATCHES = [f"b{i:02d}" for i in range(1, 13)]


def curves_csv(root, b, cols):
    return pd.read_csv(os.path.join(root, f"train_curves_{b}.csv"), dtype={"id": str}, usecols=cols)


def step_wells(a):
    out = os.path.join(a.qdir, "wells.csv")
    rng = np.random.default_rng(a.seed)
    rows = []
    for b in BATCHES:
        z = curves_csv(a.root, b, ["id", "zone"])
        z = z[z["zone"].map(lambda s: len(json.loads(s)) > 0)]
        n_val = 0 if b == "b12" else a.val_per_batch
        val = set(z["id"].iloc[rng.permutation(len(z))[:n_val]])
        miss = 0
        for wid, zone in zip(z["id"], z["zone"]):
            p = os.path.join(a.root, f"train_images_{b}/{wid}.tif")
            if not os.path.exists(p):
                miss += 1
                continue
            w, h = D.image_size(p)
            split = "eval" if b == "b12" else ("val" if wid in val else "train")
            rows.append({"id": wid, "batch": b, "split": split, "H": h, "W": w, "zone": zone})
        print(f"  {b}: {len(z)} wells with a zone, missing scans {miss}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"  {len(df)} wells: {df['split'].value_counts().to_dict()}; width median {df['W'].median():.0f} "
          f"max {df['W'].max()}", flush=True)


def step_polys(a):
    prefix = os.path.join(a.qdir, "polys")

    def items():
        for b in BATCHES:
            z = curves_csv(a.root, b, ["id", "curves"])
            for wid, c in zip(z["id"], z["curves"]):
                yield N2.polys_rows(wid, c)
            print(f"  {b} polylines read", flush=True)

    n, v = N2.polys_write(items(), prefix)
    print(f"  polys: {n} wells, {v} vertices", flush=True)


def strip_origins(H, rects, curves, n, strip_h, rng, crowd_share=0.5):
    """n strip tops: centres uniform over zone rows, `crowd_share` of them weighted by the number of curves per
    64-row bin."""
    zr = np.zeros(H, bool)
    for x0, y0, x1, y1 in rects:
        zr[max(int(y0), 0):min(int(y1) + 1, H)] = True
    rows = np.nonzero(zr)[0]
    if len(rows) == 0:
        return []
    nb = (H + 63) // 64
    cnt = np.zeros(nb)
    for pieces in curves:
        bins = set()
        for p in pieces:
            if len(p):
                bins.update(range(int(max(p[:, 1].min(), 0)) // 64, min(int(p[:, 1].max()) // 64 + 1, nb)))
        cnt[list(bins)] += 1
    w = cnt[rows // 64] ** 2
    n_c = int(round(n * crowd_share)) if w.sum() > 0 else 0
    cen = list(rng.choice(rows, n - n_c))
    if n_c:
        cen += list(rng.choice(rows, n_c, p=w / w.sum()))
    tops = [int(np.clip(c - strip_h // 2 + rng.integers(-strip_h // 4, strip_h // 4 + 1), 0, max(H - strip_h, 0)))
            for c in cen]
    return sorted(tops)


def _strip_job(args):
    wid, batch, H, W, zone, curves, root, kw, seed = args
    try:
        rng = np.random.default_rng(seed)
        rects = D.parse_zone(zone)
        zone_rows = sum(max(0.0, min(y1, H) - max(y0, 0)) for _, y0, _, y1 in rects)
        n = int(np.clip(round(zone_rows / kw["rows_per_strip"]), kw["n_min"], kw["n_max"]))
        tops = strip_origins(H, rects, curves, n, kw["strip_h"], rng)
        if not tops:
            return wid, batch, None, "no zone rows"
        img = D.load_image(os.path.join(root, f"train_images_{batch}/{wid}.tif"))
        out = []
        for y0 in tops:
            s = img[y0:y0 + kw["strip_h"]]
            out.append(({"y0": y0, "h": int(s.shape[0]), "w": int(s.shape[1])}, {"img": N2._png(s, kw["level"])}))
        return wid, batch, out, None
    except Exception as ex:  # noqa: BLE001
        return wid, batch, None, repr(ex)[:300]


def step_strips(a):
    wells = pd.read_csv(os.path.join(a.qdir, "wells.csv"), dtype={"id": str})
    wells = wells[wells["split"] != "eval"].reset_index(drop=True)
    out = os.path.join(a.qdir, "strips")
    os.makedirs(out, exist_ok=True)
    index_p = os.path.join(out, "index.csv")
    done = set(pd.read_csv(index_p, dtype={"id": str})["id"]) if os.path.exists(index_p) else set()
    todo = wells[~wells["id"].isin(done)]
    polys = N2.Polys(os.path.join(a.qdir, "polys"))
    kw = {"strip_h": a.strip_h, "rows_per_strip": a.rows_per_strip, "n_min": a.n_min, "n_max": a.n_max,
          "level": a.png_level}
    seeds = {w: a.seed * 100003 + k for k, w in enumerate(wells["id"])}
    print(f"  wells {len(wells)}, already cut {len(done)}, to cut {len(todo)}", flush=True)

    def jobs():
        for r in todo.itertuples():
            yield (r.id, r.batch, r.H, r.W, r.zone, polys.curves(r.id), a.root, kw, seeds[r.id])

    writer = N2.ShardWriter(out, prefix=f"q{int(time.time())}", index_path=index_p, shard_bytes=a.shard_bytes)
    split = dict(zip(wells["id"], wells["split"]))
    t0, errs = time.time(), []
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=16) as pool:
        for k, (wid, batch, strips, err) in enumerate(pool.imap_unordered(_strip_job, jobs(), chunksize=1)):
            if err:
                errs.append((wid, err))
                continue
            for meta, files in strips:
                writer.add(files, {**meta, "id": wid, "batch": batch, "split": split[wid]})
            writer.flush_index()
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(todo)} wells, {writer.n} strips, {writer.bytes / 1e9:.2f} GB, "
                      f"{time.time() - t0:.0f} s", flush=True)
            if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
                print(f"  time limit after {k + 1} wells", flush=True)
                pool.terminate()
                break
    writer.close()
    print(f"  strips done: {writer.n} new, {writer.bytes / 1e9:.2f} GB, errors {len(errs)} {errs[:3]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with train_curves_bXX.csv and train_images_bXX/")
    ap.add_argument("--qdir", help="output folder (default {root}/qcurve)")
    ap.add_argument("--steps", default="wells,polys,strips")
    ap.add_argument("--val-per-batch", type=int, default=8)
    ap.add_argument("--strip-h", type=int, default=1152)
    ap.add_argument("--rows-per-strip", type=float, default=3000.0, help="zone rows per strip")
    ap.add_argument("--n-min", type=int, default=4)
    ap.add_argument("--n-max", type=int, default=24)
    ap.add_argument("--png-level", type=int, default=3)
    ap.add_argument("--shard-bytes", type=int, default=2 << 30)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.qdir = a.qdir or os.path.join(a.root, "qcurve")
    os.makedirs(a.qdir, exist_ok=True)
    for s in a.steps.split(","):
        t = time.time()
        print(f"== {s}", flush=True)
        {"wells": step_wells, "polys": step_polys, "strips": step_strips}[s](a)
        print(f"== {s} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
