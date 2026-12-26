"""Data for the net2 model (rogii.net2) on a machine without the competition files (HPC), resumable.

Steps (each skips work already done, so a job can be resubmitted):
  names     the member names `scripts/kaggle_zip.py` should fetch (fast: one Kaggle API call for all files)
  csv       train_curves_b01..b12.csv from asimandia/rogii-wellbore-train (Kaggle CLI)
  pick      --wells-per-batch training wells of b01-b11 (seeded) + a few crop-validation wells; batch 12 is never
            picked (it is the evaluation set). Writes wells.csv
  eval      the 68 tuning / 40 holdout batch-12 wells of notebook 22 (from its emb_curves_22.pkl, --k22) and the
            public checkpoint's curves on them (THR 128: raw and ranked 0.4) -> eval_wells.json, base22.pkl
  download  the same files with one `kaggle datasets download -f` per file (slow: the API rate limit allows ~20 files
            a minute)
  crops     crops of --crop-h x --crop-w native pixels per training well into binary shards (net2.ShardWriter):
            scan (PNG), instance ids (PNG: official mask ids in the zone, 255 = ink shared by two curves) and the
            zone (PNG); more crops for wells with more curves, half of the ink-centred crops in crowded windows

    python scripts/prep_net2.py --root /scratch/.../rogii_m/data --steps csv,pick,eval,download,crops

Kaggle (v2): `--kaggle` reads the curves CSVs, scans and masks of the attached dataset (rogii.data.find under
/kaggle/input) instead of --root; `--part k/n` cuts only every n-th well (from k) of wells.csv, so n notebooks cut the
crops in parallel; `--center` stores the annotated polylines with each crop (DeepFlux targets, net2 --flux).

    python scripts/prep_net2.py --kaggle --root /kaggle/working --steps pick,crops --wells-per-batch 230 --center
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import data as D, net2 as N2  # noqa: E402

DATASET = "asimandia/rogii-wellbore-train"
BATCHES = [f"b{i:02d}" for i in range(1, 12)]


def kaggle(args, tries=4):
    kag = os.environ.get("KAGGLE_BIN", "kaggle")
    err = ""
    for t in range(tries):
        r = subprocess.run([kag, *args], capture_output=True, text=True)
        if r.returncode == 0:
            return True, r.stdout
        err = (r.stderr or r.stdout)[-300:]
        time.sleep(5 * (t + 1))
    return False, err


def fetch(rel, dest_dir):
    """One dataset file (`train_images_b01/x.tif`) into dest_dir/rel; unzips when Kaggle serves a zip."""
    dest = os.path.join(dest_dir, rel)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return rel, True, "cached"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = os.path.join(dest_dir, ".dl", str(os.getpid()), rel.replace("/", "__"))
    os.makedirs(tmp, exist_ok=True)
    ok, msg = kaggle(["datasets", "download", DATASET, "-f", rel, "-p", tmp, "-q"])
    if ok:
        got = [os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs]
        base = os.path.basename(rel)
        hit = [g for g in got if os.path.basename(g) == base]
        zips = [g for g in got if g.endswith(".zip")]
        if not hit and zips:
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(tmp)
            got = [os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs]
            hit = [g for g in got if os.path.basename(g) == base]
        if hit:
            os.replace(hit[0], dest)
        else:
            ok, msg = False, f"downloaded but not found: {got[:3]}"
    shutil.rmtree(tmp, ignore_errors=True)
    return rel, ok, msg


def step_csv(a):
    rels = [f"train_curves_{b}.csv" for b in BATCHES + ["b12"]]
    with ThreadPoolExecutor(4) as ex:
        for rel, ok, msg in ex.map(lambda r: fetch(r, a.root), rels):
            print(f"  {rel}: {'ok' if ok else 'FAILED'} {msg if not ok else ''}", flush=True)


def curves_csv(a, b, **kw):
    path = D.find(f"train_curves_{b}.csv") if a.kaggle else os.path.join(a.root, f"train_curves_{b}.csv")
    return pd.read_csv(path, dtype={"id": str}, **kw)


def step_pick(a):
    rng = np.random.default_rng(a.seed)
    rows = []
    for b in BATCHES:
        z = curves_csv(a, b, usecols=["id", "zone"])
        z = z[z["zone"].map(lambda s: len(json.loads(s)) > 0)]
        sel = rng.permutation(len(z))[:a.wells_per_batch + a.val_per_batch]
        for j, k in enumerate(sel):
            rows.append({"id": z["id"].iloc[k], "batch": b, "split": "val" if j < a.val_per_batch else "train"})
        print(f"  {b}: {len(z)} wells with a zone, picked {len(sel)}", flush=True)
    w = pd.DataFrame(rows)
    w.to_csv(os.path.join(a.root, "wells.csv"), index=False)
    print(f"  picked {len(w)} wells: {w['split'].value_counts().to_dict()}", flush=True)


def step_eval(a):
    out = os.path.join(a.root, "eval_wells.json")
    if os.path.exists(out) and os.path.exists(os.path.join(a.root, "base22.pkl")):
        print("  eval lists exist", flush=True)
        return
    d = pickle.load(open(a.k22, "rb"))
    tune, hold = list(d["tune"]), list(d["hold"])
    base = {w: {k: d["EMB"][w].get(k, "[]") for k in [(128, None), (128, 0.4)]} for w in tune + hold}
    pickle.dump(base, open(os.path.join(a.root, "base22.pkl"), "wb"))
    json.dump({"tune": tune, "hold": hold}, open(out, "w"))
    print(f"  tune {len(tune)} hold {len(hold)}; thrs {d.get('thrs')} sts {d.get('sts')}", flush=True)


def step_names(a):
    """Member names to fetch (scans + masks of the picked wells, scans of the evaluation wells) -> fetch_names.txt,
    for scripts/kaggle_zip.py (one API call; `download` makes one rate-limited call per file)."""
    w = pd.read_csv(os.path.join(a.root, "wells.csv"), dtype={"id": str})
    ev = json.load(open(os.path.join(a.root, "eval_wells.json")))
    rels = [f"train_images_b12/{i}.tif" for i in ev["tune"] + ev["hold"]]
    for i, b in zip(w["id"], w["batch"]):
        rels += [f"train_images_{b}/{i}.tif", f"train_masks_{b}/{i}.png"]
    with open(os.path.join(a.root, "fetch_names.txt"), "w") as f:
        f.write("\n".join(rels) + "\n")
    print(f"  {len(rels)} names", flush=True)


def step_download(a):
    w = pd.read_csv(os.path.join(a.root, "wells.csv"), dtype={"id": str})
    ev = json.load(open(os.path.join(a.root, "eval_wells.json")))
    rels = [f"train_images_b12/{i}.tif" for i in ev["tune"] + ev["hold"]]
    for i, b in zip(w["id"], w["batch"]):
        rels += [f"train_images_{b}/{i}.tif", f"train_masks_{b}/{i}.png"]
    todo = [r for r in rels if not os.path.exists(os.path.join(a.root, r))]
    print(f"  files {len(rels)}, to download {len(todo)}", flush=True)
    t0, n, bad = time.time(), 0, []
    with ThreadPoolExecutor(a.threads) as ex:
        for rel, ok, msg in ex.map(lambda r: fetch(r, a.root), todo):
            n += 1
            if not ok:
                bad.append((rel, msg))
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} {time.time() - t0:.0f} s, failed {len(bad)}", flush=True)
    print(f"  done {n} in {time.time() - t0:.0f} s; failed {len(bad)} {bad[:3]}", flush=True)


def _crops_job(args):
    wid, batch, root, kw = args
    try:
        if root is None:                                   # Kaggle: the attached dataset
            img_p, msk_p = D.train_image_path(wid, batch), D.train_mask_path(wid, batch)
        else:
            img_p = os.path.join(root, f"train_images_{batch}/{wid}.tif")
            msk_p = os.path.join(root, f"train_masks_{batch}/{wid}.png")
        if not (os.path.exists(img_p) and os.path.exists(msk_p)):
            return wid, batch, None, "missing files"
        return wid, batch, N2.well_crops(img_p, msk_p, kw["zone"], seed=kw["seed"], h=kw["h"], w=kw["w"],
                                         n_min=kw["n_min"], n_max=kw["n_max"], per_curve=kw["per_curve"],
                                         curves=kw.get("curves")), None
    except Exception as ex:  # noqa: BLE001
        return wid, batch, None, repr(ex)[:300]


def step_crops(a):
    w = pd.read_csv(os.path.join(a.root, "wells.csv"), dtype={"id": str})
    if a.part:
        k, n = map(int, a.part.split("/"))
        w = w.iloc[k::n].reset_index(drop=True)
    zones, curves = {}, {}
    keep = set(w["id"])
    for b in sorted(set(w["batch"])):
        z = curves_csv(a, b, usecols=["id", "zone", "curves"] if a.center else ["id", "zone"])
        z = z[z["id"].isin(keep)]
        zones.update(dict(zip(z["id"], z["zone"])))
        if a.center:
            curves.update(dict(zip(z["id"], z["curves"])))
    out = a.crops_out or os.path.join(a.root, "crops")
    os.makedirs(out, exist_ok=True)
    index_p = os.path.join(out, "index.csv")
    done = set(pd.read_csv(index_p, dtype={"id": str})["id"]) if os.path.exists(index_p) else set()
    seeds = {i: a.seed + k for k, i in enumerate(pd.read_csv(os.path.join(a.root, "wells.csv"), dtype={"id": str})["id"])}
    jobs = [(i, b, None if a.kaggle else a.root,
             {"zone": zones[i], "seed": seeds[i], "h": a.crop_h, "w": a.crop_w, "n_min": a.n_min, "n_max": a.n_max,
              "per_curve": a.per_curve, "curves": curves.get(i)})
            for i, b in zip(w["id"], w["batch"]) if i not in done]
    print(f"  wells {len(w)}, already cut {len(done)}, to cut {len(jobs)}", flush=True)
    writer = N2.ShardWriter(out, prefix=f"s{int(time.time())}", index_path=index_p, shard_bytes=a.shard_bytes)
    t0, errs = time.time(), []
    split = dict(zip(w["id"], w["split"]))
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=8) as pool:
        for k, (wid, batch, crops, err) in enumerate(pool.imap_unordered(_crops_job, jobs, chunksize=1)):
            if err:
                errs.append((wid, err))
                continue
            for meta, files in crops:
                writer.add(files, {**meta, "id": wid, "batch": batch, "split": split[wid]})
            writer.flush_index()
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(jobs)} wells, {writer.n} crops, {writer.bytes / 1e9:.2f} GB, "
                      f"{time.time() - t0:.0f} s", flush=True)
            if a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes:
                print(f"  time limit after {k + 1} wells", flush=True)
                pool.terminate()
                break
    writer.close()
    print(f"  crops done: {writer.n} new crops, {writer.bytes / 1e9:.2f} GB, errors {len(errs)} {errs[:3]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--steps", default="csv,pick,eval,download,crops")
    ap.add_argument("--k22", default="/scratch/katoch.aa/rogii24/k22/emb_curves_22.pkl")
    ap.add_argument("--wells-per-batch", type=int, default=91)
    ap.add_argument("--val-per-batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--crop-h", type=int, default=1536)
    ap.add_argument("--crop-w", type=int, default=1024)
    ap.add_argument("--n-min", type=int, default=12)
    ap.add_argument("--n-max", type=int, default=48)
    ap.add_argument("--per-curve", type=float, default=1.5)
    ap.add_argument("--kaggle", action="store_true", help="read the competition files from the attached dataset")
    ap.add_argument("--part", default="", help="k/n: cut only wells k, k+n, k+2n, ... of wells.csv")
    ap.add_argument("--center", action="store_true", help="store the annotated polylines (DeepFlux targets)")
    ap.add_argument("--crops-out", default="", help="crops folder (default --root/crops)")
    ap.add_argument("--shard-bytes", type=int, default=2 << 30)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cutting after this many minutes")
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    for s in a.steps.split(","):
        t0 = time.time()
        print(f"== {s}", flush=True)
        globals()[f"step_{s}"](a)
        print(f"== {s} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
