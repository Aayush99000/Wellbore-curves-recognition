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
from rogii import net2 as N2  # noqa: E402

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


def step_pick(a):
    rng = np.random.default_rng(a.seed)
    rows = []
    for b in BATCHES:
        z = pd.read_csv(os.path.join(a.root, f"train_curves_{b}.csv"), usecols=["id", "zone"], dtype={"id": str})
        z = z[z["zone"].map(lambda s: len(json.loads(s)) > 0)]
        sel = rng.permutation(len(z))[:a.wells_per_batch + a.val_per_batch]
        for j, k in enumerate(sel):
            rows.append({"id": z["id"].iloc[k], "batch": b, "split": "val" if j < a.val_per_batch else "train"})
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
        img_p = os.path.join(root, f"train_images_{batch}/{wid}.tif")
        msk_p = os.path.join(root, f"train_masks_{batch}/{wid}.png")
        if not (os.path.exists(img_p) and os.path.exists(msk_p)):
            return wid, batch, None, "missing files"
        return wid, batch, N2.well_crops(img_p, msk_p, kw["zone"], seed=kw["seed"], h=kw["h"], w=kw["w"]), None
    except Exception as ex:  # noqa: BLE001
        return wid, batch, None, repr(ex)[:300]


def step_crops(a):
    w = pd.read_csv(os.path.join(a.root, "wells.csv"), dtype={"id": str})
    zones = {}
    for b in sorted(set(w["batch"])):
        z = pd.read_csv(os.path.join(a.root, f"train_curves_{b}.csv"), usecols=["id", "zone"], dtype={"id": str})
        zones.update(dict(zip(z["id"], z["zone"])))
    out = os.path.join(a.root, "crops")
    os.makedirs(out, exist_ok=True)
    index_p = os.path.join(out, "index.csv")
    done = set(pd.read_csv(index_p, dtype={"id": str})["id"]) if os.path.exists(index_p) else set()
    jobs = [(i, b, a.root, {"zone": zones[i], "seed": a.seed + k, "h": a.crop_h, "w": a.crop_w})
            for k, (i, b) in enumerate(zip(w["id"], w["batch"])) if i not in done]
    print(f"  wells {len(w)}, already cut {len(done)}, to cut {len(jobs)}", flush=True)
    writer = N2.ShardWriter(out, prefix=f"s{int(time.time())}", index_path=index_p)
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
    a = ap.parse_args()
    os.makedirs(a.root, exist_ok=True)
    for s in a.steps.split(","):
        t0 = time.time()
        print(f"== {s}", flush=True)
        globals()[f"step_{s}"](a)
        print(f"== {s} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
