"""Two decoder fixes from the 1st-place write-up, tested on finished batch-12 curves (notebook 31).

1. Jump cut. A curve is cut wherever it moves more than J px sideways per row between two vertices
   (|dx| / max(|dy|, 1) > J). The metric resamples every piece at 1 px, so a jump's connecting segment adds
   points that sit off the ink and lower the pair's precision.
   - mode "piece": the parts stay one curve with a gap (null) between them;
   - mode "curve": the parts become separate curves.
2. Registration shift. Every point is moved by (dx, dy) px (sub-pixel, written as floats).

Input: a pickle {"tune": [...], "hold": [...], <key>: {well: JSON}} (the sections pickle of notebook 27 / m11:
key "best"). Scores: our metric copy (rogii.evaluate, within ~1e-4 of metric.py) for the whole grid, the official
metric.py for the baseline and the best variant of each family. Writes <out>/scores.csv, jumps.json, summary.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from rogii import data as D, evaluate as E, submit as S  # noqa: E402

G = {}
JUMPS = (16, 32, 64, 128, 256)


def speeds(p):
    """Sideways px per row of every step of one piece (k, 2) of x, y."""
    d = np.diff(np.asarray(p, float).reshape(-1, 2), axis=0)
    return np.abs(d[:, 0]) / np.maximum(np.abs(d[:, 1]), 1.0)


def cut_jumps(curves, J, mode="piece"):
    """Curves (lists of (k, 2) pieces) cut at steps faster than J px per row; parts of < 2 points are dropped."""
    out = []
    for pieces in curves:
        cur = []
        for p in pieces:
            p = np.asarray(p, float).reshape(-1, 2)
            if len(p) < 2:
                continue
            segs = np.split(p, np.flatnonzero(speeds(p) > J) + 1)
            cur.append(segs[0])
            for s in segs[1:]:
                if mode == "curve":
                    out.append(cur)
                    cur = [s]
                else:
                    cur.append(s)
        out.append(cur)
    out = [[s for s in c if len(s) >= 2] for c in out]
    return [c for c in out if c]


def shift(curves, dx, dy):
    return [[np.maximum(np.asarray(p, float) + (dx, dy), 0.0) for p in c] for c in curves]


def jump_stats(curves):
    """Steps, pieces with a step faster than J px per row, and the dy of those steps, for each J."""
    sp, dys = [], []
    for c in curves:
        for p in c:
            p = np.asarray(p, float).reshape(-1, 2)
            if len(p) >= 2:
                sp.append(speeds(p))
                dys.append(np.abs(np.diff(p[:, 1])))
    sp = np.concatenate(sp) if sp else np.zeros(0)
    dys = np.concatenate(dys) if dys else np.zeros(0)
    out = {"steps": int(len(sp)), "median_dy": float(np.median(dys)) if len(dys) else None}
    for J in JUMPS:
        m = sp > J
        out[f"jumps_{J}"] = int(m.sum())
        out[f"median_dy_{J}"] = float(np.median(dys[m])) if m.any() else None
    return out


def variants(spec):
    """[(name, family, fn)]: every variant of the grid, a function curves -> JSON."""
    base = lambda c: S.to_json(c)  # noqa: E731
    v = [("baseline (re-serialised)", "baseline", base)]
    for J in spec["jumps"]:
        for mode in spec["modes"]:
            v.append((f"jump cut {mode} J {J}", f"jump {mode}", lambda c, J=J, m=mode: S.to_json(cut_jumps(c, J, m))))
    for dx, dy in spec["shifts"]:
        v.append((f"shift dx {dx:+g} dy {dy:+g}", "shift",
                  lambda c, dx=dx, dy=dy: D.curves_to_json(shift(S.sanitize_curves(c), dx, dy), as_int=False)))
    return v


def well_job(w):
    curves = D.parse_curves(G["js"][w])
    out = {name: fn(curves) for name, _, fn in G["variants"]}
    return w, out, jump_stats(curves), jump_stats(D.parse_curves(G["truth"][w]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True, help="pickle with tune / hold well lists and {well: JSON} under --key")
    ap.add_argument("--key", default="best")
    ap.add_argument("--data", required=True, help="dir with train_curves_b12.csv")
    ap.add_argument("--metric-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jumps", default="32,64,128,256")
    ap.add_argument("--modes", default="piece,curve")
    ap.add_argument("--shifts", default="-1:0,-0.5:0,0.5:0,1:0,0:-1,0:-0.5,0:0.5,0:1,-0.5:0.5,0.5:-0.5")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.metric_dir)
    import metric

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    d = pickle.load(open(a.curves, "rb"))
    TUNE, HOLD = list(d["tune"]), list(d["hold"])
    if a.limit:
        TUNE, HOLD = TUNE[:a.limit], HOLD[:a.limit]
    SETS = {"tune": TUNE, "hold": HOLD}
    wells = TUNE + HOLD
    js0 = {w: d[a.key][w] for w in wells}
    del d
    b12 = pd.read_csv(os.path.join(a.data, "train_curves_b12.csv")).set_index("id")
    spec = {"jumps": [float(v) for v in a.jumps.split(",") if v],
            "modes": [m for m in a.modes.split(",") if m],
            "shifts": [tuple(float(x) for x in s.split(":")) for s in a.shifts.split(",") if s]}
    V = variants(spec)
    G.update(js=js0, truth=b12["curves"].to_dict(), variants=V)
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=8) as pool:
        R = pool.map(well_job, wells, chunksize=1)
    out = {w: o for w, o, _, _ in R}
    print(f"{len(V)} variants of {len(wells)} wells in {time.time() - t0:.0f} s", flush=True)

    # how often predictions and truth jump sideways
    jst = {}
    for who, k in (("pred", 2), ("truth", 3)):
        rows = pd.DataFrame([r[k] for r in R])
        jst[who] = {c: float(rows[c].sum()) for c in rows if c.startswith("jumps_") or c == "steps"}
        jst[who]["wells_with_jump_64"] = int((rows.get("jumps_64", 0) > 0).sum())
        jst[who]["median_dy_at_jump_64"] = float(rows["median_dy_64"].dropna().median()) if "median_dy_64" in rows \
            and rows["median_dy_64"].notna().any() else None
    json.dump(jst, open(os.path.join(a.out, "jumps.json"), "w"), indent=1)
    for who in ("pred", "truth"):
        s = jst[who]
        print(f"{who}: {s['steps']:.0f} vertex steps; faster than J px per row: " +
              ", ".join(f"J {J}: {s.get(f'jumps_{J}', 0):.0f}" for J in JUMPS) +
              f" | wells with a > 64 jump {s['wells_with_jump_64']} of {len(wells)}, median dy there "
              f"{s['median_dy_at_jump_64']}", flush=True)

    sol = b12.loc[wells, ["curves", "zone"]].reset_index()
    rows = []
    t1 = time.time()
    verbatim = pd.DataFrame({"id": wells, "curves": [js0[w] for w in wells]})
    for name, fam, _ in [("baseline (as given)", "baseline", None)] + V:
        sub = verbatim if fam == "baseline" and name.endswith("given)") else \
            pd.DataFrame({"id": wells, "curves": [out[w][name] for w in wells]})
        win = E.breakdown(sol, sub, procs=a.procs)
        r = {"variant": name, "family": fam}
        for s, ids in SETS.items():
            sm = E.summarize(win[win["id"].isin(ids)])
            r[s] = sm["score"]
            for c in ("tp", "fn", "fp", "weak_tp"):
                r[f"{s}_{c}"] = sm[c]
        rows.append(r)
        print(f"  {name:32s} tune {r['tune']:.4f} hold {r['hold']:.4f} | hold tp {r['hold_tp']} fn {r['hold_fn']} "
              f"fp {r['hold_fp']} weak {r['hold_weak_tp']}", flush=True)
    res = pd.DataFrame(rows).set_index("variant")
    print(f"metric copy for {len(res)} variants in {time.time() - t1:.0f} s", flush=True)

    def official(ids, js):
        s = b12.loc[ids, ["curves", "zone"]].reset_index()
        s["Usage"] = "Public"
        return metric.score(s, pd.DataFrame({"id": ids, "curves": [js[w] for w in ids]}), "id")

    picks = ["baseline (as given)", "baseline (re-serialised)"]
    for fam in res["family"].unique():
        if fam != "baseline":
            picks.append(res[res["family"] == fam]["tune"].idxmax())
    res["official_tune"], res["official_hold"] = np.nan, np.nan
    for name in picks:
        js = js0 if name == "baseline (as given)" else {w: out[w][name] for w in wells}
        for s, ids in SETS.items():
            res.loc[name, f"official_{s}"] = official(ids, js)
        print(f"  official {name:32s} tune {res.loc[name, 'official_tune']:.4f} "
              f"hold {res.loc[name, 'official_hold']:.4f}", flush=True)
    res.to_csv(os.path.join(a.out, "scores.csv"))
    base = res.loc["baseline (as given)"]
    best = res.drop(index=[i for i in res.index if res.loc[i, "family"] == "baseline"])["tune"].idxmax()
    summary = {"best_by_tune": best, "best": res.loc[best, ["tune", "hold", "official_tune", "official_hold"]].to_dict(),
               "baseline": base[["tune", "hold", "official_tune", "official_hold"]].to_dict(), "args": vars(a),
               "seconds": time.time() - t0}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print(res[["family", "tune", "hold", "official_tune", "official_hold"]].round(4).to_string())
    print(f"best by tune: {best}  tune {res.loc[best, 'tune']:.4f} hold {res.loc[best, 'hold']:.4f} "
          f"(baseline {base['tune']:.4f} / {base['hold']:.4f}); {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
