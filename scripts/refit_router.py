"""Refit the window router (notebook 23's learned router) on our own model's curves, on a CPU node of the HPC.

Router 23 was fit on ours (notebook 21 curves + copies) vs the public embedding pipeline; m02 and notebook 28 use it
unchanged with net2's curves as source B. Here, for each B source of batch 12:

  net2 + copies    `net2_b12.pkl` (scripts/net2_test.py) + copies picked by `emb_copy_25.pkl` (as notebook m02)
  net2 + sections  `net2_sections_b12.pkl` ("best", scripts/sections_hpc.py; as notebook 28)

1. per-window scores of ours and B (our metric copy, `evaluate.breakdown`) and zone-free window features
   (`route.well_rows`);
2. ceilings (best source per window), router 23 as is, count rules tuned on the tuning wells;
3. learned routers (notebook 23's gradient boosting on score(ours) - score(B), cross-fitted by well on the tuning
   wells, margin by the out-of-fold tuning score): fit on this source's windows, and pooled over both sources;
4. official metric on the routed curves: tuning wells with out-of-fold decisions, holdout from the fit on all tuning
   wells.

Outputs in --out: scores.csv, route_table.parquet, router_<source>.pkl / router_pooled.pkl (dicts for
`route.decide`, fit on the tuning wells), routed.pkl ({variant: {well: JSON}}).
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

from rogii import coincide as CO, data as D, evaluate as E, route as RT, submit as S  # noqa: E402

MARGINS = [-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1]
KS = list(range(2, 25))
G = {}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with eval_wells.json and train_curves_b12.csv")
    ap.add_argument("--metric-dir", required=True)
    ap.add_argument("--ours", required=True, help="dir with traced_21.pkl and coincide.pkl (notebook 21)")
    ap.add_argument("--router", required=True, help="router_23.pkl")
    ap.add_argument("--net2", help="net2_b12.pkl (EMB + COPYF)")
    ap.add_argument("--emb-copy", help="emb_copy_25.pkl (copy classifier for --net2)")
    ap.add_argument("--sections", help="net2_sections_b12.pkl (best variant of sections_hpc.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def ser_plain(c):
    js = D.curves_to_json(c)
    return js if not S.check_curves_json(js) else S.to_json(c, pack=True)


def pmap(f, items, procs, chunksize=2):
    with mp.get_context("fork").Pool(procs, maxtasksperchild=8) as pool:
        return pool.map(f, items, chunksize=chunksize)


def rows_job(args):
    w, a, b = args
    return w, RT.well_rows(a, b)


def mix_job(args):
    w, a, b, use_a, ws = args
    return w, RT.routed_json(a, b, use_a, ws, ser_plain)[0]


def copies_job(args):
    w, js, keys = args
    if not keys:
        return w, js
    cs = D.parse_curves(js)
    return w, ser_plain(cs + CO.copies(cs, keys))


def hgb():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                         l2_regularization=1.0, random_state=0)


def score_of(t, use_ours):
    """Mean over wells of the mean window score (our metric copy) when `use_ours` picks ours."""
    s = np.where(use_ours, t["s_ours"], t["s_b"])
    return float(pd.Series(s, index=t.index).groupby(t["id"].values).mean().mean())


def main():
    a = parse()
    sys.path.insert(0, a.metric_dir)
    import metric
    from sklearn.model_selection import GroupKFold
    from threadpoolctl import threadpool_limits

    T0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    ev = json.load(open(os.path.join(a.data, "eval_wells.json")))
    TUNE, HOLD = list(ev["tune"]), list(ev["hold"])
    if a.limit:
        TUNE, HOLD = TUNE[:a.limit], HOLD[:a.limit]
    SETS = {"tune": TUNE, "hold": HOLD}
    wells = TUNE + HOLD
    b12 = pd.read_csv(os.path.join(a.data, "train_curves_b12.csv"), dtype={"id": str}).set_index("id")

    def sol(ids):
        v = b12.loc[ids, ["curves", "zone"]].reset_index()
        v["Usage"] = "Public"
        return v

    def official(ids, js):
        return metric.score(sol(ids), pd.DataFrame({"id": ids, "curves": [js[w] for w in ids]}), "id")

    t21 = pickle.load(open(os.path.join(a.ours, "traced_21.pkl"), "rb"))["R"]
    copy21 = pickle.load(open(os.path.join(a.ours, "coincide.pkl"), "rb"))
    OURS = {}
    for w in wells:
        r = t21.get(("b12", w))
        OURS[w] = "[]" if r is None else S.to_json(r["curves"] + CO.copies(r["curves"], CO.pick_copies(r["keys"], r["X"], copy21)))
    del t21
    R23 = pickle.load(open(a.router, "rb"))

    SRC = {}
    if a.net2:
        n = pickle.load(open(a.net2, "rb"))
        cp = pickle.load(open(a.emb_copy, "rb"))
        emb = {w: n["EMB"].get(w, "[]") for w in wells}
        cf = {w: n.get("COPYF", {}).get(w, ([], None)) for w in wells}
        ws_ = [w for w in wells if len(cf[w][0])]
        keys = [(w, k, x) for w in ws_ for k, x in cf[w][0]]
        X = np.concatenate([np.asarray(cf[w][1], np.float32) for w in ws_])
        with threadpool_limits(1):
            got = CO.pick_copies(keys, X, cp)
        pk = {w: [] for w in wells}
        for w, k, x in got:
            pk[w].append((k, x))
        print(f"net2 + copies: {len(got)} copies in {sum(bool(v) for v in pk.values())} wells ({n.get('ckpt')}, "
              f"{n.get('params')})", flush=True)
        SRC["net2 + copies"] = dict(pmap(copies_job, [(w, emb[w], pk[w]) for w in wells], a.procs))
        del n
    if a.sections:
        s = pickle.load(open(a.sections, "rb"))
        assert set(wells) <= set(s["best"]), "sections pickle lacks some wells"
        print(f"net2 + sections: {s.get('name')}", flush=True)
        SRC["net2 + sections"] = {w: s["best"][w] for w in wells}
        del s
    assert SRC, "give --net2 (+ --emb-copy) and/or --sections"

    # 1. per-window scores and features
    t0 = time.time()
    br = E.breakdown(sol(wells), pd.DataFrame({"id": wells, "curves": [OURS[w] for w in wells]}), procs=a.procs)
    w_ours = br[br["has_gt"]].set_index(["id", "window"])
    TAB, ROWS = {}, {}
    for name, B in SRC.items():
        d = E.breakdown(sol(wells), pd.DataFrame({"id": wells, "curves": [B[w] for w in wells]}), procs=a.procs)
        d = d[d["has_gt"]].set_index(["id", "window"])
        t = w_ours[["n_gt", "score"]].rename(columns={"score": "s_ours"}).join(
            d[["n_gt", "score"]].rename(columns={"score": "s_b", "n_gt": "n_gt_b"}), how="outer")
        t["n_gt"] = t["n_gt"].fillna(t["n_gt_b"])
        t = t.drop(columns="n_gt_b").fillna({"s_ours": 0.0, "s_b": 0.0}).reset_index()
        ROWS[name] = dict(pmap(rows_job, [(w, OURS[w], B[w]) for w in wells], a.procs))
        feat = pd.concat([pd.DataFrame(X, columns=RT.FEATURES).assign(id=w, window=ws)
                          for w, (ws, X) in ROWS[name].items() if len(ws)], ignore_index=True)
        t = t.merge(feat, on=["id", "window"], how="left").fillna({c: 0.0 for c in RT.FEATURES})
        t["set"] = np.where(t["id"].isin(TUNE), "tune", "hold")
        t["delta"] = t["s_ours"] - t["s_b"]
        t["source"] = name
        TAB[name] = t
    pd.concat(TAB.values(), ignore_index=True).to_parquet(os.path.join(a.out, "route_table.parquet"), index=False)
    print(f"window tables {({k: len(v) for k, v in TAB.items()})} ({time.time() - t0:.0f} s)", flush=True)

    # 2-3. ceilings, router 23, rules, learned routers (window scores of our metric copy)
    def oof_fit(rows_tu):
        """Out-of-fold predictions on rows_tu (folds by well), and the model fit on all of rows_tu."""
        oof = np.zeros(len(rows_tu))
        for i, j in GroupKFold(min(5, rows_tu["id"].nunique())).split(rows_tu, groups=rows_tu["id"]):
            oof[j] = hgb().fit(rows_tu[RT.FEATURES].values[i], rows_tu["delta"].values[i]).predict(
                rows_tu[RT.FEATURES].values[j])
        return oof, hgb().fit(rows_tu[RT.FEATURES].values, rows_tu["delta"].values)

    pooled_tu = pd.concat([t[t.set == "tune"] for t in TAB.values()], ignore_index=True)
    pooled_oof, pooled_model = oof_fit(pooled_tu) if len(TAB) > 1 else (None, None)
    LEARNED, quick = {}, []
    for name, t in TAB.items():
        tu, ho = t[t.set == "tune"].reset_index(drop=True), t[t.set == "hold"].reset_index(drop=True)
        with threadpool_limits(1):
            d23 = {s: RT.decide(R23, x) for s, x in (("tune", tu), ("hold", ho))}
        quick.append({"source": name, "variant": "all B", "tune": score_of(tu, np.zeros(len(tu), bool)),
                      "hold": score_of(ho, np.zeros(len(ho), bool))})
        quick.append({"source": name, "variant": "best per window (ceiling)", "tune": score_of(tu, tu["delta"] > 0),
                      "hold": score_of(ho, ho["delta"] > 0)})
        quick.append({"source": name, "variant": "router 23", "tune": score_of(tu, d23["tune"]),
                      "hold": score_of(ho, d23["hold"])})
        for rule, f in RT.RULES.items():
            k, s = max(((k, score_of(tu, f(tu, k))) for k in KS), key=lambda x: x[1])
            quick.append({"source": name, "variant": f"rule: {rule}, k {k}", "tune": s, "hold": score_of(ho, f(ho, k))})
        fits = {"refit": oof_fit(tu)}
        if pooled_model is not None:
            fits["pooled"] = (pooled_oof[(pooled_tu["source"] == name).values], pooled_model)
        for kind, (oof, model) in fits.items():
            g = [(m, score_of(tu, oof > m)) for m in MARGINS]
            m, s = max(g, key=lambda x: x[1])
            with threadpool_limits(1):
                ph = model.predict(ho[RT.FEATURES].values)
            quick.append({"source": name, "variant": f"learned {kind}, margin {m}", "tune": s, "hold": score_of(ho, ph > m),
                          "note": "tune OOF; grid " + " ".join(f"{mm}:{ss:.4f}" for mm, ss in g)})
            LEARNED[(name, kind)] = {"model": model, "margin": m, "oof": dict(zip(zip(tu["id"], tu["window"]), oof))}
    quick = pd.DataFrame(quick)
    print("our metric copy (mean window score per well, scored windows only):\n" + quick.round(4).to_string(), flush=True)

    # 4. official metric on the routed curves
    scores, ROUTED = {}, {}

    def report(name, js, note=""):
        scores[name] = {s: official(SETS[s], js) for s in SETS}
        scores[name]["note"] = note
        ROUTED[name] = js
        print(f"{name:58s} tune {scores[name]['tune']:.4f} hold {scores[name]['hold']:.4f} {note}", flush=True)

    def routed(name, dec):
        B = SRC[name]
        return dict(pmap(mix_job, [(w, OURS[w], B[w], dec[w], ROWS[name][w][0]) for w in wells], a.procs))

    def share(dec):
        v = [d for d in dec.values() if len(d)]
        return f"windows to ours {np.mean(np.concatenate(v)):.1%}" if v else ""

    report("ours (21 + copies)", OURS)
    for name, B in SRC.items():
        report(f"{name}", B)
        with threadpool_limits(1):
            dec = {w: RT.decide(R23, pd.DataFrame(X, columns=RT.FEATURES)) if len(ws) else np.zeros(0, bool)
                   for w, (ws, X) in ROWS[name].items()}
        report(f"routed: router 23, ours vs {name}", routed(name, dec), share(dec))
        for (src, kind), L in LEARNED.items():
            if src != name:
                continue
            dec = {}
            with threadpool_limits(1):
                for w, (ws, X) in ROWS[name].items():
                    if not len(ws):
                        dec[w] = np.zeros(0, bool)
                        continue
                    p = L["model"].predict(X)
                    if w in SETS["tune"]:                          # tuning wells: out-of-fold where the window was scored
                        p = np.array([L["oof"].get((w, x), pi) for x, pi in zip(ws, p)])
                    dec[w] = p > L["margin"]
            report(f"routed: {kind} router (margin {L['margin']}), ours vs {name}", routed(name, dec),
                   share(dec) + " | tune OOF")
    for (name, kind), L in LEARNED.items():
        if kind == "pooled" and name != next(iter(SRC)):
            continue
        tag = "pooled" if kind == "pooled" else name.replace("net2 + ", "net2_")
        pickle.dump({"kind": "learned", "model": L["model"], "margin": L["margin"], "features": RT.FEATURES,
                     "a": "ours (21 / 13b + copies)", "b": "pooled: " + ", ".join(SRC) if kind == "pooled" else name,
                     "fit": "batch-12 tuning wells", "commit_note": "scripts/refit_router.py"},
                    open(os.path.join(a.out, f"router_{tag}.pkl"), "wb"))
    res = pd.DataFrame(scores).T
    res.to_csv(os.path.join(a.out, "scores.csv"))
    quick.to_csv(os.path.join(a.out, "quick.csv"), index=False)
    pickle.dump({"tune": TUNE, "hold": HOLD, "routed": ROUTED}, open(os.path.join(a.out, "routed.pkl"), "wb"))
    print(res.to_string())
    print(f"done in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
