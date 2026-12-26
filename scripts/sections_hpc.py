"""Notebook 27's comparison (merge guard, depth-local sections, window classifier, routing with ours) on any set of
batch-12 maps, on a CPU node of the HPC.

Maps: one `embed.save_maps`-format .npz per well (prob uint8 + rows/cols/embeddings), e.g. our own model's
(`/scratch/katoch.aa/rogii_m/runs/m01/eval10k/maps`) or the public checkpoint's (notebook 22's `maps22/`).
Graph thresholds: `--emb-t` / `--gap-emb-t` (our 16-d unit-sphere model: 0.55 / 0.3; omit for the public model).

Variants, official metric on the tuning / holdout wells of `eval_wells.json` (= notebook 22's):
graph + ranked filter (THR 128, cutoff 0.4); guard + ranked; sections + ranked; sections + ranked + published window
0.40; sections, all candidates + published window 0.35; refit window classifiers (logistic / logistic + 7-leaf HGB
average, cross-fitted by well on the tuning wells, threshold by the tuning wells); then router 23 between ours
(notebook 21 curves + copies) and the plain graph / the best variant.

Outputs in --out: scores.csv, window_table.parquet, curves.pkl ({variant: {well: JSON}}, tune / hold lists), card.pkl.

`eval_wells.json` may add {"report": {name: [wells]}}: extra sets scored for every variant (e.g. the old 40-well
holdout inside a bigger one). `--cache` shares the per-well stage between runs with different splits. Without
--ours / --router the routing step is skipped. The official metric runs in --procs chunks (mean of well scores,
weighted by chunk size; checked once against one call).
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

from rogii import coincide as CO, data as D, embed as EM, evaluate as E, route as RT, sections as SC, submit as S  # noqa: E402

FX = [f"g{j}" for j in range(8)] + [f"l{j}" for j in range(8)]
G = {}                                                         # globals for forked workers


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", required=True)
    ap.add_argument("--data", required=True, help="dir with eval_wells.json and train_curves_b12.csv")
    ap.add_argument("--metric-dir", required=True)
    ap.add_argument("--emb-t", type=float, default=None)
    ap.add_argument("--gap-emb-t", type=float, default=None)
    ap.add_argument("--ours", default="", help="dir with traced_21.pkl and coincide.pkl (notebook 21); '' = no routing")
    ap.add_argument("--router", default="", help="router_23.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="", help="per-well stage cache (default --out/wells.pkl)")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--thrs", default="0.2,0.3,0.4,0.5,0.6")
    ap.add_argument("--select", action="store_true", help="per-window selection variants (notebook 29)")
    return ap.parse_args()


def ser_plain(c):
    js = D.curves_to_json(c)
    return js if not S.check_curves_json(js) else S.to_json(c, pack=True)


def pmap(f, items, procs, chunksize=1):
    with mp.get_context("fork").Pool(procs, maxtasksperchild=4) as pool:
        return pool.map(f, items, chunksize=chunksize)


def well_job(w):
    from threadpoolctl import threadpool_limits
    import metric
    try:
        t0 = time.time()
        gt, zone = G["b12"].at[w, "curves"], G["b12"].at[w, "zone"]
        prob, feats = EM.load_maps(os.path.join(G["maps"], f"{w}.npz"))
        p = G["params"]
        out = {}
        with threadpool_limits(1):
            base = EM.raw_curves(prob, feats, p)
            out["base"] = json.dumps(EM.ranked_filter(base, prob, metric=metric), separators=(",", ":"))
            for src, f in (("G", lambda: EM.raw_curves(prob, feats, p, guard=True)),
                           ("S", lambda: SC.section_curves(prob, feats, p, guard=True))):
                cs = f()
                rows = SC.window_features(cs, prob, metric)
                if src == "S" and G.get("select"):
                    lab, fv, ngt = SC.window_labels(cs, gt, zone, with_f=True)
                else:
                    lab, fv, ngt = SC.window_labels(cs, gt, zone), None, None
                out[src] = {"json": json.dumps(cs, separators=(",", ":")), "ranked": SC.ranked_index(cs, prob, metric),
                            "n": len(cs),
                            "i": np.array([r[0] for r in rows], np.int32), "k": np.array([r[1] for r in rows], np.int32),
                            "X": np.array([r[2] for r in rows], np.float32).reshape(-1, 16),
                            "y": np.array([lab.get((r[0], r[1]), -1) for r in rows], np.int8)}
                if fv is not None:
                    out[src]["f"] = np.array([fv.get((r[0], r[1]), 0.0) for r in rows], np.float32)
                    out[src]["ngt"] = ngt
                    out[src]["pairs"] = SC.band_pairs(cs, [(r[0], r[1]) for r in rows])
        out["sec"] = time.time() - t0
        return w, out
    except Exception as ex:  # noqa: BLE001
        import traceback
        print("failed", w, repr(ex)[:200], traceback.format_exc()[-800:], flush=True)
        return w, None


def build(args):
    "(w, source, candidate subset or None, rejected (curve, band)) -> JSON (<= 300 curves by P(match))"
    from threadpoolctl import threadpool_limits
    import metric
    w, src, keep, rej = args
    cs = json.loads(G["R"][w][src]["json"])
    if keep is not None:
        pos = {i: j for j, i in enumerate(keep)}
        cs = [cs[i] for i in keep]
        rej = [(pos[i], k) for i, k in rej if i in pos]
    if rej:
        cs = SC.drop_windows(cs, rej)
    if len(cs) > 300:
        with threadpool_limits(1):
            cs = SC.cap_curves(cs, EM.load_maps(os.path.join(G["maps"], f"{w}.npz"))[0], 300, metric)
    return w, ser_plain([SC.to_parts(c) for c in cs])


def score_job(args):
    "metric.score on one chunk of wells -> (score, number of wells)"
    import metric
    ids, sub = args
    v = G["b12"].loc[ids, ["curves", "zone"]].reset_index()
    v["Usage"] = "Public"
    return metric.score(v, pd.DataFrame({"id": ids, "curves": [sub[w] for w in ids]}), "id"), len(ids)


def rows_job(args):
    w, a, b = args
    return w, RT.well_rows(a, b)


def mix_job(args):
    w, a, b, use_a, ws = args
    return w, RT.routed_json(a, b, use_a, ws, ser_plain)[0]


def keep_variant(R, wells, keep, procs):
    "sections (all candidates) with the (curve, band) rows outside `keep` cut out -> {well: JSON}"
    jobs = [(w, "S", None, [(int(i), int(k)) for i, k, m in zip(R[w]["S"]["i"], R[w]["S"]["k"], keep[w]) if not m])
            for w in wells]
    return dict(pmap(build, jobs, procs, chunksize=2))


def select_stage(R, ref, TUNE, HOLD, wells, report, a, fit_hgb):
    """Per-window selection on the refit average's P(match) (`ref` = (P, threshold, name); P out of fold on the
    tuning wells): (1) a context model (HGB on the 16 window features + band context: rank, gap to the band's best,
    band sum / size, overlap with higher / lower-P candidates), cross-fitted by well on the tuning wells; (2) the
    expected-score rule `epq_keep` on either P. Grids by a label proxy on the tuning wells (`proxy_score`), then
    the official metric on the best point of each family."""
    from sklearn.model_selection import GroupKFold
    t0 = time.time()
    P1, thr0, base = ref
    RS = {w: R[w]["S"] for w in wells}
    LW = {s: {w: {k: RS[w][k] for k in ("k", "y", "f", "ngt")} for w in ws} for s, ws in (("tune", TUNE), ("hold", HOLD))}
    CT = {w: SC.context_features(RS[w]["k"], P1[w], RS[w]["pairs"]) for w in wells}
    XC = {w: np.hstack([RS[w]["X"], CT[w]]).astype(np.float32) for w in wells}
    lab = [w for w in TUNE if (RS[w]["y"] >= 0).any()]
    Xs = np.vstack([XC[w][RS[w]["y"] >= 0] for w in lab])
    ys = np.concatenate([RS[w]["y"][RS[w]["y"] >= 0] for w in lab]).astype(int)
    gs = np.concatenate([[w] * int((RS[w]["y"] >= 0).sum()) for w in lab])
    wt = 1.0 / pd.Series(gs).map(pd.Series(gs).value_counts()).values

    def pred(m, X):
        return m.predict_proba(X)[:, 1] if len(X) else np.zeros(0)

    P2 = {}
    for tr, te in GroupKFold(min(5, len(lab))).split(Xs, groups=gs):
        m2 = fit_hgb(Xs[tr], ys[tr], wt[tr])
        for w in set(gs[te]):
            P2[w] = pred(m2, XC[w])
    m2 = fit_hgb(Xs, ys, wt)
    for w in wells:
        if w not in P2:
            P2[w] = pred(m2, XC[w]) if w in HOLD else np.asarray(P1[w])
    from sklearn.metrics import roc_auc_score
    yh = np.concatenate([RS[w]["y"] for w in HOLD]); m = yh >= 0
    auc1 = roc_auc_score(yh[m], np.concatenate([P1[w] for w in HOLD])[m])
    auc2 = roc_auc_score(yh[m], np.concatenate([P2[w] for w in HOLD])[m])
    print(f"select: context model hold AUC {auc2:.3f} (refit avg {auc1:.3f}), {time.time() - t0:.0f} s", flush=True)

    thrs = [round(t, 2) for t in np.arange(0.2, 0.71, 0.05)]
    grid_e = [(s_, d_) for s_ in (0.5, 0.75, 1.0, 1.25, 1.5) for d_ in (0.0, 0.5, 1.0, 2.0)]
    fam = {"thr p1": [(t, {w: P1[w] >= t for w in wells}) for t in thrs],
           "thr p2": [(t, {w: P2[w] >= t for w in wells}) for t in thrs],
           "epq p1": [(g, {w: SC.epq_keep(RS[w]["k"], P1[w], *g) for w in wells}) for g in grid_e],
           "epq p2": [(g, {w: SC.epq_keep(RS[w]["k"], P2[w], *g) for w in wells}) for g in grid_e]}
    best = {}
    for f, pts in fam.items():
        sc = [(g, SC.proxy_score(LW["tune"], k), SC.proxy_score(LW["hold"], k), k) for g, k in pts]
        print(f"  proxy {f}: " + " ".join(f"{g}:{t:.4f}/{h:.4f}" for g, t, h, _ in sc), flush=True)
        best[f] = max(sc, key=lambda x: x[1])
    k0 = {w: P1[w] >= thr0 for w in wells}
    print(f"  proxy at the refit's own threshold {thr0}: tune {SC.proxy_score(LW['tune'], k0):.4f} "
          f"hold {SC.proxy_score(LW['hold'], k0):.4f} (official in the table: {base})", flush=True)
    out = {"auc_hold": {"refit": auc1, "context": auc2}, "model": m2, "features": FX + SC.CTX, "families": {}}
    for f, (g, t, h, k) in best.items():
        if f == "thr p1":
            continue                                  # = the refit average's own threshold grid
        name = f"sections, select {f} {g}"
        report(name, keep_variant(R, wells, k, a.procs), note=f"proxy tune {t:.4f} hold {h:.4f}")
        out["families"][name] = {"family": f, "param": g}
    tabs = []
    for w in wells:
        d = pd.DataFrame(CT[w], columns=SC.CTX)
        d["id"], d["i"], d["k"], d["y"], d["f"], d["p2"] = w, RS[w]["i"], RS[w]["k"], RS[w]["y"], RS[w]["f"], P2[w]
        tabs.append(d)
    t = pd.concat(tabs, ignore_index=True)
    t["set"] = np.where(t["id"].isin(TUNE), "tune", "hold")
    t.to_parquet(os.path.join(a.out, "select_table.parquet"), index=False)
    print(f"select stage {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    a = parse()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    sys.path.insert(0, a.metric_dir)
    import metric

    T0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    ev = json.load(open(os.path.join(a.data, "eval_wells.json")))
    TUNE, HOLD = list(ev["tune"]), list(ev["hold"])
    if a.limit:
        TUNE, HOLD = TUNE[:a.limit], HOLD[:a.limit]
    SETS = {"tune": TUNE, "hold": HOLD}
    for name, ids in ev.get("report", {}).items():     # extra sets, scored only (e.g. the old holdout)
        ids = [w for w in ids if w in set(TUNE + HOLD)]
        if ids:
            SETS[name] = ids
    wells = TUNE + HOLD
    b12 = pd.read_csv(os.path.join(a.data, "train_curves_b12.csv")).set_index("id")
    params = {k: v for k, v in (("EMB_T", a.emb_t), ("GAP_EMB_T", a.gap_emb_t)) if v is not None}
    G.update(b12=b12, maps=a.maps, params=params, select=a.select)
    print(f"maps {a.maps} | graph params {params} | " + " ".join(f"{s} {len(v)}" for s, v in SETS.items()) +
          f" | procs {a.procs}", flush=True)

    OURS, router = {}, None
    if a.ours and a.router:
        t21 = pickle.load(open(os.path.join(a.ours, "traced_21.pkl"), "rb"))["R"]
        copy21 = pickle.load(open(os.path.join(a.ours, "coincide.pkl"), "rb"))
        for w in wells:
            r = t21.get(("b12", w))
            OURS[w] = "[]" if r is None else S.to_json(r["curves"] + CO.copies(r["curves"], CO.pick_copies(r["keys"], r["X"], copy21)))
        del t21
        router = pickle.load(open(a.router, "rb"))

    def official(ids, js):
        n = max(1, min(a.procs, len(ids) // 4))
        chunks = [list(c) for c in np.array_split(np.array(ids, dtype=object), n) if len(c)]
        if n == 1:
            return score_job((list(ids), js))[0]
        got = pmap(score_job, [(c, {w: js[w] for w in c}) for c in chunks], a.procs)
        return float(sum(s * k for s, k in got) / sum(k for _, k in got))

    scores, CURVES = {}, {}

    def report(name, js, note=""):
        scores[name] = {s: official(SETS[s], js) for s in SETS}
        scores[name]["note"] = note
        CURVES[name] = js
        print(f"{name:62s} " + " ".join(f"{s} {scores[name][s]:.4f}" for s in SETS) + f" {note}", flush=True)

    # 1. candidates, features, labels
    t0 = time.time()
    cache = a.cache or os.path.join(a.out, "wells.pkl")    # the per-well stage, so a time-limited job can resume
    R = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    todo = [w for w in wells if R.get(w) is None]
    print(f"cached wells {len(wells) - len(todo)}, to do {len(todo)}", flush=True)
    last = time.time()
    with mp.get_context("fork").Pool(a.procs, maxtasksperchild=4) as pool:
        for i, (w, r) in enumerate(pool.imap_unordered(well_job, todo)):
            R[w] = r
            if (i + 1) % 8 == 0 or i + 1 == len(todo):
                print(f"  {i + 1} of {len(todo)} wells ({time.time() - t0:.0f} s)", flush=True)
            if time.time() - last > 900 or i + 1 == len(todo):    # save every 15 min (the cache grows with the wells)
                pickle.dump(R, open(cache + ".tmp", "wb"))
                os.replace(cache + ".tmp", cache)
                last = time.time()
    R = {w: R[w] for w in wells}
    bad = [w for w, r in R.items() if r is None]
    print(f"{len(wells)} wells in {time.time() - t0:.0f} s; failed {bad}", flush=True)
    assert not bad, bad
    G["R"] = R
    for src in ("G", "S"):
        n = np.array([R[w][src]["n"] for w in wells])
        print(f"{src}: candidates per well median {np.median(n):.0f} max {n.max()} (> 300: {(n > 300).sum()})", flush=True)
    tabs = []
    for w in wells:
        for src in ("G", "S"):
            r = R[w][src]
            d = pd.DataFrame(r["X"], columns=FX)
            d["id"], d["src"], d["i"], d["k"], d["y"] = w, src, r["i"], r["k"], r["y"]
            d["ranked"] = np.isin(r["i"], r["ranked"])
            tabs.append(d)
    tab = pd.concat(tabs, ignore_index=True)
    tab["set"] = np.where(tab["id"].isin(TUNE), "tune", "hold")
    tab.to_parquet(os.path.join(a.out, "window_table.parquet"), index=False)
    lab = tab[tab["y"] >= 0]

    # 2. fixed variants
    def variant(src, pool, P=None, thr=None):
        jobs = []
        for w in wells:
            r = R[w][src]
            keep = r["ranked"] if pool == "rank" else None
            rej = [] if P is None else [(int(i), int(k)) for i, k, p in zip(r["i"], r["k"], P[w]) if p < thr]
            jobs.append((w, src, keep, rej))
        return dict(pmap(build, jobs, a.procs, chunksize=2))

    WM = SC.window_model()
    PUB = {src: {w: SC.window_proba(R[w][src]["X"], WM) if len(R[w][src]["X"]) else np.zeros(0) for w in wells}
           for src in ("G", "S")}
    js0 = {w: R[w]["base"] for w in wells}
    one = score_job((list(TUNE), js0))[0]
    report("graph + ranked", js0)
    print(f"  official metric in chunks vs one call on tune: {scores['graph + ranked']['tune']:.6f} vs {one:.6f}", flush=True)
    VAR = {}
    for name, args in (("guard + ranked", ("G", "rank")),
                       ("sections + ranked", ("S", "rank")),
                       ("sections + ranked + published window 0.40", ("S", "rank", PUB["S"], 0.40)),
                       ("sections, all candidates + published window 0.35", ("S", "all", PUB["S"], 0.35))):
        VAR[name] = variant(*args)
        report(name, VAR[name])

    # 3. refit window classifiers
    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

    def hgb():
        return HistGradientBoostingClassifier(max_leaf_nodes=7, learning_rate=0.05, max_iter=300, min_samples_leaf=40,
                                              l2_regularization=1.0, random_state=0)

    def fit(kind, X, y, wt):
        with threadpool_limits(1):
            if kind == "hgb":
                return hgb().fit(X, y, sample_weight=wt)
            m = {"lr": lr().fit(X, y, logisticregression__sample_weight=wt), "features": FX, "kind": kind}
            if kind == "avg":
                m["hgb"] = hgb().fit(X, y, sample_weight=wt)
        return m

    def predict(m, X):
        if not len(X):
            return np.zeros(0)
        with threadpool_limits(1):
            p = m["lr"].predict_proba(X)[:, 1]
            if m["kind"] == "avg":
                p = 0.5 * p + 0.5 * m["hgb"].predict_proba(X)[:, 1]
        return p

    def mask(w, src, pool):
        r = R[w][src]
        return (r["y"] >= 0) & (np.isin(r["i"], r["ranked"]) if pool == "rank" else True)

    def refit(src, pool, kind):
        d = lab[(lab.src == src) & (lab.set == "tune") & (lab.ranked if pool == "rank" else True)]
        wt = 1.0 / d.groupby("id")["y"].transform("size").values
        P = {}
        for tr, te in GroupKFold(min(5, d["id"].nunique())).split(d, groups=d["id"]):
            m = fit(kind, d[FX].values[tr], d["y"].values[tr], wt[tr])
            for w in set(d["id"].values[te]):
                P[w] = predict(m, R[w][src]["X"])
        for w in TUNE:
            P.setdefault(w, np.ones(len(R[w][src]["X"])))
        m = fit(kind, d[FX].values, d["y"].values, wt)
        for w in HOLD:
            P[w] = predict(m, R[w][src]["X"])
        return P, m

    THRS = [float(t) for t in a.thrs.split(",")]
    REFIT, PS = {}, {}
    for src, pool, kind in (("S", "all", "avg"), ("S", "rank", "avg"), ("S", "all", "lr")):
        t1 = time.time()
        P, m = refit(src, pool, kind)
        yh = np.concatenate([R[w][src]["y"][mask(w, src, pool)] for w in HOLD])
        ph = np.concatenate([P[w][mask(w, src, pool)] for w in HOLD])
        g = [(thr, official(TUNE, variant(src, pool, P, thr))) for thr in THRS]
        thr, _ = max(g, key=lambda x: x[1])
        name = f"sections, {'ranked' if pool == 'rank' else 'all candidates'} + refit window {kind} {thr}"
        report(name, variant(src, pool, P, thr), note="tune OOF; grid " + " ".join(f"{t}:{s:.4f}" for t, s in g) +
               f" | hold AUC {roc_auc_score(yh, ph):.3f} ({time.time() - t1:.0f} s)")
        REFIT[name] = {"src": src, "pool": pool, "model": m, "threshold": thr}
        PS[(src, pool, kind)] = (P, thr, name)

    # 3b. per-window selection on top of the all-candidates refit average (notebook 29)
    SELECT = {}
    if a.select:
        SELECT = select_stage(R, PS[("S", "all", "avg")], TUNE, HOLD, wells, report, a, fit_hgb=lambda X, y, wt: fit("hgb", X, y, wt))

    # 4. best variant, routing with ours
    cand = [k for k in scores if k != "graph + ranked"]
    best = max(cand, key=lambda k: scores[k]["tune"])
    print(f"best by tune: {best}  tune {scores[best]['tune']:.4f} hold {scores[best]['hold']:.4f}", flush=True)
    for name, b_js in ((("routed: router 23, ours vs graph + ranked", CURVES["graph + ranked"]),
                        ("routed: router 23, ours vs best", CURVES[best])) if router is not None else ()):
        rows = dict(pmap(rows_job, [(w, OURS[w], b_js[w]) for w in wells], a.procs, chunksize=2))
        with threadpool_limits(1):
            dec = {w: RT.decide(router, pd.DataFrame(X, columns=RT.FEATURES)) if len(ws) else np.zeros(0, bool)
                   for w, (ws, X) in rows.items()}
        js = dict(pmap(mix_job, [(w, OURS[w], b_js[w], dec[w], rows[w][0]) for w in wells], a.procs, chunksize=2))
        report(name, js, note=f"windows to ours {np.mean(np.concatenate([d for d in dec.values() if len(d)])):.1%}")

    pickle.dump({"best": best, "params": params, "maps": a.maps, "refit": REFIT, "select": SELECT, "core": SC.CORE, "halo": SC.HALO,
                 "stitch_f": SC.STITCH_F}, open(os.path.join(a.out, "card.pkl"), "wb"))
    pickle.dump({"tune": TUNE, "hold": HOLD, "curves": CURVES}, open(os.path.join(a.out, "curves.pkl"), "wb"))
    res = pd.DataFrame(scores).T
    res.to_csv(os.path.join(a.out, "scores.csv"))
    print(res.to_string())
    print(f"done in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
