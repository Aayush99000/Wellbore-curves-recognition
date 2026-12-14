"""net2 embedding curves on the test wells (HPC GPU node): a drop-in for `scripts/emb_hpc.py --copy-features`.

Same output as emb_hpc.py: {"EMB": {well: JSON}, "key": (THR, cutoff), "errors": {...}, "COPYF": {well: (keys, X)}}
(COPYF = copy candidates of the kept curves, notebook 25 / `embed.trace_copy_job`), so notebook 26 can read it in
place of emb_test_hpc2.pkl. Differences: the maps come from a net2 checkpoint (`net2.embedding_maps2`) and the graph
gets net2's embedding thresholds (EMB_T, GAP_EMB_T; picked on the batch-12 tuning wells in notebook m01).

Resumable (skips wells already in --out, saves every --save-every wells); `--shard k/n` takes every n-th well from
the k-th, so n jobs can run side by side (merge their files with --merge).

    python scripts/net2_test.py --test .../rogii24/test --ckpt runs/m01/ema_10000.pt --out net2_test_0.pkl --shard 0/4
    python scripts/net2_test.py --merge net2_test_0.pkl,... --out net2_test.pkl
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
from rogii import data as D, embed as EM  # noqa: E402


def trace_copy_job(args):
    """CPU worker: like `embed.trace_copy_job`, with the graph's embedding thresholds passed through."""
    from threadpoolctl import threadpool_limits
    from rogii import coincide as CO
    src, image_path, params, cut, copies = args
    t0 = time.time()
    try:
        prob, feats = EM.load_maps(src)
        os.remove(src)
        try:
            import metric
        except ImportError:
            metric = None
        with threadpool_limits(1):
            raw = EM.raw_curves(prob, feats, params)
            js = json.dumps(EM.ranked_filter(raw, prob, EM.ranked_model(), metric, score_threshold=cut),
                            separators=(",", ":"))
            keys = X = None
            if copies:
                curves = D.parse_curves(js)
                keys, X = CO.copy_features(curves, EM.match_probas(curves, prob, metric=metric), prob,
                                           D.load_image(image_path))
        return {"json": js, "keys": keys, "X": X}, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return None, time.time() - t0, repr(ex)[:300]


_CARD = {}                                             # refit window classifier, loaded before the pool forks


def sections_job(args):
    """CPU worker (--sections): depth-local sections + window classifier on all candidates + 300-curve cap
    (`sections.section_job`, = the best variant of scripts/sections_hpc.py), serialised like sections_hpc."""
    from threadpoolctl import threadpool_limits
    from rogii import sections as SC, submit as S
    src, image_path, params, cut, copies = args
    t0 = time.time()
    try:
        prob, feats = EM.load_maps(src)
        os.remove(src)
        try:
            import metric
        except ImportError:
            metric = None
        with threadpool_limits(1):
            cs, n = (select_curves(prob, feats, params, _CARD, metric) if _CARD.get("select")
                     else SC.section_job(prob, feats, params, _CARD, metric))
        parts = [SC.to_parts(c) for c in cs]
        js = D.curves_to_json(parts)
        if S.check_curves_json(js):
            js = S.to_json(parts, pack=True)
        return {"json": js, "keys": None, "X": None, "n_cand": n}, time.time() - t0, None
    except Exception as ex:  # noqa: BLE001
        return None, time.time() - t0, repr(ex)[:300]


def load_card(path, select=False):
    """Window model of sections_hpc.py's card.pkl. `select`: its best variant, which may be a per-window selection
    family of `--select` (notebook 29) on top of the all-candidates refit average: then the card also carries
    {"select": (family, param), "ctx": context model or None}."""
    from rogii import sections as SC
    card = pickle.load(open(path, "rb"))
    best = card["best"]
    fams = (card.get("select") or {}).get("families", {})
    ref = [n for n, r in card["refit"].items() if r["src"] == "S" and r["pool"] == "all" and r["model"]["kind"] == "avg"]
    if not select or best not in fams:                 # the best refit variant (the refit average if best is a select)
        return SC.load_window_card(path, best if best in card["refit"] else ref[0])
    assert len(ref) == 1, ref
    out = SC.load_window_card(path, ref[0])
    f = fams[best]
    out.update(select=(f["family"], f["param"]), ctx=card["select"]["model"] if f["family"].endswith("p2") else None,
               name=best, base=ref[0])
    return out


def select_curves(prob, feats, params, card, metric=None, max_curves=300):
    """One well: sections + window features + refit average P(match) (all candidates), then the per-window
    selection of sections_hpc.py's select stage (`card["select"]` = (family, param): "thr p1/p2" keeps P >= param,
    "epq p1/p2" = `sections.epq_keep`; p2 = the context model on window + band-context features), the dropped
    (curve, band) rows cut out and the 300-curve cap -> (curves, number of candidates)."""
    from rogii import sections as SC
    cs = SC.section_curves(prob, feats, params, guard=True)
    rows = SC.window_features(cs, prob, metric)
    X = np.array([r[2] for r in rows], np.float32).reshape(-1, 16)
    k = np.array([r[1] for r in rows], np.int32)
    P = SC.refit_proba(card["model"], X)
    fam, g = card["select"]
    if fam.endswith("p2"):
        pairs = SC.band_pairs(cs, [(r[0], r[1]) for r in rows])
        XC = np.hstack([X, SC.context_features(k, P, pairs)]).astype(np.float32)
        P = card["ctx"].predict_proba(XC)[:, 1] if len(XC) else np.zeros(0)
    keep = SC.epq_keep(k, P, *g) if fam.startswith("epq") else P >= g
    rej = [(int(r[0]), int(r[1])) for r, m in zip(rows, keep) if not m]
    out = SC.drop_windows(cs, rej) if rej else cs
    return (SC.cap_curves(out, prob, max_curves, metric) if len(out) > max_curves else out), len(cs)


def merge(files, out_path):
    out = {"EMB": {}, "errors": {}, "COPYF": {}}
    for f in files:
        d = pickle.load(open(f, "rb"))
        out["key"], out["params"], out["ckpt"] = d["key"], d.get("params"), d.get("ckpt")
        out["EMB"].update(d["EMB"])
        out["COPYF"].update(d.get("COPYF", {}))
        out.setdefault("n_cand", {}).update(d.get("n_cand", {}))
        out["sections"], out["select"] = d.get("sections"), d.get("select")
        out["errors"].update({w: e for w, e in d["errors"].items() if w not in d["EMB"]})
    out["errors"] = {w: e for w, e in out["errors"].items() if w not in out["EMB"]}
    if not out["COPYF"]:
        del out["COPYF"]
    pickle.dump(out, open(out_path + ".tmp", "wb"))
    os.replace(out_path + ".tmp", out_path)
    print(f"merged {len(files)} files: {len(out['EMB'])} wells, errors {len(out['errors'])} -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="", help="folder of asimandia/rogii-wellbore-test (unzipped)")
    ap.add_argument("--ckpt", default="", help="net2 checkpoint (EMA weights)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", default="", help="comma-separated shard outputs to merge into --out (no GPU)")
    ap.add_argument("--thr", type=int, default=128)
    ap.add_argument("--cut", type=float, default=0.4)
    ap.add_argument("--emb-t", type=float, default=0.55)
    ap.add_argument("--gap-emb-t", type=float, default=0.3)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--no-copies", action="store_true", help="skip the copy candidates (COPYF)")
    ap.add_argument("--sections", default="", help="card.pkl of scripts/sections_hpc.py: depth-local sections + "
                    "its refit window classifier instead of graph + ranked filter (implies --no-copies)")
    ap.add_argument("--select", action="store_true", help="with --sections: the card's best variant even when it is a "
                    "per-window selection family (sections_hpc.py --select)")
    ap.add_argument("--kaggle", action="store_true", help="test wells, sample_submission and metric.py from the "
                    "competition input (rogii.data) instead of --test")
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge.split(","), a.out)

    if a.kaggle:
        metric_py, paths, ss = [D.find("metric.py")], D.test_image_paths(), [D.find("sample_submission.csv")]
    else:
        metric_py = glob.glob(os.path.join(a.test, "**", "metric.py"), recursive=True)
        paths = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(a.test, "**", "*.tif"), recursive=True)}
        ss = glob.glob(os.path.join(a.test, "**", "sample_submission.csv"), recursive=True)
    if metric_py:
        sys.path.insert(0, os.path.dirname(metric_py[0]))
        import metric  # noqa: F401  (workers inherit it; ranked_filter uses metric._sample)
    ids = list(pd.read_csv(ss[0], dtype={"id": str})["id"]) if ss else sorted(paths)
    k, n = map(int, a.shard.split("/"))
    ids = ids[k::n]
    params = {"THR": a.thr, "EMB_T": a.emb_t, "GAP_EMB_T": a.gap_emb_t}
    copies = not a.no_copies and not a.sections
    job = trace_copy_job
    if a.sections:
        from rogii import sections as SC
        _CARD.update(load_card(a.sections, a.select))
        params = {"THR": a.thr, **_CARD["params"]}
        job = sections_job
        print(f"sections: window model {_CARD['model']['kind']} threshold {_CARD['threshold']} pool {_CARD['pool']}, "
              f"select {_CARD.get('select')} ({_CARD.get('name')}), graph {params}", flush=True)
    done = pickle.load(open(a.out, "rb")) if os.path.exists(a.out) else {"EMB": {}, "COPYF": {}}
    out = {"EMB": dict(done["EMB"]), "key": (a.thr, a.cut), "params": params, "ckpt": a.ckpt, "errors": {},
           "sections": a.sections or None, "select": _CARD.get("name"), "n_cand": dict(done.get("n_cand", {}))}
    if copies:
        out["COPYF"] = dict(done.get("COPYF", {}))
        out["EMB"] = {w: js for w, js in out["EMB"].items() if w in out["COPYF"]}
    todo = [w for w in ids if w in paths and w not in out["EMB"]][:a.limit or None]
    nproc = a.procs or len(os.sched_getaffinity(0))
    scratch = os.path.join(a.scratch, f"net2_{os.getpid()}")
    os.makedirs(scratch, exist_ok=True)
    print(f"metric.py: {metric_py[:1]} | shard {a.shard}: ids {len(ids)}, already done {len(out['EMB'])}, to do "
          f"{len(todo)} | graph {params}, cutoff {a.cut}, copies {copies} | cpus {nproc}", flush=True)
    pool = mp.get_context("fork").Pool(nproc, maxtasksperchild=8)          # before CUDA

    import torch
    from rogii import net2 as N2
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, ck = N2.load_net2(a.ckpt, dev)
    print(f"model {a.ckpt} step {ck.get('step')} on {torch.cuda.get_device_name(0) if dev == 'cuda' else dev}",
          flush=True)
    del ck
    gpu = ThreadPoolExecutor(1)

    def gpu_job(w):
        t0 = time.time()
        try:
            prob, (y, x, e) = N2.embedding_maps2(net, D.load_image(paths[w]), dev)
            path = os.path.join(scratch, f"{w}.npz")
            np.savez(path, prob=prob, y=y.astype(np.int32), x=x.astype(np.int32), e=e.astype(np.float16))
            return path, time.time() - t0, None
        except Exception as ex:  # noqa: BLE001
            return None, time.time() - t0, repr(ex)[:300]

    def save():
        pickle.dump(out, open(a.out + ".tmp", "wb"))
        os.replace(a.out + ".tmp", a.out)

    t0, gt, ct = time.time(), [], []
    gq, cq, nxt, last = [], [], 0, 0

    def collect(w, r):
        res, sec, err = r.get()
        ct.append(sec)
        if err:
            out["errors"][w] = err
        else:
            out["EMB"][w] = res["json"]
            if "n_cand" in res:
                out["n_cand"][w] = res["n_cand"]
            if copies:
                out["COPYF"][w] = (res["keys"], res["X"])

    while nxt < len(todo) or gq or cq:
        while nxt < len(todo) and len(gq) < 2 and len(cq) < 2 * nproc:
            gq.append((todo[nxt], gpu.submit(gpu_job, todo[nxt])))
            nxt += 1
        if gq and len(cq) < 2 * nproc:
            w, f = gq.pop(0)
            path, sec, err = f.result()
            gt.append(sec)
            if err:
                out["errors"][w] = err
            else:
                cq.append((w, pool.apply_async(job, ((path, paths[w], params, a.cut, copies),))))
        elif cq:
            collect(*cq.pop(0))
        while cq and cq[0][1].ready():
            collect(*cq.pop(0))
        m = len(out["EMB"]) + len(out["errors"])
        if m - last >= a.save_every:
            last = m
            save()
            print(f"  {len(gt)}/{len(todo)} on GPU, {len(out['EMB'])} wells traced, errors {len(out['errors'])}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    pool.close()
    save()
    print(f"done: {len(out['EMB'])} wells with curves, errors {len(out['errors'])} {list(out['errors'].items())[:3]}; "
          f"GPU median {np.median(gt or [0]):.1f} s / well, graph + filter + copies median {np.median(ct or [0]):.1f} s "
          f"/ well, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
