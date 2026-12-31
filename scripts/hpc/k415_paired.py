"""Paired per-well comparison of the keep/drop classifier trained on 295 vs 68 tune wells (same 120 holdout wells)."""
import gc, json, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/scratch/katoch.aa/rogii24/test")
import metric

K = "/scratch/katoch.aa/rogii_k415"
ev = json.load(open(f"{K}/data_big/eval_wells.json"))
HOLD = ev["hold"]; OLD40 = set(ev["report"]["hold_old40"])
b12 = pd.read_csv(f"{K}/data/train_curves_b12.csv").set_index("id")
sol = b12.loc[HOLD, ["curves", "zone"]].reset_index()

PAIRS = {  # name: (variant in big run, variant in small run)
    "refit window avg 0.4": ("sections, all candidates + refit window avg 0.4",) * 2,
    "select thr p2 0.3": ("sections, select thr p2 0.3",) * 2,
    "best select by tune": ("sections, select epq p2 (1.25, 1.0)", "sections, select epq p1 (0.5, 0.0)"),
}

def per_well(run, idx):
    C = pickle.load(open(f"{K}/eval/{run}/curves.pkl", "rb"))["curves"]
    out = {}
    for name, vs in PAIRS.items():
        sub = pd.DataFrame({"id": HOLD, "curves": [C[vs[idx]][w] for w in HOLD]})
        out[name] = metric.score_per_well(sol, sub, "id")
    del C; gc.collect()
    return out

big, small = per_well("big", 0), per_well("small", 1)
rng = np.random.default_rng(0)
rows = []
for name in PAIRS:
    ws = [w for w in HOLD if big[name][w] is not None]
    d = np.array([big[name][w] - small[name][w] for w in ws])
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    for sub_name, mask in (("hold120", np.ones(len(ws), bool)), ("old40", np.array([w in OLD40 for w in ws])), ("new80", np.array([w not in OLD40 for w in ws]))):
        dd = d[mask]
        rows.append(dict(variant=name, set=sub_name, n=len(dd), big=np.mean([big[name][w] for w, m in zip(ws, mask) if m]),
                         small=np.mean([small[name][w] for w, m in zip(ws, mask) if m]), diff=dd.mean(),
                         better=int((dd > 1e-9).sum()), worse=int((dd < -1e-9).sum()), same=int((np.abs(dd) <= 1e-9).sum())))
    rows[-3].update(ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), p_le0=float((boot <= 0).mean()))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(4).to_string(index=False))
pickle.dump({"big": big, "small": small}, open(f"{K}/eval/paired_per_well.pkl", "wb"))
