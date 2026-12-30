"""Checks of rogii.qcurve.

  --synthetic   unit tests on made-up curves (targets, decoder, stitching, matching, loss, a tiny model's forward /
                backward); CPU, no competition data
  --oracle      ground truth of batch-12 wells -> targets -> perfect logits -> decode -> official-style score
                (rogii.evaluate); sweeps the decoder's registration shift. Needs --root (curves CSV + scans for H)

    python scripts/test_qcurve.py --synthetic
    python scripts/test_qcurve.py --oracle --root /scratch/katoch.aa/rogii_m/data --procs 16
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii.qcurve import decode as QD, targets as QT  # noqa: E402


def synth_curves():
    ys = np.arange(0, 1100, 7, dtype=float)
    a = np.column_stack([np.full_like(ys, 100.0), ys])                      # straight
    b = a.copy()                                                            # coincident with a
    c = np.column_stack([300 + 0.2 * ys, ys])                               # slanted
    d = np.column_stack([500 + 40 * np.sin(ys / 80), ys])                   # wavy
    e = [np.column_stack([np.full(40, 700.0), np.arange(0, 400, 10.0)]),    # one curve, two pieces (gap)
         np.column_stack([np.full(40, 700.0), np.arange(600, 1000, 10.0)])]
    return [[a], [b], [c], [d], e]


def test_targets_decode():
    curves = synth_curves()
    t = QT.strip_targets(curves, [[0, 0, 900, 2000]], 0, 1024, 900)
    assert t["lohi"].shape[0] == 5, t["lohi"].shape
    assert t["zone"].shape == (512, QT.pad32(900) // 2)
    assert not t["ignore"].any()
    m = QT.raster(t["lohi"], t["zone"].shape[1])
    assert (m[0] == m[1]).all(), "coincident curves must give identical, separate targets"
    logits = np.where(m, 6.0, -6.0).astype(np.float32)
    for k, pieces in enumerate(curves):
        y, x, _, _ = QD.mask_to_rows(logits[k])
        gt = np.concatenate([QT.densify(p) for p in pieces])
        ok = (gt[:, 1] >= 0) & (gt[:, 1] < 1024)
        gx = np.interp(y, gt[ok, 1], gt[ok, 0])
        err = np.abs(x - gx)
        if k == 4:                     # the gap rows of curve e are absent; interp is meaningless there
            err = err[(y < 395) | (y > 605)]
        assert err.max() <= 2.0, (k, err.max())
        print(f"  curve {k}: rows {len(y)}, |dx| mean {err.mean():.2f} max {err.max():.2f}")
    cv = QD.rows_to_curves(*QD.mask_to_rows(logits[4]))
    y4, x4, l4, r4 = QD.mask_to_rows(logits[3])
    assert len(QD.rows_to_curves(y4, x4, l4, r4, wide=4.0)) == 1
    assert len(cv) == 1 and len(cv[0]) == 2, "gap must give one curve of two pieces"
    y = np.arange(0, 200, 2.0)
    x = np.where(y < 100, 50.0, 200.0)
    assert len(QD.rows_to_curves(y, x)) == 2, "a > 64 px jump must cut the curve"
    print("  targets / decode ok")


def test_stitch():
    w0 = [(0.9, [np.array([[10.0, 1500], [11, 1599]])])]
    w1 = [(0.8, [np.array([[12.0, 1601], [13, 1800]])]), (0.7, [np.array([[400.0, 1601], [400, 1700]])])]
    out = QD.stitch([w0, w1])
    assert len(out) == 2, out
    assert len(out[0][1]) == 1 and len(out[0][1][0]) == 4
    print("  stitch ok")


def test_sampler():
    """BudgetSampler must yield even when the whole set is smaller than one batch (the --overfit case)."""
    import itertools
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_qcurve import BudgetSampler
    for n, w in [(2, 909), (1, 909), (500, 3000)]:
        bs = list(itertools.islice(iter(BudgetSampler([w] * n, 1024, 4 * 1024 * 1728, 12)), 5))
        cap = min(12, int(4 * 1728 // (((w + 31) // 32) * 32)) or 1)
        assert len(bs) == 5 and all(1 <= len(b) <= max(cap, 1) for b in bs), (n, w, [len(b) for b in bs])
    print("  sampler ok")


def test_loss_and_model():
    import torch
    from rogii.qcurve import loss as QL, model as QM
    torch.manual_seed(0)
    curves = synth_curves()
    t = QT.strip_targets(curves, [[0, 0, 900, 2000]], 0, 256, 900)
    h2, w2 = t["zone"].shape
    tg = QL.to_device(t, "cpu")
    tm = QL.raster(tg["lohi"], w2)
    Q = 12
    perm = torch.randperm(Q)[:len(tm)]
    masks = torch.full((1, Q, h2, w2), -6.0)
    masks[0, perm] = tm * 12 - 6
    logits = torch.full((1, Q), -4.0)
    logits[0, perm] = 4.0
    qi, ti = QL.match(masks[0], logits[0], tm, tg["zone"])
    assert len(qi) == len(tm) and all(torch.equal(masks[0, q] > 0, tm[t] > 0) for q, t in zip(qi, ti)), "matching"
    good = {"masks": masks, "logits": logits, "qual": torch.zeros(1, Q), "sem": tm.amax(0)[None, None] * 12 - 6}
    bad = {"masks": torch.randn(1, Q, h2, w2), "logits": torch.zeros(1, Q), "qual": torch.zeros(1, Q),
           "sem": torch.randn(1, 1, h2, w2)}
    lg, pg = QL.set_loss(good, [tg])
    lb, pb = QL.set_loss(bad, [tg])
    print(f"  loss perfect {float(lg):.3f} {pg}\n  loss random  {float(lb):.3f}")
    assert float(lg) < 0.25 * float(lb)
    net = QM.build({"backbone": "convnext_atto", "queries": 8, "dec_layers": 3, "enc_layers": 1, "d": 64,
                    "heads": 4, "ffn": 128, "vgru": True}, pretrained=False)
    img = torch.randint(0, 255, (1, 3, 256, QT.pad32(900)), dtype=torch.uint8)
    out = net(img)
    assert out["masks"].shape == (1, 8, 128, QT.pad32(900) // 2) and len(out["aux"]) == 3, out["masks"].shape
    t2 = QT.strip_targets(curves, [[0, 0, 900, 2000]], 0, 256, 900)
    loss, parts = QL.set_loss(out, [QL.to_device(t2, "cpu")])
    loss.backward()
    nz = sum(int(p.grad is not None and p.grad.abs().sum() > 0) for p in net.parameters())
    print(f"  tiny model: loss {float(loss):.3f}, params with grad {nz}/{len(list(net.parameters()))}")
    print("  loss / model ok")


def _oracle_well(args):
    from rogii import data as D, evaluate as E
    wid, curves_json, zone, H, W, variants = args
    curves = D.parse_curves(curves_json)
    rects = D.parse_zone(zone)
    res = {}
    for name, kw in variants.items():
        pred = QD.oracle_curves(curves, rects, H, W, **kw)
        pred = [[np.rint(p) for p in pc] for pc in pred]                   # submissions are integer pixels
        win = E.breakdown_well(curves, pred, zone, wid=wid)
        win = win[win["has_gt"]]
        res[name] = (float(win["score"].mean()) if len(win) else np.nan, len(pred))
    return wid, res


def run_oracle(a):
    import pandas as pd
    from rogii import data as D
    ev = json.load(open(os.path.join(a.root, "eval_wells.json")))
    wells = ev["tune"] + ev["hold"]
    z = pd.read_csv(os.path.join(a.root, "train_curves_b12.csv"), dtype={"id": str})
    z = z[z["id"].isin(wells)]
    variants = {"centre": {}, "centre_nojump": {"max_jump": 1e9}, "stroke4": {"wide": 4.0},
                "stroke2": {"wide": 2.0}, "stroke4_nojump": {"wide": 4.0, "max_jump": 1e9},
                "stroke4_sx-0.5": {"wide": 4.0, "sx": -0.5}, "stroke4_sy+0.5": {"wide": 4.0, "sy": 0.5}}
    jobs = []
    for wid, c, zone in zip(z["id"], z["curves"], z["zone"]):
        p = os.path.join(a.root, f"train_images_b12/{wid}.tif")
        W, H = D.image_size(p)
        jobs.append((wid, c, zone, H, W, variants))
    t0 = time.time()
    rows = []
    with mp.get_context("fork").Pool(a.procs) as pool:
        for k, (wid, res) in enumerate(pool.imap_unordered(_oracle_well, jobs)):
            rows.append({"id": wid, **{k: v[0] for k, v in res.items()},
                         **{f"n_{k}": v[1] for k, v in res.items()}})
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(jobs)} wells {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    print(df.drop(columns=["id"]).mean().round(4).to_string())
    print("  worst wells (stroke4):", df.nsmallest(6, "stroke4")[["id", "centre", "stroke4", "n_stroke4"]]
          .round(3).to_dict("records"))
    print(f"  over 300 curves (stroke4): {(df['n_stroke4'] > 300).sum()} wells")
    df.to_csv(os.path.join(a.root, "qcurve_oracle.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--root")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.synthetic:
        test_targets_decode()
        test_stitch()
        test_sampler()
        test_loss_and_model()
    if a.oracle:
        run_oracle(a)


if __name__ == "__main__":
    main()
