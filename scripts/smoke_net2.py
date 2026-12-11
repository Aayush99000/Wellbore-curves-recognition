"""Smoke test of rogii.net2 on synthetic crops (no competition data): shards -> CropData (augmentations) -> Net2
forward / backward with net2_loss -> embedding_maps2 on a tall synthetic scan -> the vendored graph + ranked filter.

    python scripts/smoke_net2.py --tmp /path/to/tmp            (GPU if available)
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import embed as EM, net2 as N2  # noqa: E402


def synth_scan(h, w, n, rng):
    """White scan with a faint grid and n wiggly coloured curves; ids map (1..n)."""
    img = np.full((h, w, 3), 255, np.uint8)
    img[::50, :] = 215
    img[:, ::100] = 215
    ids = np.zeros((h, w), np.uint8)
    ys = np.arange(h)
    for k in range(n):
        x = rng.uniform(50, w - 50) + np.cumsum(rng.normal(0, 0.6, h))
        x = np.clip(x, 2, w - 3)
        col = tuple(int(c) for c in rng.integers(0, 200, 3))
        pts = np.column_stack([x, ys]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, col, 2)
        cv2.polylines(ids, [pts], False, k + 1, 2)
    return img, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    folder = os.path.join(a.tmp, "crops")
    os.makedirs(folder, exist_ok=True)
    idx = os.path.join(folder, "index.csv")
    if os.path.exists(idx):
        os.remove(idx)
    wr = N2.ShardWriter(folder, "t", idx)
    for c in range(24):
        img, ids = synth_scan(1536, 1024, int(rng.integers(1, 12)), rng)
        ids[N2.shared_ink(ids)] = N2.SHARED
        valid = np.ones((1536, 1024), bool)
        valid[:200] = False
        n_inst = len(np.setdiff1d(np.unique(ids), [0, N2.SHARED]))
        wr.add({"img": N2._png(img), "inst": N2._png(ids), "valid": N2._png(valid.astype(np.uint8) * 255)},
               {"id": f"w{c % 6}", "batch": "b01", "split": "val" if c < 4 else "train", "n_inst": n_inst})
    wr.close()
    index = N2.read_index(folder)
    print("index", index.shape, index["n_inst"].tolist()[:10], flush=True)
    ds = N2.CropData(folder, index, h=768, w=1024, augment=True, p_cross=1.0, p_faint=1.0)
    for i in range(4):
        x, inst, valid = ds[i]
        print("item", x.shape, x.dtype, inst.shape, inst.dtype, valid.dtype, "ids", torch.unique(inst).tolist()[:12],
              flush=True)
    w = N2.sample_weights(index)
    print("weights", np.round(w[:8], 3), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability() if dev == "cuda" else (0, 0)
    dt = torch.bfloat16 if cap[0] >= 8 else torch.float16
    net = N2.build_net2({}, pretrained=True).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda") if dt == torch.float16 else None
    dl = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=4, shuffle=True)
    t0, n = None, 0
    for step, (img, inst, valid) in enumerate(dl):
        if step == 2:
            torch.cuda.synchronize()
            t0 = time.time()
        x = img.to(dev).permute(0, 3, 1, 2).float().div_(255).contiguous(memory_format=torch.channels_last)
        inst, valid = inst.to(dev), valid.to(dev)
        with torch.autocast("cuda", dtype=dt):
            fg, emb = net(x)
        loss, parts = N2.net2_loss(fg, emb, x.float(), inst, valid)
        opt.zero_grad()
        if scaler:
            scaler.scale(loss).backward(); scaler.unscale_(opt)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if scaler:
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        print(f"step {step} loss {float(loss):.4f} {parts} fg {tuple(fg.shape)} emb {tuple(emb.shape)} "
              f"norm {float(emb.norm(dim=1).mean()):.3f}", flush=True)
        n += 1
        if step + 1 >= a.steps:
            break
    torch.cuda.synchronize()
    print(f"train step {(time.time() - t0) / max(n - 2, 1):.3f} s (batch 4 x 768 x 1024), peak mem "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    net.eval()
    scan, ids = synth_scan(5000, 1700, 6, rng)
    t1 = time.time()
    prob, feats = N2.embedding_maps2(net, scan, dev)
    torch.cuda.synchronize()
    print(f"maps {prob.shape} {prob.dtype} max {prob.max()} | pixels >= 0.3: {len(feats[0])} emb {feats[2].shape} "
          f"{feats[2].dtype} | {time.time() - t1:.1f} s", flush=True)
    prob = np.where(ids > 0, 230, 5).astype(np.uint8)          # untrained net: use the truth as probability
    ys, xs = np.nonzero(prob >= 77)
    e = np.zeros((len(ys), 16), np.float16)
    e[np.arange(len(ys)), ids[ys, xs] % 16] = 1
    raw = EM.raw_curves(prob, (ys.astype(np.int32), xs.astype(np.int32), e), {"THR": 128, "EMB_T": 0.5, "GAP_EMB_T": 0.6})
    kept = EM.ranked_filter(raw, prob)
    print(f"graph on 16-d one-hot embeddings: {len(raw)} raw curves, {len(kept)} kept (6 truth curves)", flush=True)
    print("SMOKE OK", flush=True)


if __name__ == "__main__":
    main()
