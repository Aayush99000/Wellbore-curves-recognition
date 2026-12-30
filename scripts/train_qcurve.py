"""Train the query model (rogii.qcurve) on full-width strips (scripts/prep_qcurve.py), one GPU, resumable.

Each sample = a random --crop-h-row window of a stored strip, full width (padded to a multiple of 32 with white),
targets built on the fly from the well's polylines (qcurve.targets.strip_targets). Batches are filled up to a pixel
budget (--px-budget) instead of a fixed size. AdamW (backbone x0.5 LR), warmup + cosine, bf16 autocast, gradient
clipping, EMA; `last.pt` every --save-every steps and at --max-minutes (chained Slurm jobs pass --resume).

    python scripts/train_qcurve.py --qdir /scratch/.../data/qcurve --out runs/q01 --steps 20000 --resume
    python scripts/train_qcurve.py --qdir ... --out runs/q_overfit --overfit 2 --steps 400     # sanity check
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import data as D, net2 as N2  # noqa: E402
from rogii.qcurve import loss as QL, model as QM, targets as QT  # noqa: E402


# ---------------------------------------------------------------- data

def cut_pieces(curves, y0, y1, margin=8):
    """Curves cut to rows [y0 - margin, y1 + margin] (pieces are non-decreasing in y)."""
    out = []
    for pieces in curves:
        keep = []
        for p in pieces:
            if len(p) == 0 or p[-1, 1] < y0 - margin or p[0, 1] > y1 + margin:
                continue
            i0 = max(int(np.searchsorted(p[:, 1], y0 - margin, side="left")) - 1, 0)
            i1 = min(int(np.searchsorted(p[:, 1], y1 + margin, side="right")) + 1, len(p))
            keep.append(np.asarray(p[i0:i1], np.float64))
        out.append(keep)
    return out


class StripData(Dataset):
    def __init__(self, folder, index, polys, wells, crop_h=1024, augment=True):
        self.folder, self.index = folder, index.reset_index(drop=True)
        self.polys, self.crop_h, self.augment = polys, crop_h, augment
        self.zone = dict(zip(wells["id"], wells["zone"]))
        self.fds = {}

    def __len__(self):
        return len(self.index)

    def _read(self, r):
        fd = self.fds.get(r["shard"])
        if fd is None:
            fd = self.fds[r["shard"]] = os.open(os.path.join(self.folder, r["shard"]), os.O_RDONLY)
        return N2._unpng(os.pread(fd, int(r["len_img"]), int(r["off_img"])), color=True)

    def __getitem__(self, i):
        rng = np.random.default_rng((i * 7919 + int(time.time() * 1e6)) % (2 ** 32)) if self.augment else \
            np.random.default_rng(i)
        r = self.index.iloc[i]
        img = self._read(r)
        H, W = img.shape[:2]
        h = min(self.crop_h, H)
        off = int(rng.integers(0, H - h + 1)) if self.augment else (H - h) // 2
        img = img[off:off + h]
        y0 = int(r["y0"]) + off
        curves = cut_pieces(self.polys.curves(r["id"]), y0, y0 + h)
        rects = D.parse_zone(self.zone[r["id"]]).copy()
        if self.augment and rng.random() < 0.5:                       # horizontal flip
            img = img[:, ::-1]
            curves = [[np.column_stack([W - 1 - p[:, 0], p[:, 1]]) for p in c] for c in curves]
            rects[:, [0, 2]] = W - 1 - rects[:, [2, 0]]
        if self.augment and rng.random() < 0.5:                       # vertical flip (about the crop)
            img = img[::-1]
            s = 2 * y0 + h - 1
            curves = [[np.column_stack([p[::-1, 0], s - p[::-1, 1]]) for p in c[::-1]] for c in curves]
            rects[:, [1, 3]] = s - rects[:, [3, 1]]
        img = np.ascontiguousarray(img)
        if self.augment:
            img = photometric(img, rng)
        if h < self.crop_h:                                           # short strip: pad rows with white
            img = np.vstack([img, np.full((self.crop_h - h, W, 3), 255, np.uint8)])
        t = QT.strip_targets(curves, rects, y0, self.crop_h, W)
        if h < self.crop_h:
            t["zone"][(h + 1) // 2:] = 0
        return img, t


def photometric(img, rng):
    if rng.random() < 0.5:
        img = img[:, :, rng.permutation(3)]
    if rng.random() < 0.5:
        g = rng.uniform(0.7, 1.4)
        lut = np.clip(255 * (np.arange(256) / 255) ** g, 0, 255).astype(np.uint8)
        img = cv2.LUT(np.ascontiguousarray(img), lut)
    if rng.random() < 0.08:
        img = np.repeat(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)[:, :, None], 3, 2)
    elif rng.random() < 0.05:
        g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
        img = np.repeat(np.where(g < 255 * rng.uniform(0.80, 0.95), 0, 255).astype(np.uint8)[:, :, None], 3, 2)
    return np.ascontiguousarray(img)


def collate(items):
    wp = max(QT.pad32(img.shape[1]) for img, _ in items)
    h = items[0][0].shape[0]
    x = np.full((len(items), h, wp, 3), 255, np.uint8)
    tg = []
    for k, (img, t) in enumerate(items):
        x[k, :, :img.shape[1]] = img
        z = np.zeros((t["zone"].shape[0], wp // 2), np.uint8)
        z[:, :t["zone"].shape[1]] = t["zone"]
        tg.append({**t, "zone": z})
    return torch.from_numpy(x).permute(0, 3, 1, 2), tg


class BudgetSampler(Sampler):
    """Endless batches of random strips, each filled while batch size x crop_h x max padded width <= budget."""

    def __init__(self, widths, crop_h, budget, max_bs, seed=0):
        self.wp = np.array([QT.pad32(int(w)) for w in widths])
        self.crop_h, self.budget, self.max_bs, self.seed = crop_h, budget, max_bs, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        batch, mw = [], 0                     # carried across passes: a pass may hold fewer strips than one batch
        while True:
            order = rng.permutation(len(self.wp))
            for i in order:
                nw = max(mw, self.wp[i])
                if batch and ((len(batch) + 1) * self.crop_h * nw > self.budget or len(batch) >= self.max_bs):
                    yield batch
                    batch, nw = [], self.wp[i]
                batch.append(int(i))
                mw = nw

    def __len__(self):
        return 10 ** 9


# ---------------------------------------------------------------- training

def lr_factor(step, warm, total, floor=0.01):
    if step < warm:
        return (step + 1) / warm
    t = min((step - warm) / max(total - warm, 1), 1.0)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def ema_update(ema, net, step):
    d = min(0.999, (1 + step) / (10 + step))
    for e, p in zip(ema.parameters(), net.parameters()):
        e.mul_(d).add_(p.detach(), alpha=1 - d)
    for e, b in zip(ema.buffers(), net.buffers()):
        e.copy_(b)


@torch.no_grad()
def validate(net, batches, dev):
    net.eval()
    tot, parts_sum, n, fs, cnt = 0.0, {}, 0, [], [0, 0, 0]
    for x, tg in batches:
        tgd = [QL.to_device(t, dev) for t in tg]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = net(x.to(dev, non_blocking=True))
        loss, parts = QL.set_loss(out, tgd)
        tot += float(loss)
        for k, v in parts.items():
            parts_sum[k] = parts_sum.get(k, 0) + v
        n += 1
        w2 = out["masks"].shape[-1]
        for b, t in enumerate(tgd):
            keep = ~t["ignore"]
            tm = QL.raster(t["lohi"][keep], w2)
            zone = t["zone"].float()
            prob = torch.sigmoid(out["logits"][b].float())
            sel = prob >= 0.5
            cnt[0] += int(keep.sum())
            cnt[1] += int(sel.sum())
            if len(tm) == 0:
                continue
            qi, ti = QL.match(out["masks"][b].float(), out["logits"][b].float(), tm, zone)
            f = QL.tol_f(out["masks"][b, qi].float(), tm[ti], zone)
            f = torch.where(sel[qi], f, torch.zeros_like(f))
            fs.append(f.cpu())
            cnt[2] += int((f >= 0.5).sum())
    net.train()
    f = torch.cat(fs) if fs else torch.zeros(1)
    res = {"val_loss": tot / max(n, 1), **{f"val_{k}": v / max(n, 1) for k, v in parts_sum.items()},
           "val_meanF": float(f.mean()), "val_gt": cnt[0], "val_pred": cnt[1], "val_tp": cnt[2]}
    tp = cnt[2]
    sum_f = float(f[f >= 0.5].sum())
    res["val_pq_like"] = sum_f / max(tp + 0.5 * (cnt[0] - tp) + 0.5 * (cnt[1] - tp), 1)
    return res


def save(path, net, ema, opt, step, cfg, a):
    tmp = path + ".tmp"
    torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                "cfg": cfg, "args": vars(a)}, tmp)
    os.replace(tmp, path)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qdir", required=True, help="prep_qcurve output: wells.csv, polys.*, strips/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}", help="JSON overrides of qcurve.model.DEFAULT")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--crop-h", type=int, default=1024)
    ap.add_argument("--px-budget", type=float, default=4 * 1024 * 1728)
    ap.add_argument("--max-bs", type=int, default=12)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-strips", type=int, default=48)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--snap-every", type=int, default=2000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overfit", type=int, default=0, help="train and validate on the first N strips, no augmentation")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    a = parse()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    wells = pd.read_csv(os.path.join(a.qdir, "wells.csv"), dtype={"id": str})
    idx = pd.read_csv(os.path.join(a.qdir, "strips", "index.csv"), dtype={"id": str})
    polys = N2.Polys(os.path.join(a.qdir, "polys"))
    folder = os.path.join(a.qdir, "strips")
    if a.overfit:
        tr = idx[idx["split"] == "train"].head(a.overfit)
        va = tr
    else:
        tr = idx[idx["split"] == "train"]
        va = idx[idx["split"] == "val"].sample(min(a.val_strips, int((idx["split"] == "val").sum())), random_state=0)
    print(f"strips train {len(tr)} ({tr['id'].nunique()} wells), val {len(va)}; device {dev} "
          f"{torch.cuda.get_device_name() if dev.type == 'cuda' else ''}", flush=True)
    ds = StripData(folder, tr, polys, wells, a.crop_h, augment=not a.overfit)
    dv = StripData(folder, va, polys, wells, a.crop_h, augment=False)

    cfg = {**QM.DEFAULT, **json.loads(a.cfg)}
    net = QM.build(cfg).to(dev).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.param_groups(a.lr, a.wd), betas=(0.9, 0.999))
    base_lrs = [g["lr"] for g in opt.param_groups]
    step = 0
    last = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    json.dump({"cfg": cfg, "args": vars(a)}, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    sampler = BudgetSampler(tr["w"].values, a.crop_h, a.px_budget, a.max_bs, seed=a.seed + step)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, collate_fn=collate, pin_memory=True,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    vb = list(DataLoader(dv, batch_sampler=[list(range(k, min(k + 2, len(dv)))) for k in range(0, len(dv), 2)],
                         num_workers=min(a.workers, 4), collate_fn=collate))
    log_p = os.path.join(a.out, "log.csv")
    t0, acc, nacc = time.time(), {}, 0
    net.train()
    for x, tg in dl:
        if step >= a.steps:
            break
        f = lr_factor(step, a.warmup, a.steps)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f
        x = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last)
        tgd = [QL.to_device(t, dev) for t in tg]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = net(x)
        loss, parts = QL.set_loss(out, tgd)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        opt.step()
        ema_update(ema, net, step)
        step += 1
        for k, v in {"loss": float(loss), "gnorm": gnorm, "bs": x.shape[0], "w": x.shape[-1], **parts}.items():
            acc[k] = acc.get(k, 0) + v
        nacc += 1
        if step % a.log_every == 0:
            row = {"step": step, "lr": opt.param_groups[-1]["lr"], **{k: v / nacc for k, v in acc.items()},
                   "s_per_step": (time.time() - t0) / nacc,
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0}
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            pd.DataFrame([row]).to_csv(log_p, mode="a", header=not os.path.exists(log_p), index=False)
            acc, nacc, t0 = {}, 0, time.time()
        if step % a.val_every == 0 or step == a.steps:
            res = validate(ema if not a.overfit else net, vb, dev)
            print("VAL step", step, " ".join(f"{k} {v:.4g}" for k, v in res.items()), flush=True)
            pd.DataFrame([{"step": step, **res}]).to_csv(os.path.join(a.out, "val.csv"), mode="a",
                                                          header=not os.path.exists(os.path.join(a.out, "val.csv")),
                                                          index=False)
        if step % a.save_every == 0 or step == a.steps:
            save(last, net, ema, opt, step, cfg, a)
        if step % a.snap_every == 0 or step == a.steps:
            torch.save({"ema": ema.state_dict(), "cfg": cfg, "step": step}, os.path.join(a.out, f"ema_{step}.pt"))
        if a.max_minutes and (time.time() - t_start) / 60 >= a.max_minutes:
            save(last, net, ema, opt, step, cfg, a)
            print(f"time limit at step {step}", flush=True)
            break
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
