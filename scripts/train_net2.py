"""Resumable training of the net2 foreground + embedding model (rogii.net2) on the crops of scripts/prep_net2.py.

One process, one GPU, AMP (bf16 on Ampere+, fp16 + GradScaler on V100 / T4), EMA of the weights, gradient clipping,
AdamW with warm-up and cosine decay over --steps. Two stages: --crop-h rows (batch --batch) until --stage2-from, then
--crop-h2 rows (batch --batch2). Crops with >= 6 curves are drawn --crowd-share of the time.

`out/last.pt` (model, EMA, optimizer, scaler, step) is written every --save-every steps and when --max-minutes is
reached, so a chain of short jobs (`sbatch --dependency=afterany:...`) continues with --resume; `out/ema_XXXXX.pt`
(EMA weights only) every --keep-every steps; `out/log.csv` has the losses and the crop-validation metrics.

    python scripts/train_net2.py --data .../crops --out .../runs/m01 --steps 20000 --resume --max-minutes 110

v2 (Kaggle): `torchrun --nproc_per_node 2 scripts/train_net2.py ...` trains data-parallel (DDP, one process per GPU,
--batch per GPU; rank 0 validates and saves); --data takes several crop folders separated by commas (one per crop
notebook); --flux adds the DeepFlux offset head (crops need the "center" part) with weight --w-flux; --grad-ckpt
checkpoints the encoder stages (less memory); --init-from starts from another run's weights (not its optimizer).

v3: --v3 --polys PREFIX adds the native-resolution refinement stage and the count head (curves within ~1.5 px) and
trains on labels redrawn from the curves' polylines (`net2.curve_targets` / `v3_targets`: an embedding id on every
ink pixel, a second push tier --w-near2 for centerlines within --near2-px); --init-from a v2 checkpoint copies its
weights (a narrower embedding head goes into the first rows of the new one, `net2.adapt_state`).
"""
import argparse
import copy
import math
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # validation crops fragment the cache
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import net2 as N2  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="crops folder (index.csv + shards)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop-h", type=int, default=768)
    ap.add_argument("--crop-w", type=int, default=1024)
    ap.add_argument("--stage2-from", type=int, default=0, help="step from which --crop-h2 / --batch2 apply (0 = never)")
    ap.add_argument("--crop-h2", type=int, default=1536)
    ap.add_argument("--batch2", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--keep-every", type=int, default=5000)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-crops", type=int, default=96)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-minutes", type=float, default=0, help="save and stop after this many minutes (0 = no limit)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--backbone", default="convnext_base.fb_in22k_ft_in1k_384")
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--no-chroma", action="store_true")
    ap.add_argument("--no-gru", action="store_true")
    ap.add_argument("--crowd-share", type=float, default=0.5)
    ap.add_argument("--pos-weight", type=float, default=3.0)
    ap.add_argument("--w-hard", type=float, default=0.5)
    ap.add_argument("--w-emb", type=float, default=1.0)
    ap.add_argument("--dv", type=float, default=0.15)
    ap.add_argument("--dd", type=float, default=0.85)
    ap.add_argument("--w-near", type=float, default=3.0)
    ap.add_argument("--near-px", type=int, default=24, help="curve pairs this close get --w-near x the push weight")
    ap.add_argument("--p-cross", type=float, default=0.25)
    ap.add_argument("--p-faint", type=float, default=0.15)
    ap.add_argument("--channels-last", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0, help="time this many steps, print speed / memory and exit")
    ap.add_argument("--flux", action="store_true", help="DeepFlux offset head (needs crops with a 'center' part)")
    ap.add_argument("--w-flux", type=float, default=0.5)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing of the encoder stages")
    ap.add_argument("--init-from", default="", help="checkpoint whose (non-EMA) weights start a new run")
    ap.add_argument("--v3", action="store_true", help="v3: native-resolution refinement + count head; labels from the "
                    "curves' polylines (--polys)")
    ap.add_argument("--polys", default="", help="prefix of net2.polys_write files (v3 labels)")
    ap.add_argument("--w-cnt", type=float, default=0.5)
    ap.add_argument("--w-near2", type=float, default=10.0)
    ap.add_argument("--near2-px", type=int, default=4, help="curve pairs whose centerlines come this close (v3) get "
                    "--w-near2 x the push weight")
    ap.add_argument("--max-px", type=int, default=16384, help="embedding-loss pixels sampled per crop")
    return ap.parse_args()


def read_crops(folders):
    """index.csv of one or more crop folders, shard paths made absolute (CropData joins '' + path)."""
    parts = []
    for f in [f for f in folders.split(",") if f.strip()]:
        df = N2.read_index(f)
        df["shard"] = [os.path.join(f, s) for s in df["shard"]]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def lr_factor(step, a):
    if step < a.warmup:
        return (step + 1) / a.warmup
    t = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))


def make_loader(a, train, step, stage2, rank=0):
    h, b = (a.crop_h2, a.batch2) if stage2 else (a.crop_h, a.batch)
    ds = N2.CropData("", train, h=h, w=a.crop_w, augment=True, p_cross=a.p_cross, p_faint=a.p_faint, flux=a.flux,
                     polys=POLYS[0])
    g = torch.Generator().manual_seed(a.seed * 1_000_003 + step + 7919 * rank)
    n = max(1, a.steps - step) * b
    sampler = WeightedRandomSampler(torch.as_tensor(N2.sample_weights(train, crowd_share=a.crowd_share)), n,
                                    replacement=True, generator=g)

    def init(wid):
        info = torch.utils.data.get_worker_info()
        info.dataset.rng = np.random.default_rng([a.seed, step, wid, rank])

    return DataLoader(ds, batch_size=b, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True,
                      worker_init_fn=init, persistent_workers=False, prefetch_factor=4)


POLYS = [None]          # v3: net2.Polys, set in main before the loaders fork


def unpack(rest, v3, flux):
    """(eid, cnt, cid, flux target) from the extra batch tensors (None where absent)."""
    if v3:
        return rest[0], rest[1], rest[2], (rest[3] if flux else None)
    return None, None, None, (rest[0] if flux else None)


def to_dev(img, inst, valid, dev, cl, *rest):
    x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    if cl:
        x = x.contiguous(memory_format=torch.channels_last)
    return (x, inst.to(dev, non_blocking=True), valid.to(dev, non_blocking=True)) + \
        tuple(r.to(dev, non_blocking=True) for r in rest)


@torch.no_grad()
def validate(net, val_batches, dev, amp_dt, cl, v3=False, flux=False):
    net.eval()
    tp = fp = fn = 0
    same, diff, near, fl = [], [], [], []
    c_ok = c_n = c2_ok = c2_n = 0
    for batch in val_batches:
        x, inst, valid, *rest = to_dev(*batch[:3], dev, cl, *batch[3:])
        with torch.autocast("cuda", dtype=amp_dt):
            out = net(x)
        fg, emb, off, cl_ = N2.split_out(net, out)
        _, cnt_t, _, ft = unpack(rest, v3, flux)
        if cl_ is not None and cnt_t is not None:
            m = (inst > 0) & valid
            pc, tc = cl_.float().argmax(1)[m], cnt_t.long().clamp(max=N2.CNT_MAX)[m]
            c_ok += int((pc == tc).sum()); c_n += int(m.sum())
            c2_ok += int(((pc >= 2) & (tc >= 2)).sum()); c2_n += int((tc >= 2).sum())
        if ft is not None and off is not None:
            t, o = ft, off.float() * N2.FLUX_R
            m = (t[:, 0] != N2.FLUX_NONE) & valid & (torch.sigmoid(fg[:, 0].float()) >= 0.5)
            if m.any():
                fl.append(((o.permute(0, 2, 3, 1)[m] - t.float().permute(0, 2, 3, 1)[m]).norm(dim=1)).mean().item())
        p = torch.sigmoid(fg[:, 0].float()) >= 0.5
        y = inst > 0
        tp += int((p & y & valid).sum()); fp += int((p & ~y & valid).sum()); fn += int((~p & y & valid).sum())
        for b in range(len(inst)):
            lab = inst[b]
            m = (lab > 0) & (lab < N2.SHARED) & valid[b]
            if m.sum() < 50:
                continue
            u, inv = torch.unique(lab[m], return_inverse=True)
            e = emb[b][:, m].float()
            cnt = torch.bincount(inv, minlength=len(u)).float()
            mu = torch.zeros(e.shape[0], len(u), device=dev).index_add_(1, inv, e) / cnt
            same.append((e - mu[:, inv]).norm(dim=0).quantile(0.9).item())
            if len(u) > 1:
                dm = torch.cdist(mu.T, mu.T)
                off = ~torch.eye(len(u), dtype=torch.bool, device=dev)
                diff.append(dm[off].min().item())
                nr = N2._near_pairs(lab.long(), u.long())
                if (nr & off).any():
                    near.append(dm[nr & off].min().item())
    net.train()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"val_prec": pr, "val_rec": rc, "val_f1": 2 * pr * rc / max(pr + rc, 1e-9),
            "val_same_p90": float(np.median(same)) if same else np.nan,
            "val_diff_min": float(np.median(diff)) if diff else np.nan,
            "val_near_min": float(np.median(near)) if near else np.nan,
            "val_near_lt05": float(np.mean(np.asarray(near) < 0.5)) if near else np.nan,
            "val_flux_px": float(np.mean(fl)) if fl else np.nan,
            "val_cnt_acc": c_ok / c_n if c_n else np.nan, "val_cnt_rec2": c2_ok / c2_n if c2_n else np.nan}


def save(path, net, ema, opt, scaler, step, cfg, a):
    tmp = path + ".tmp"
    net = net.module if hasattr(net, "module") else net
    torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None, "step": step, "cfg": cfg,
                "args": vars(a)}, tmp)
    os.replace(tmp, path)


def main():
    a = parse()
    t_start = time.time()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
    main0 = rank == 0
    dev = f"cuda:{local}"
    os.makedirs(a.out, exist_ok=True)
    cap = torch.cuda.get_device_capability()
    amp_dt = torch.bfloat16 if cap[0] >= 8 else torch.float16
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    cfg = {"backbone": a.backbone, "emb_dim": a.emb_dim, "chroma": not a.no_chroma, "gru": not a.no_gru,
           "flux": bool(a.flux), "refine": bool(a.v3), "count": bool(a.v3)}
    last = os.path.join(a.out, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=False) if a.resume and os.path.exists(last) else None
    init = None
    if ck is None and a.init_from:
        init = torch.load(a.init_from, map_location="cpu", weights_only=False)
    if world > 1 and not main0:
        dist.barrier()                          # rank 0 fetches the pretrained weights into the cache first
    net = N2.build_net2(ck["cfg"] if ck else cfg, pretrained=ck is None and init is None).to(dev)
    if world > 1 and main0:
        dist.barrier()
    if init is not None:
        sd = init.get("model") or init["ema"]
        miss = net.load_state_dict(N2.adapt_state(sd, net), strict=False)
        if main0:
            print(f"init from {a.init_from} (step {init.get('step')}): {miss}", flush=True)
        del init
    if a.grad_ckpt:
        net.encoder.set_grad_checkpointing(True)
    if a.channels_last:
        net = net.to(memory_format=torch.channels_last)
    enc = [p for n, p in net.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("encoder.")]
    groups = []
    for ps, lr in ((enc, a.lr_enc), (rest, a.lr)):
        groups.append({"params": [p for p in ps if p.ndim > 1], "lr": lr, "base_lr": lr, "weight_decay": a.wd})
        groups.append({"params": [p for p in ps if p.ndim <= 1], "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda") if amp_dt == torch.float16 else None
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    step = 0
    if ck:
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step = int(ck["step"])
        cfg = ck["cfg"]
        del ck
    a.flux = bool(cfg.get("flux", False))
    v3 = bool(cfg.get("count", False))
    if v3:
        assert a.polys, "v3 needs --polys"
        POLYS[0] = N2.Polys(a.polys)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else net
    if main0:
        print(f"device {torch.cuda.get_device_name(0)} x {world} cap {cap} amp {amp_dt} | params "
              f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M | step {step} / {a.steps} | cfg {cfg}", flush=True)
    if step >= a.steps:
        if main0:
            print("already finished", flush=True)
        return

    index = read_crops(a.data)
    train, val = index[index["split"] == "train"].reset_index(drop=True), index[index["split"] == "val"]
    if main0:
        print(f"crops: train {len(train)} from {train['id'].nunique()} wells (>= 6 curves: "
              f"{(train['n_inst'] >= 6).mean():.3f}), val {len(val)} from {val['id'].nunique()} wells", flush=True)
        vsel = val.sample(min(a.val_crops, len(val)), random_state=0).reset_index(drop=True)
        vds = N2.CropData("", vsel, h=a.crop_h, w=a.crop_w, augment=False, flux=a.flux, polys=POLYS[0])
        val_batches = list(DataLoader(vds, batch_size=4, num_workers=2))

    stage2 = bool(a.stage2_from) and step >= a.stage2_from
    loader = make_loader(a, train, step, stage2, rank)
    it = iter(loader)
    log_p = os.path.join(a.out, "log.csv")
    acc, n_acc, t_log, t_data = {}, 0, time.time(), 0.0
    model.train()

    def agree(flag):
        """True on every rank if it is true on any rank (keeps the ranks in step)."""
        if world == 1:
            return bool(flag)
        t = torch.tensor([1.0 if flag else 0.0], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item() > 0)

    while step < a.steps:
        if a.stage2_from and not stage2 and step >= a.stage2_from:
            stage2 = True
            loader = make_loader(a, train, step, stage2, rank)
            it = iter(loader)
            if main0:
                print(f"step {step}: stage 2 ({a.crop_h2} rows, batch {a.batch2})", flush=True)
        t0 = time.time()
        batch = next(it)
        x, inst, valid, *rest = to_dev(*batch[:3], dev, a.channels_last, *batch[3:])
        t_data += time.time() - t0
        f = lr_factor(step, a)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        with torch.autocast("cuda", dtype=amp_dt):
            out = model(x)
        fg, emb, off, cl_ = N2.split_out(net, out)
        eid, cnt_t, cid, ft = unpack(rest, v3, a.flux)
        kw = dict(eid=eid, cid=cid, w_near2=a.w_near2, near2_px=a.near2_px) if v3 else {}
        loss, parts = N2.net2_loss(fg, emb, x.float(), inst, valid, pos_weight=a.pos_weight, w_hard=a.w_hard,
                                   w_emb=a.w_emb, dv=a.dv, dd=a.dd, w_near=a.w_near, near_px=a.near_px,
                                   max_px=a.max_px, **kw)
        if a.flux:
            lf = N2.flux_loss(off, ft, valid)
            loss = loss + a.w_flux * lf
            parts["flux"] = float(lf.detach())
        if v3:
            lc = N2.count_loss(cl_, cnt_t, inst, valid)
            loss = loss + a.w_cnt * lc
            parts["cnt"] = float(lc.detach())
        if agree(not torch.isfinite(loss)):
            if main0:
                print(f"step {step}: non-finite loss {parts}, batch skipped", flush=True)
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            ep, np_ = [p for p in ema.parameters()], [p for p in net.parameters()]
            torch._foreach_lerp_(ep, np_, 1 - d)
        step += 1
        for k, v in {**parts, "loss": float(loss.detach()), "gnorm": float(gn)}.items():
            acc[k] = acc.get(k, 0.0) + v
        n_acc += 1
        if a.bench and step == a.bench + 5:
            torch.cuda.synchronize()
            bench0 = (time.time(), step)
        if a.bench and step >= a.bench * 2 + 5:
            torch.cuda.synchronize()
            dt = (time.time() - bench0[0]) / (step - bench0[1])
            if main0:
                print(f"BENCH {torch.cuda.get_device_name(0)} x {world}: {dt:.3f} s/step (batch {a.batch} x {world} x "
                      f"{a.crop_h}x{a.crop_w}), data wait {t_data / step:.3f} s/step, peak mem "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, 10k steps = {10000 * dt / 3600:.1f} h",
                      flush=True)
            break
        if main0 and (step % a.log_every == 0 or step == a.steps):
            dt = time.time() - t_log
            row = {"step": step, "lr": opt.param_groups[2]["lr"], **{k: v / n_acc for k, v in acc.items()},
                   "s_per_step": dt / n_acc, "data_s": t_data / n_acc,
                   "mem_gb": torch.cuda.max_memory_allocated() / 2**30, "minutes": (time.time() - t_start) / 60}
            if step % a.val_every == 0 or step == a.steps:
                row.update(validate(ema, val_batches, dev, amp_dt, a.channels_last, v3, a.flux))
                torch.cuda.empty_cache()
            pd.DataFrame([row]).to_csv(log_p, mode="a", header=not os.path.exists(log_p), index=False)
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        if step % a.log_every == 0:
            acc, n_acc, t_log, t_data = {}, 0, time.time(), 0.0
        timeout = agree(a.max_minutes and (time.time() - t_start) / 60 >= a.max_minutes) if a.max_minutes else False
        if main0 and (step % a.save_every == 0 or step == a.steps or timeout):
            save(last, net, ema, opt, scaler, step, cfg, a)
        if main0 and (step % a.keep_every == 0 or step == a.steps):
            torch.save({"ema": {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()},
                        "cfg": cfg, "step": step}, os.path.join(a.out, f"ema_{step:05d}.pt"))
        if timeout:
            if main0:
                print(f"time limit: saved at step {step}", flush=True)
            break
    else:
        if main0:
            print(f"finished {a.steps} steps in {(time.time() - t_start) / 60:.0f} min (this job)", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
