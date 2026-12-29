"""Set loss of the query model (after the 1st-place loss: Hungarian matching on BCE + Dice - class probability;
matched masks get zone-masked BCE + Dice + a per-row softmax term; class BCE with no-object weight 0.5; quality
BCE to each matched mask's tolerance F; auxiliary semantic BCE + Dice; the same on every decoder layer).

Targets per image (from `targets.strip_targets`, as tensors): lohi long (N, h2, 2) (-1 = absent), ignore bool (N,),
zone float (h2, w2). Masks are compared only inside the zone.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

W = dict(match_bce=2.0, match_dice=5.0, match_cls=2.0, bce=2.0, dice=5.0, row=1.0, cls=2.0, noobj=0.5, qual=1.0,
         sem=1.0, neg_div=3.0, neg_add=50.0)


def raster(lohi, w2):
    """long (N, h2, 2) -> float (N, h2, w2) interval masks."""
    cols = torch.arange(w2, device=lohi.device)
    lo, hi = lohi[..., :1], lohi[..., 1:]
    return ((cols >= lo) & (cols <= hi) & (lo >= 0)).float()


def _pair_costs(z, cls, t, zone, w):
    """Cost matrix (Q, N) for one image: z (Q, HW) mask logits, cls (Q,), t (N, HW) targets, zone (HW,)."""
    z = z.float()
    npos = t.sum(1)                                              # (N,)
    pos = F.softplus(-z)                                         # loss of predicting 1 where target 1
    neg = F.softplus(z) * zone                                   # loss of predicting 0 where target 0 (in zone)
    c_pos = pos @ t.T / (npos + 1)[None]
    c_neg = (neg.sum(1, keepdim=True) - neg @ t.T) / (w["neg_div"] * npos + w["neg_add"])[None]
    s = torch.sigmoid(z) * zone
    dice = 1 - (2 * (s @ t.T) + 1) / (s.sum(1, keepdim=True) + npos[None] + 1)
    return w["match_bce"] * (c_pos + c_neg) + w["match_dice"] * dice - w["match_cls"] * torch.sigmoid(cls.float())[:, None]


@torch.no_grad()
def match(z, cls, t, zone, w=W):
    """Hungarian assignment -> (query indices, target indices) as long tensors."""
    if t.shape[0] == 0:
        e = torch.zeros(0, dtype=torch.long, device=z.device)
        return e, e
    c = _pair_costs(z.flatten(1), cls, t.flatten(1), zone.flatten(), w)
    qi, ti = linear_sum_assignment(c.cpu().numpy())
    return torch.as_tensor(qi, device=z.device), torch.as_tensor(ti, device=z.device)


def tol_f(zm, t, zone, tol=2):
    """Tolerance F of each predicted mask (logit > 0) vs its target, within `tol` cells: (M,) float."""
    p = ((zm > 0).float() * zone)[:, None]
    tt = (t * zone)[:, None]
    k = 2 * tol + 1
    pd = F.max_pool2d(p, k, 1, tol)
    td = F.max_pool2d(tt, k, 1, tol)
    prec = (p * td).sum((1, 2, 3)) / p.sum((1, 2, 3)).clamp_min(1)
    rec = (tt * pd).sum((1, 2, 3)) / tt.sum((1, 2, 3)).clamp_min(1)
    return 2 * prec * rec / (prec + rec).clamp_min(1e-6)


def _layer_loss(pred, tgts, w, with_qual):
    """Loss terms of one decoder layer's prediction, summed over the batch and divided by the instance count."""
    masks, logits, qual = pred["masks"], pred["logits"], pred["qual"]
    B, Q, h2, w2 = masks.shape
    tot = {k: masks.new_zeros(()) for k in ("bce", "dice", "row", "cls", "qual")}
    n_inst = 0
    for b in range(B):
        tg = tgts[b]
        zone = tg["zone"][:h2, :w2].float()
        t = raster(tg["lohi"], w2)[:, :h2]
        qi, ti = match(masks[b], logits[b], t, zone, w)
        ign = tg["ignore"][ti] if len(ti) else torch.zeros(0, dtype=torch.bool, device=masks.device)
        keep_q = qi[~ign]
        keep_t = ti[~ign]
        # class: 1 for matched (non-ignored), 0 for unmatched, weight 0 for queries matched to ignored curves
        tgt_c = torch.zeros(Q, device=masks.device)
        wt_c = torch.full((Q,), w["noobj"], device=masks.device)
        tgt_c[keep_q] = 1.0
        wt_c[keep_q] = 1.0
        wt_c[qi[ign]] = 0.0
        tot["cls"] = tot["cls"] + (F.binary_cross_entropy_with_logits(logits[b].float(), tgt_c, reduction="none")
                                   * wt_c).sum() / wt_c.sum().clamp_min(1)
        if len(keep_q) == 0:
            continue
        n_inst += len(keep_q)
        zm = masks[b, keep_q].float()                            # (M, h2, w2)
        tm = t[keep_t]
        npos = tm.sum((1, 2))
        lp = (F.softplus(-zm) * tm).sum((1, 2)) / (npos + 1)
        ln = (F.softplus(zm) * zone * (1 - tm)).sum((1, 2)) / (w["neg_div"] * npos + w["neg_add"])
        tot["bce"] = tot["bce"] + (lp + ln).sum()
        s = torch.sigmoid(zm) * zone
        tot["dice"] = tot["dice"] + (1 - (2 * (s * tm).sum((1, 2)) + 1) / (s.sum((1, 2)) + npos + 1)).sum()
        # row term: per row where the curve is present, the column softmax (inside the zone) puts mass on the curve
        zl = zm.masked_fill(zone[None] <= 0, -1e4)
        lse_all = torch.logsumexp(zl, -1)
        lse_pos = torch.logsumexp(zl.masked_fill(tm <= 0, -1e4), -1)
        rows = (tm * zone).amax(-1) > 0
        tot["row"] = tot["row"] + ((lse_all - lse_pos) * rows).sum((1,)).div(rows.sum(1).clamp_min(1)).sum()
        if with_qual:
            f = tol_f(zm.detach(), tm, zone)
            tot["qual"] = tot["qual"] + F.binary_cross_entropy_with_logits(qual[b, keep_q].float(), f,
                                                                           reduction="sum")
    n = max(n_inst, 1)
    return {"bce": tot["bce"] / n, "dice": tot["dice"] / n, "row": tot["row"] / n, "cls": tot["cls"] / B,
            "qual": tot["qual"] / n}, n_inst


def sem_loss(sem, tgts, w2):
    """Auxiliary foreground: union of all target masks, BCE + Dice inside the zone."""
    tot = sem.new_zeros(())
    B, _, h2, _ = sem.shape
    for b in range(B):
        tg = tgts[b]
        zone = tg["zone"][:h2, :w2].float()
        t = raster(tg["lohi"], w2)[:, :h2].amax(0) if len(tg["lohi"]) else torch.zeros_like(zone)
        z = sem[b, 0].float()
        bce = (F.binary_cross_entropy_with_logits(z, t, reduction="none") * zone).sum() / zone.sum().clamp_min(1)
        s = torch.sigmoid(z) * zone
        dice = 1 - (2 * (s * t).sum() + 1) / (s.sum() + (t * zone).sum() + 1)
        tot = tot + bce + dice
    return tot / B


def set_loss(out, tgts, w=W):
    """Total loss and its parts (floats) of a model output (`model.CurveFormer.forward`) for a batch of targets."""
    layers = [out] + list(out.get("aux", []))
    parts = {k: 0.0 for k in ("bce", "dice", "row", "cls", "qual")}
    total = out["masks"].new_zeros(())
    n_last = 0
    for i, pred in enumerate(layers):
        terms, n = _layer_loss(pred, tgts, w, with_qual=(i == 0))
        if i == 0:
            n_last = n
        layer_total = sum(w[k] * v for k, v in terms.items())
        total = total + layer_total
        for k, v in terms.items():
            parts[k] += float(v.detach()) / len(layers) if k != "qual" else float(v.detach())
    sl = sem_loss(out["sem"], tgts, out["masks"].shape[-1])
    total = total + w["sem"] * sl
    parts["sem"] = float(sl.detach())
    parts["n_inst"] = n_last
    return total, parts


def to_device(tg, dev):
    return {"lohi": torch.as_tensor(np.asarray(tg["lohi"], np.int64), device=dev),
            "ignore": torch.as_tensor(np.asarray(tg["ignore"], bool), device=dev),
            "zone": torch.as_tensor(np.asarray(tg["zone"], np.float32), device=dev)}
