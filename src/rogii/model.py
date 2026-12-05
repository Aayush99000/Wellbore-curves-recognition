"""Pixel model: a U-Net that marks curve centre lines, trained on the crops of `rogii.crops`.

- `CropSet`: crops held in RAM as PNG bytes and decoded per item (flips, brightness / contrast jitter);
  `instances=True` also returns the curve id of every pixel (0 = none);
- `masked_loss`: BCE + Dice on the line target, only inside the evaluation zone (`valid`);
- `skeleton_recall_loss`: 1 - share of the target's 1 px centre line that the prediction covers (Kirchhoff et
  al. 2024): pushes the model to keep thin, faint and dashed curves connected;
- `crop_weights`: sampling weights per training crop from its batch and number of curves (oversampling);
- `embedding_loss`: discriminative loss (De Brabandere et al. 2017) on extra output channels: pixels of one
  curve pull to their curve's mean, the means of different curves push apart, so the tracker can tell which
  pieces belong to the same curve;
- `build_model`: segmentation_models_pytorch U-Net with an ImageNet encoder (1 + `emb` output channels);
- `predict_well`: probability (uint8 0..255) for a whole well, in overlapping bands of rows, and with an
  embedding head also the embedding of every pixel above `emb_thr` (sparse: rows, columns, values).
"""
import os
import tarfile

import numpy as np

from .crops import unpng


def load_shards(paths, limit=None):
    """[(key, {"img.png": bytes, "inst.png": bytes, "valid.png": bytes}), ...] from tar shards."""
    items = {}
    for p in paths:
        with tarfile.open(p) as tar:
            for m in tar.getmembers():
                key, suffix = m.name.split(".", 1)
                items.setdefault(key, {})[suffix] = tar.extractfile(m).read()
        if limit and len(items) >= limit:
            break
    out = [(k, v) for k, v in items.items() if len(v) == 3]
    return out[:limit] if limit else out


def find_shards(root, prefix):
    out = []
    for d, _, files in os.walk(root):
        out += [os.path.join(d, f) for f in files if f.startswith(prefix) and f.endswith(".tar")]
    return sorted(out)


try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
except ImportError:  # the CPU-only parts of the package do not need torch
    torch = None
    Dataset = object


class CropSet(Dataset):
    def __init__(self, items, augment=True, seed=0, instances=False, skel=False):
        self.items, self.augment, self.instances, self.skel = items, augment, instances, skel
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, f = self.items[i]
        img = unpng(f["img.png"], color=True)
        inst = unpng(f["inst.png"])
        line = (inst > 0).astype(np.float32)
        valid = (unpng(f["valid.png"]) > 0).astype(np.float32)
        if self.augment:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                img, line, valid, inst = img[:, ::-1], line[:, ::-1], valid[:, ::-1], inst[:, ::-1]
            if rng.random() < 0.5:
                img, line, valid, inst = img[::-1], line[::-1], valid[::-1], inst[::-1]
            img = img.astype(np.float32)
            a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
            img = np.clip((img - 128) * a + 128 + b, 0, 255)
        else:
            img = img.astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)) / 255.0).float()
        out = (x, torch.from_numpy(np.ascontiguousarray(line))[None], torch.from_numpy(np.ascontiguousarray(valid))[None])
        if self.instances:
            out += (torch.from_numpy(np.ascontiguousarray(inst).astype(np.int64)),)
        if self.skel:
            out += (torch.from_numpy(skeleton(line))[None],)
        return out


def skeleton(line):
    """float32 1 px centre line of a binary (H, W) target (skimage thinning)."""
    from skimage.morphology import skeletonize
    return skeletonize(np.ascontiguousarray(line) > 0).astype(np.float32)


def crop_weights(meta, batch_w=None, crowd_w=0.0, crowd_from=3, crowd_to=15):
    """Sampling weight per crop (rows of the crop meta table: batch, n_curves): batch_w[batch] (default 1) x
    (1 + crowd_w x share of the way from `crowd_from` to `crowd_to` curves in the crop)."""
    b = meta["batch"].map(lambda t: (batch_w or {}).get(t, 1.0)).to_numpy(float)
    c = np.clip((meta["n_curves"].to_numpy(float) - crowd_from) / max(crowd_to - crowd_from, 1), 0, 1)
    return b * (1.0 + crowd_w * c)


def masked_loss(logits, y, valid, pos_weight=4.0):
    """BCE (positives weighted) + soft Dice, both only where valid == 1."""
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(pos_weight, device=logits.device),
                                             reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    yv = y * valid
    inter = (p * yv).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + yv.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def skeleton_recall_loss(logits, skel, valid):
    """1 - (soft) share of the target's centre-line pixels the prediction covers, crops with a centre line only."""
    p = torch.sigmoid(logits.float())
    s = skel * valid
    tot = s.sum((1, 2, 3))
    rec = (p * s).sum((1, 2, 3)) / tot.clamp(min=1)
    has = tot > 0
    return (1 - rec[has]).mean() if has.any() else logits.sum() * 0.0


def embedding_loss(emb, inst, valid, delta_v=0.5, delta_d=1.5, w_reg=0.001, max_px=20000):
    """Discriminative loss on (B, E, H, W) embeddings; `inst` (B, H, W) curve ids (0 = background), only
    pixels with valid == 1. Pull: pixels within `delta_v` of their curve mean; push: curve means at least
    2 * `delta_d` apart. At most `max_px` random pixels per crop keep it cheap."""
    emb = emb.float()
    B, E = emb.shape[:2]
    tot, n = emb.sum() * 0.0, 0
    for b in range(B):
        lab = inst[b].reshape(-1)
        m = (lab > 0) & (valid[b].reshape(-1) > 0)
        idx = torch.nonzero(m, as_tuple=True)[0]
        if len(idx) < 10:
            continue
        if len(idx) > max_px:
            idx = idx[torch.randperm(len(idx), device=idx.device)[:max_px]]
        e = emb[b].reshape(E, -1)[:, idx]
        u, inv = torch.unique(lab[idx], return_inverse=True)
        k = len(u)
        cnt = torch.bincount(inv, minlength=k).float()
        mu = torch.zeros(E, k, device=e.device).index_add_(1, inv, e) / cnt
        d = (e - mu[:, inv]).norm(dim=0)
        pull = (torch.zeros(k, device=e.device).index_add_(0, inv, F.relu(d - delta_v) ** 2) / cnt).mean()
        push = emb.sum() * 0.0
        if k > 1:
            dm = torch.cdist(mu.T, mu.T)
            off = ~torch.eye(k, dtype=torch.bool, device=e.device)
            push = (F.relu(2 * delta_d - dm[off]) ** 2).mean()
        tot = tot + pull + push + w_reg * mu.norm(dim=0).mean()
        n += 1
    return tot / max(n, 1)


def n_emb(model):
    """Number of embedding channels of a (possibly DataParallel) U-Net."""
    m = getattr(model, "module", model)
    return int(m.segmentation_head[0].out_channels) - 1


def build_model(encoder="resnet34", weights="imagenet", emb=0):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=1 + emb)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def normalize(x):
    """(B, 3, H, W) in 0..1 -> ImageNet normalisation (on the tensor's device)."""
    m = torch.as_tensor(MEAN, device=x.device)
    s = torch.as_tensor(STD, device=x.device)
    return (x - m) / s


@torch.no_grad() if torch is not None else (lambda f: f)
def predict_well(model, image, device, band=1024, overlap=64, batch=2, amp=True, emb_thr=None, tta=False):
    """uint8 (H, W) curve probability for an (H, W, 3) uint8 image, in bands of `band` rows.

    With `emb_thr` (0..1) and an embedding head: returns (prob, (rows, cols, emb)) where emb (n, E) float16
    is the embedding of every pixel with probability >= emb_thr."""
    H, W, _ = image.shape
    E = n_emb(model) if emb_thr is not None else 0
    ey, ex, ev = [], [], []
    Wp = int(np.ceil(W / 32) * 32)
    side = band + 2 * overlap
    out = np.zeros((H, W), np.uint8)
    starts = list(range(0, H, band))
    for b0 in range(0, len(starts), batch):
        sel = starts[b0:b0 + batch]
        x = np.full((len(sel), side, Wp, 3), 255, np.uint8)
        for j, y in enumerate(sel):
            y0, y1 = max(0, y - overlap), min(H, y + band + overlap)
            x[j, (y0 - (y - overlap)):(y0 - (y - overlap)) + (y1 - y0), :W] = image[y0:y1]
        t = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and str(device).startswith("cuda")):
            o = model(normalize(t)).float()
        p = torch.sigmoid(o[:, 0])
        if tta:                                    # mirrored scan (curves have no left-right preference)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and str(device).startswith("cuda")):
                of = model(normalize(t.flip(3))).float()
            p = 0.5 * (p + torch.sigmoid(of[:, 0]).flip(2))
        pb = (p * 255).round().byte().cpu().numpy()
        for j, y in enumerate(sel):
            h = min(band, H - y)
            out[y:y + h] = pb[j, overlap:overlap + h, :W]
            if E:
                fy, fx = torch.nonzero(p[j, overlap:overlap + h, :W] >= emb_thr, as_tuple=True)
                ev.append(o[j, 1:, fy + overlap, fx].T.half().cpu().numpy())
                ey.append((fy + y).int().cpu().numpy()); ex.append(fx.int().cpu().numpy())
    if emb_thr is None:
        return out
    if not E or not ey:
        return out, (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, max(E, 1)), np.float16))
    return out, (np.concatenate(ey), np.concatenate(ex), np.concatenate(ev))
