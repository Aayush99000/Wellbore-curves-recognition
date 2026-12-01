"""Pixel model: a U-Net that marks curve centre lines, trained on the crops of `rogii.crops`.

- `CropSet`: crops held in RAM as PNG bytes and decoded per item (flips, brightness / contrast jitter);
- `masked_loss`: BCE + Dice on the line target, only inside the evaluation zone (`valid`);
- `build_model`: segmentation_models_pytorch U-Net with an ImageNet encoder;
- `predict_well`: probability (uint8 0..255) for a whole well, in overlapping bands of rows.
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
    def __init__(self, items, augment=True, seed=0):
        self.items, self.augment = items, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, f = self.items[i]
        img = unpng(f["img.png"], color=True)
        line = (unpng(f["inst.png"]) > 0).astype(np.float32)
        valid = (unpng(f["valid.png"]) > 0).astype(np.float32)
        if self.augment:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                img, line, valid = img[:, ::-1], line[:, ::-1], valid[:, ::-1]
            if rng.random() < 0.5:
                img, line, valid = img[::-1], line[::-1], valid[::-1]
            img = img.astype(np.float32)
            a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
            img = np.clip((img - 128) * a + 128 + b, 0, 255)
        else:
            img = img.astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)) / 255.0).float()
        return x, torch.from_numpy(np.ascontiguousarray(line))[None], torch.from_numpy(np.ascontiguousarray(valid))[None]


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


def build_model(encoder="resnet34", weights="imagenet"):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=1)


MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def normalize(x):
    """(B, 3, H, W) in 0..1 -> ImageNet normalisation (on the tensor's device)."""
    m = torch.as_tensor(MEAN, device=x.device)
    s = torch.as_tensor(STD, device=x.device)
    return (x - m) / s


@torch.no_grad() if torch is not None else (lambda f: f)
def predict_well(model, image, device, band=1024, overlap=64, batch=2, amp=True):
    """uint8 (H, W) curve probability for an (H, W, 3) uint8 image, in bands of `band` rows."""
    H, W, _ = image.shape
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
            p = torch.sigmoid(model(normalize(t)).float())
        p = (p[:, 0] * 255).round().byte().cpu().numpy()
        for j, y in enumerate(sel):
            h = min(band, H - y)
            out[y:y + h] = p[j, overlap:overlap + h, :W]
    return out
