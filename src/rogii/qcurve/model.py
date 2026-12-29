"""CurveFormer-style query model: ConvNeXt encoder + full-resolution stem + FPN + a Mask2Former-style query decoder
whose queries each predict one curve's mask at stride 2 (plus a curve / no-curve logit and a quality logit).

Layout after the 1st-place solution (their lib/model.py, as described in their docs; re-implemented here):
- stem: 3 -> 24 (stride 1) -> 48 (stride 2) -> 48 channels, conv + GroupNorm + GELU;
- encoder: timm `features_only` (strides 4, 8, 16, 32); FPN to d channels (1x1 laterals, top-down add, 3x3 smooth);
  `enc_layers` transformer layers over the stride-32 tokens;
- pixel decoder: P2 -> 128 ch, upsampled to stride 2, concatenated with the stem, two convs to 96 ch, 1x1 to
  `mask_dim` channels = the mask features;
- query decoder: `dec_layers` x (masked cross-attention to P5 / P4 / P3 in turn, self-attention, FFN), post-norm;
  the attention mask of layer l is the previous prediction's mask (logit >= 0) max-pooled to that level's size;
- heads (shared by all layers): class (1), quality (1), mask embedding (3-layer MLP) . mask features; auxiliary
  semantic foreground logit at stride 2.
Optional `vgru`: a residual bidirectional GRU along the rows of P3 (net2's vertical context), off by default.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT = dict(backbone="convnext_small.in12k_ft_in1k", d=256, heads=8, ffn=1024, queries=48, enc_layers=2,
               dec_layers=6, mask_dim=64, drop_path=0.1, vgru=False)


def gn(c):
    return nn.GroupNorm(min(32, c // 4) if c >= 8 else 1, c)


class ConvGN(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), gn(cout), nn.GELU())


def sine_pos(h, w, d, device, dtype=torch.float32):
    """(h * w, d) 2-D sine positional encoding (DETR style, normalised coordinates)."""
    n = d // 4
    y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2 * math.pi
    x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 * math.pi
    t = 10000 ** (torch.arange(n, device=device, dtype=torch.float32) / n)
    py, px = y[:, None] / t, x[:, None] / t
    py = torch.cat([py.sin(), py.cos()], 1)                       # (h, d/2)
    px = torch.cat([px.sin(), px.cos()], 1)                       # (w, d/2)
    pos = torch.cat([py[:, None].expand(h, w, -1), px[None].expand(h, w, -1)], 2)
    return pos.reshape(h * w, d).to(dtype)


class EncLayer(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, x, pos):
        q = x + pos
        x = self.n1(x + self.att(q, q, x, need_weights=False)[0])
        return self.n2(x + self.ff(x))


class DecLayer(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.heads = heads
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.self_ = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, q, qpos, mem, mpos, amask):
        # amask: bool (B * heads, Q, HW), True = may NOT attend
        q = self.n1(q + self.cross(q + qpos, mem + mpos, mem, attn_mask=amask, need_weights=False)[0])
        s = q + qpos
        q = self.n2(q + self.self_(s, s, q, need_weights=False)[0])
        return self.n3(q + self.ff(q))


class VGRU(nn.Module):
    """Residual bidirectional GRU down the rows of every column (+ GroupNorm)."""

    def __init__(self, c, hid=128):
        super().__init__()
        self.gru = nn.GRU(c, hid, batch_first=True, bidirectional=True)
        self.proj = nn.Conv2d(2 * hid, c, 1)
        self.norm = gn(c)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        s = x.permute(0, 3, 2, 1).reshape(b * w, h, c)
        o = self.gru(s.float())[0].to(x.dtype)
        o = o.reshape(b, w, h, -1).permute(0, 3, 2, 1)
        return self.norm(x + self.proj(o))


class CurveFormer(nn.Module):
    def __init__(self, cfg=None, pretrained=True):
        super().__init__()
        import timm
        self.cfg = cfg = {**DEFAULT, **(cfg or {})}
        d, md = cfg["d"], cfg["mask_dim"]
        self.enc = timm.create_model(cfg["backbone"], pretrained=pretrained, features_only=True,
                                     out_indices=(0, 1, 2, 3), drop_path_rate=cfg["drop_path"])
        chs = self.enc.feature_info.channels()
        pcfg = getattr(self.enc, "pretrained_cfg", None) or getattr(self.enc, "default_cfg", None) or {}
        mean = pcfg.get("mean", (0.485, 0.456, 0.406))
        std = pcfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255, persistent=False)
        self.stem = nn.Sequential(ConvGN(3, 24, 3, 1), ConvGN(24, 48, 3, 2), ConvGN(48, 48, 3, 1))
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in chs])
        self.smooth = nn.ModuleList([ConvGN(d, d) for _ in chs[:-1]])
        self.vgru = VGRU(d) if cfg["vgru"] else None
        self.encl = nn.ModuleList([EncLayer(d, cfg["heads"], cfg["ffn"]) for _ in range(cfg["enc_layers"])])
        self.up4 = ConvGN(d, 128)
        self.fuse = nn.Sequential(ConvGN(128 + 48, 96), ConvGN(96, 96))
        self.mask_feat = nn.Conv2d(96, md, 1)
        self.sem_head = nn.Conv2d(96, 1, 1)
        nn.init.constant_(self.sem_head.bias, -4.0)
        nq = cfg["queries"]
        self.q_feat = nn.Embedding(nq, d)
        self.q_pos = nn.Embedding(nq, d)
        self.level = nn.Embedding(3, d)
        self.decl = nn.ModuleList([DecLayer(d, cfg["heads"], cfg["ffn"]) for _ in range(cfg["dec_layers"])])
        self.dnorm = nn.LayerNorm(d)
        self.cls_head = nn.Linear(d, 1)
        self.qual_head = nn.Linear(d, 1)
        nn.init.constant_(self.cls_head.bias, -2.0)
        self.mask_mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, md))
        self.mask_bias = nn.Parameter(torch.tensor(-4.0))

    def param_groups(self, lr, wd, backbone_mult=0.5):
        enc, rest = [], []
        for n, p in self.named_parameters():
            if p.requires_grad:
                (enc if n.startswith("enc.") else rest).append((n, p))
        groups = []
        for ps, m in ((enc, backbone_mult), (rest, 1.0)):
            dec = [p for n, p in ps if p.ndim > 1 and "embed" not in n.lower() and not n.startswith(("q_", "level"))]
            nod = [p for n, p in ps if not (p.ndim > 1 and "embed" not in n.lower() and not n.startswith(("q_", "level")))]
            groups += [dict(params=dec, lr=lr * m, weight_decay=wd), dict(params=nod, lr=lr * m, weight_decay=0.0)]
        return groups

    def _predict(self, q, mf):
        qn = self.dnorm(q)
        emb = self.mask_mlp(qn)
        masks = torch.einsum("bqc,bchw->bqhw", emb, mf) + self.mask_bias
        return self.cls_head(qn).squeeze(-1), self.qual_head(qn).squeeze(-1), masks

    def forward(self, img, all_layers=True):
        """img: uint8 or float (B, 3, H, W) RGB 0..255, H and W multiples of 32. Returns a dict:
        logits (B, Q), qual (B, Q), masks (B, Q, H/2, W/2) of the last layer; `aux` = the same of the earlier
        predictions (initial + layers 1..L-1) when all_layers; sem (B, 1, H/2, W/2)."""
        x = (img.float() - self.mean) / self.std
        st = self.stem(x)
        feats = self.enc(x)
        p = [l(f) for l, f in zip(self.lat, feats)]
        b, d = p[-1].shape[:2]
        h5, w5 = p[-1].shape[-2:]
        t = p[-1].flatten(2).transpose(1, 2)
        pos5 = sine_pos(h5, w5, d, t.device, t.dtype)[None]
        for layer in self.encl:
            t = layer(t, pos5)
        p[-1] = t.transpose(1, 2).reshape(b, d, h5, w5)
        for i in range(len(p) - 2, -1, -1):
            p[i] = self.smooth[i](p[i] + F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="bilinear",
                                                       align_corners=False))
        if self.vgru is not None:
            p[1] = self.vgru(p[1])
        u = F.interpolate(self.up4(p[0]), size=st.shape[-2:], mode="bilinear", align_corners=False)
        fu = self.fuse(torch.cat([u, st], 1))
        mf = self.mask_feat(fu)
        sem = self.sem_head(fu)

        mems = []
        for lv, li in enumerate((3, 2, 1)):                    # P5, P4, P3
            m = p[li]
            hh, ww = m.shape[-2:]
            mems.append((m.flatten(2).transpose(1, 2), (sine_pos(hh, ww, d, m.device, m.dtype) + self.level.weight[lv])[None],
                         (hh, ww)))
        q = self.q_feat.weight[None].expand(b, -1, -1)
        qpos = self.q_pos.weight[None].expand(b, -1, -1)
        outs = [self._predict(q, mf)]
        heads = self.cfg["heads"]
        for li, layer in enumerate(self.decl):
            mem, mpos, (hh, ww) = mems[li % 3]
            with torch.no_grad():
                m = outs[-1][2].detach()
                am = F.adaptive_max_pool2d(m.float(), (hh, ww)).flatten(2) < 0      # True = blocked
                am[am.all(-1)] = False                                             # empty mask: attend everywhere
                am = am.repeat_interleave(heads, 0)
            q = layer(q, qpos, mem, mpos, am)
            outs.append(self._predict(q, mf))
        cls, qual, masks = outs[-1]
        out = {"logits": cls, "qual": qual, "masks": masks, "sem": sem}
        if all_layers:
            out["aux"] = [{"logits": c, "qual": u_, "masks": m_} for c, u_, m_ in outs[:-1]]
        return out


def build(cfg=None, pretrained=True):
    return CurveFormer(cfg, pretrained)
