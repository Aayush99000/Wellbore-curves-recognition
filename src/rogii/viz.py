"""Plotting helpers for wells, zones and curves."""
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .data import WINDOW

COLORS = plt.cm.tab10.colors


def draw_zone(ax, zone, y_offset=0.0, scale=1.0, **kw):
    kw = {"fill": False, "edgecolor": "lime", "linewidth": 1.5, "linestyle": "--", **kw}
    for x0, y0, x1, y1 in zone:
        ax.add_patch(mpatches.Rectangle((x0 * scale, (y0 - y_offset) * scale),
                                        (x1 - x0) * scale, (y1 - y0) * scale, **kw))


def draw_curves(ax, curves, y_offset=0.0, scale=1.0, lw=1.0, alpha=0.9, rows=None):
    for i, pieces in enumerate(curves):
        c = COLORS[i % len(COLORS)]
        for p in pieces:
            p = np.asarray(p, float)
            if rows is not None:
                keep = (p[:, 1] >= rows[0] - 50) & (p[:, 1] <= rows[1] + 50)
                if not keep.any():
                    continue
                p = p[keep]
            ax.plot(p[:, 0] * scale, (p[:, 1] - y_offset) * scale, color=c, lw=lw, alpha=alpha)


def show_overview(path, zone=None, curves=None, height=3000, ax=None, title=None):
    """Whole well downscaled to `height` rows, with zone and curves on top."""
    with Image.open(path) as im:
        W, H = im.size
        scale = min(1.0, height / H)
        small = np.asarray(im.convert("RGB").resize((max(1, int(W * scale)), max(1, int(H * scale))),
                                                     Image.BILINEAR))
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 14))
    ax.imshow(small, aspect="auto")
    if zone is not None:
        draw_zone(ax, zone, scale=scale, linewidth=1)
    if curves is not None:
        draw_curves(ax, curves, scale=scale, lw=0.6, alpha=0.8)
    ax.set_title(title or f"{W} x {H}", fontsize=9)
    ax.set_xticks([])
    return ax


def show_window(image_band, y0, curves=None, zone=None, mask_band=None, title=None, figsize=(16, 9)):
    """One band of rows (e.g. a 1600-row metric window): raw | annotated overlay | mask."""
    n = 3 if mask_band is not None else 2
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=True)
    y1 = y0 + image_band.shape[0]
    axes[0].imshow(image_band, aspect="auto", extent=(0, image_band.shape[1], y1, y0))
    axes[0].set_title("scan")
    axes[1].imshow(image_band, aspect="auto", extent=(0, image_band.shape[1], y1, y0), alpha=0.5)
    if zone is not None:
        draw_zone(axes[1], zone)
    if curves is not None:
        draw_curves(axes[1], curves, rows=(y0, y1), lw=1.2)
    axes[1].set_xlim(0, image_band.shape[1])
    axes[1].set_ylim(y1, y0)
    axes[1].set_title("annotation (colour = curve id, dashed = zone)")
    if mask_band is not None:
        axes[2].imshow(mask_band, aspect="auto", cmap="gray_r", extent=(0, mask_band.shape[1], y1, y0))
        axes[2].set_title("mask")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def busiest_window(curves, zone):
    """Start row of the metric window with the most annotated curves (a good place to look)."""
    from .geometry import curves_per_window
    win = curves_per_window(curves, zone)
    if not win:
        return 0
    return max(win, key=win.get) * WINDOW
