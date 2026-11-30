"""Per-well and per-curve statistics for exploring the annotations."""
import numpy as np

from .data import parse_curves, parse_zone
from .geometry import curves_per_window, in_zone, piece_length, resample_curve, zone_rect_of


def well_stats(curves_json, zone_json):
    """Summary numbers for one annotated well (no image needed)."""
    curves = parse_curves(curves_json)
    zone = parse_zone(zone_json)
    s = {
        "n_curves": len(curves),
        "n_zone_rects": len(zone),
        "zone_x0": float(zone[:, 0].min()) if len(zone) else np.nan,
        "zone_x1": float(zone[:, 2].max()) if len(zone) else np.nan,
        "zone_y0": float(zone[:, 1].min()) if len(zone) else np.nan,
        "zone_y1": float(zone[:, 3].max()) if len(zone) else np.nan,
        "zone_rect_width_mean": float((zone[:, 2] - zone[:, 0]).mean()) if len(zone) else np.nan,
    }
    n_pieces, length, length_in_zone, back, wide_rows, rows_total = 0, 0.0, 0.0, 0, 0, 0
    per_rect = np.zeros(len(zone), int)
    for pieces in curves:
        n_pieces += len(pieces)
        length += sum(piece_length(p) for p in pieces)
        rs = resample_curve(pieces)
        pts = np.concatenate(rs)
        length_in_zone += float(in_zone(pts, zone).sum())
        r = zone_rect_of(pts, zone)
        if r >= 0:
            per_rect[r] += 1
        for p in rs:
            if len(p) > 1:
                back += int((np.diff(p[:, 1]) < -0.5).sum())  # steps going up the well
        # rows where one curve spans > 8 px horizontally (sharp swings / wrap-arounds)
        yi = np.rint(pts[:, 1]).astype(np.int64)
        order = np.argsort(yi, kind="stable")
        yi, xs = yi[order], pts[order, 0]
        if len(yi):
            starts = np.flatnonzero(np.r_[True, yi[1:] != yi[:-1]])
            span = np.maximum.reduceat(xs, starts) - np.minimum.reduceat(xs, starts)
            wide_rows += int((span > 8).sum())
            rows_total += len(starts)
    win = curves_per_window(curves, zone)
    s.update({
        "n_pieces": n_pieces,
        "n_gaps": n_pieces - len(curves),
        "curve_len_total": length,
        "curve_len_in_zone": length_in_zone,
        "frac_len_in_zone": length_in_zone / max(length, 1.0),
        "frac_steps_upward": back / max(length, 1.0),
        "frac_rows_wide": wide_rows / max(rows_total, 1),
        "curves_per_rect_max": int(per_rect.max()) if len(per_rect) else 0,
        "curves_per_rect_mean": float(per_rect.mean()) if len(per_rect) else 0.0,
        "n_scored_windows": len(win),
        "curves_per_window_max": max(win.values()) if win else 0,
        "curves_per_window_mean": float(np.mean(list(win.values()))) if win else 0.0,
    })
    return s


def curve_appearance(image, pieces, search=1):
    """Colour and ink coverage of one annotated curve in an RGB image.

    For every resampled point the darkest pixel within +-`search` px is taken (tolerates
    small annotation offsets). Returns median RGB of the inked points and the share of
    points that are inked: ~1 for solid lines, lower for dashed/dotted ones.
    """
    pts = np.concatenate(resample_curve(pieces))
    H, W, _ = image.shape
    x = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1)
    y = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
    lum = image.astype(np.int16).sum(2)
    best_lum = np.full(len(x), 10_000, np.int32)
    best_xy = np.zeros((len(x), 2), int)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            xx, yy = np.clip(x + dx, 0, W - 1), np.clip(y + dy, 0, H - 1)
            v = lum[yy, xx]
            better = v < best_lum
            best_lum[better] = v[better]
            best_xy[better] = np.column_stack([xx[better], yy[better]])
    background = np.percentile(lum[:: max(1, H // 2000), :: 4], 90)
    inked = best_lum < background - 120  # clearly darker than the paper (sum of 3 channels)
    rgb = image[best_xy[:, 1], best_xy[:, 0]]
    med = np.median(rgb[inked], axis=0) if inked.any() else np.full(3, np.nan)
    return {"r": med[0], "g": med[1], "b": med[2], "ink_frac": float(inked.mean()), "n_points": len(x)}
