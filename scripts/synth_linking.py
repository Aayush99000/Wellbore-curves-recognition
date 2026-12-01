"""Synthetic scenes (crossings, overlaps, spikes, gaps): baseline skeleton linking vs the row-run tracker.
Usage: python scripts/synth_linking.py"""
import os, sys, time, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rogii import evaluate as E, link as L, track as T
rng = np.random.default_rng(0)
H, W = 6400, 600

def scene(curves, cols, gaps=None):
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
    mk = Image.new("L", (W, H), 0); dm = ImageDraw.Draw(mk)
    gt = []
    for k, (c, col) in enumerate(zip(curves, cols)):
        pieces = [c] if not gaps or k not in gaps else gaps[k](c)
        for p in pieces:
            pts = [tuple(q) for q in p]
            d.line(pts, fill=col, width=3); dm.line(pts, fill=1, width=3)
        gt.append([np.asarray(p, float) for p in pieces])
    return np.asarray(mk) > 0, np.asarray(im), gt

ys = np.arange(0, H, 4.0)
def curve(f): return np.column_stack([f(ys), ys])
RED, BLUE, BLACK, GREEN = (220, 30, 30), (30, 30, 220), (0, 0, 0), (20, 160, 20)
scenes = {
 "crossing X (2 colours)": ([curve(lambda y: 150 + 300 * y / H), curve(lambda y: 450 - 300 * y / H)], [RED, BLUE]),
 "crossing X (same colour)": ([curve(lambda y: 150 + 300 * y / H), curve(lambda y: 450 - 300 * y / H)], [BLACK, BLACK]),
 "touch and separate": ([curve(lambda y: 300 - 4 - 40 * np.exp(-((y - 3200) / 600) ** 2) * 0 - 30 + 30 * np.exp(-((y - 3200) / 400) ** 2)),
                         curve(lambda y: 300 + 30 - 30 * np.exp(-((y - 3200) / 400) ** 2))], [RED, BLUE]),
 "overlap 600 rows": ([curve(lambda y: 300 - 40 * (1 - np.exp(-np.clip(np.abs(y - 3200) - 300, 0, None) / 200))),
                       curve(lambda y: 300 + 40 * (1 - np.exp(-np.clip(np.abs(y - 3200) - 300, 0, None) / 200)))], [RED, BLUE]),
 "jagged spikes": ([np.column_stack([200 + np.where(rng.random(len(ys)) < 0.05, rng.integers(20, 200, len(ys)), 0) + np.cumsum(rng.normal(0, 1, len(ys))).clip(-50, 50), ys])], [BLACK]),
 "3 parallel + 1 crossing all": ([curve(lambda y: 150 + 0 * y), curve(lambda y: 300 + 0 * y), curve(lambda y: 450 + 0 * y), curve(lambda y: 100 + 400 * y / H)], [RED, BLUE, GREEN, BLACK]),
}
def jumpy(y):    # big horizontal jumps drawn over a few rows
    x = 300 + 40 * np.sin(y / 900)
    for y0, dx in ((1200, 250), (2600, -230), (4100, 200), (5300, -260)):
        x = x + dx * np.clip((y - y0) / 6, 0, 1)
    return x
scenes["big jumps over 6 rows, neighbour"] = ([curve(jumpy), curve(lambda y: 80 + 0 * y)], [BLACK, RED])
gapf = {0: lambda c: [c[:500], c[530:1000], c[1040:]]}
scenes["gaps of 120-160 rows"] = ([curve(lambda y: 300 + 50 * np.sin(y / 700))], [BLACK], gapf)

zone = [[0, 0, W, H]]
for name, sc in scenes.items():
    mask, im, gt = scene(*sc)
    t = time.time(); b = L.baseline_curves(mask, im); tb = time.time() - t
    t = time.time(); tr, info = T.track_curves(mask, im, return_info=True); tt = time.time() - t
    sb = E.summarize(E.breakdown_well(gt, b, zone, "x")); st = E.summarize(E.breakdown_well(gt, tr, zone, "x"))
    print(f"{name:28s} baseline {sb['score']:.3f} ({len(b)} curves, {sum(len(c) for c in b)} pieces, {tb:.2f}s) | "
          f"track {st['score']:.3f} ({len(tr)} curves, {sum(len(c) for c in tr)} pieces, {tt:.2f}s) {info}")
