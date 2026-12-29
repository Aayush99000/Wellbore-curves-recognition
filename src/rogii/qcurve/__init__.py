"""qcurve: a query-based curve instance model (one mask per curve), after the 1st-place "CurveFormer"
(github.com/aneeshm11/rogii-wellbore-curve-tracing-1st-place). See docs/query_model_plan.md.

- `targets`: per-curve row intervals (lo, hi) at stride 2 from the curves-CSV polylines, zone masks, strips;
- `model`: ConvNeXt + FPN + Mask2Former-style query decoder (`CurveFormer`);
- `loss`: Hungarian matching + mask BCE / Dice / row-softmax + class + quality + semantic losses;
- `decode`: masks -> polylines per 1,600-row window, window stitching, oracle round trip.
"""
STRIDE = 2
