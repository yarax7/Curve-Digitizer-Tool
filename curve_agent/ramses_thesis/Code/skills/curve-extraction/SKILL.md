---
name: curve-extraction
description: Turn a curve figure into data series in axis units, choosing the most exact method - the PDF vector layer (exact), the LaTeX source, the trained curve model, or colour tracing - then add caption conditions and units, self-check, and give every curve a confidence and accept/review/drop status. Use for every figure classified as curves.
metadata:
  step: "3"
  tools: extract_curves
  optional: "true"
---

# Curve extraction

**Purpose.** Step 3 plus the figure agents. For one curve figure:
1. **Route** to the first method that works:
   - `A` vector layer (exact);
   - `B` LaTeX source;
   - `M` trained curve model (hybrid with colour tracing);
   - `C` colour rules.
2. **Context:** caption, conditions from legend/panel/caption (`T = 300 K`, `0.1 C`, alloy names),
   units checked by dimension.
3. **Checker:** ink support, curve hopping (re-trace), plausibility (below absolute zero, ≤ 0 on a log
   axis), vector-vs-image cross-check.
4. **Confidence** in [0, 1] → `accept` (≥ 0.75), `review`, `drop` (< 0.35).

## How to run

```powershell
python -m src.agent.tools extract_curves --run runs/<name> --paper <id> --figure <figure>
```

Returns:
- `tier`;
- `series: [{id, name, kind, n_points, confidence, status, x_unit, y_unit, conditions}]`;
- `needs_review`, `review_reasons`;
- `trace`: the figure agents' conversation.

The full record is saved in the run (`papers/<id>.json`).

## Decide

- **`tier` A_vector or B_source_vector:** exact; accept unless the checker disagrees.
- **`tier` C_model or C_raster:** traced from the image, median error about 0.6–0.7% of the span;
  `review` is normal.
- **No series, or `needs_review` with axis warnings:** call `axis-reading` to diagnose, then
  report it in `quality-review`. Do not invent values.
- **Never move a curve to `accept` by hand.** Only the checker's evidence does that.

## Quality

- Values of the curves found: 82–89% correct.
- Finding every curve in unseen raster figures: 30–46% (`docs/curve_model_eval.md`).
