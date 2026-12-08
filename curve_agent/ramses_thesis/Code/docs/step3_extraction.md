# Step 3: From figures to data series

Step 3 turns every curve figure into data series in data units, choosing the most exact method
available for that figure. Every result carries a self-check and an overlay image for a human.

```powershell
python -m src.step3_extraction.run_step3 --all
python -m src.step3_extraction.run_step3 --figure 0709.0266/fig_p6_1
python -m src.step3_extraction.run_step3 --all --tiers C      # force a tier (ablations)
```

Output in `data/step3_output/<paper>/`:
- `<figure>.json`: axes, series, verification and routing.
- `<figure>.csv`: columns `panel, series, kind, path, x, y`.
- `<figure>_replot.png`: the overlay (see below).

## Tiers

| Tier | Input | How | When it applies |
|---|---|---|---|
| **A: vector** (`vector.py`) | the paper PDF, figure region from Step 1 | exact text + exact drawing paths from the PDF | figure is vector in the PDF (51% of corpus curves) |
| **B: LaTeX source** (`source_figures.py`) | arXiv source figure file | Tier A on the isolated file | source exists and the figure file is vector PDF |
| **C: raster** (`raster.py`) | Step 1 crop + Step 2 axes | colour tracing | everything else with readable axes |
| optional AI (`vlm.py`) | figure image | Claude reads the chart | only with `--vlm claude`; stored as a comparison, never replaces A–C |

Routing tries A, then B, then C. Each result records its `tier` and, under `routing`, why the
earlier tiers did not apply.

**Measured on the corpus:**
- Tier A: 40 figures.
- Tier C: 30 figures.
- Nothing extracted: 26. These are mostly schematics without numeric axes, plus figures whose axes
  Step 2 could not read.
- Tier B: 0 additional figures. Every vector source figure is also vector in the PDF, so Tier A
  already takes it. The source's value is captions and full-resolution images, not vector data.
- **Consistency check** (`python -m tests.check_source_vs_page`): Tier A on the LaTeX-source file
  vs on the same figure inside the paper PDF, 14 single-panel figures.
  - 10 are identical (median difference ≤ 0.0001% of span).
  - 1305.2876/fig_p5_1 differs by a median 0.16%. The source file is named "…corrigida_inkscape",
    a corrected version that may not be the exact file in the paper.
  - 1506.03583/fig_p17_1 differs by a median 0.08% (p95 0.14%).
  - 2106.09188/fig_p6_1 differs by a median 1.2% (p95 2.2%). Not yet explained.
  - 2302.01930/fig_p10_1 and fig_p16_2 have near-zero medians but a large p95 (2.2% and 11.8%): a
    small set of points differs. These have not been examined yet.
- Matching page figures to LaTeX environments trusts the printed figure number, and uses caption
  text only as a check. Caption-only matching once picked "Evolution of β'₁(x)" for the figure
  "Evolution of β".

## Tier A in detail

1. **Is it vector?** At least 50 drawing-path points inside the figure region.
2. **Text without OCR** (`pdfvec.text_items`). Characters come straight from the PDF:
   - Exponents are rebuilt spatially, since producers store "10" and a raised "-3" in separate
     text lines. The result is `10^-3`, which parses exactly.
   - Words on a line are joined into phrases (`log current (mA)`, `10 min`); two numbers stay
     separate tick labels.
   - Duplicate copies of the same text at the same spot (fake bold) are dropped.
   - Greek and units come out verbatim (`σ(f) (S/cm)`, `ε'(f)`).
3. **Axes.** Step 2's own logic (grouping, panel pairing, consensus calibration) runs on this
   exact text.
4. **Tick marks, not label centres** (`refine_ticks`). Each label is matched to the short tick
   segment or gridline it labels, and the axis is recalibrated on those positions. Ablation: p95
   calibration error 0.11% with tick marks vs 0.38% with label centres.
5. **Frame and clipping** (`find_frame`). The axes frame comes from long lines around the ticks.
   Data outside it is clipped away, because the PDF hides it there too.
6. **Series** (`extract_series`). Drawings inside the frame are classified as follows:
   - **Furniture** (frame, gridlines, tick marks): skipped.
   - **Markers:** small shapes. They are grouped by style *and* shape (circle, square, up and down
     triangles…) and merged when drawn as several parts, such as half-filled circles.
   - **Areas:** filled bands, like confidence regions.
   - **Lines:** everything else.

   gnuplot-style "all markers in one path" drawings are split into markers first.
7. **Legend** (`vector_legend`). Text with a small drawing beside it (left, or right as in
   gnuplot) in a column of aligned entries. Swatch style is matched to series style, with width
   tolerated because legend swatches are often drawn thicker. A same-colour line joining named
   markers inherits the name; this is recorded as `name_source: colour_match`.
8. If Step 1's crop cut off tick labels, the figure is re-read through a 20% wider window, keeping
   only the panels on the original crop.

## Tier C in detail

- **Axes:** from Step 2 (OCR). Measured against exact vector data on 33 real figures: 0.27% median
  calibration error, 94% within 1%.
- **Frame:** the outermost long ink lines, any colour. Gridlines are inside it.
- **Masked before tracing:** text boxes and the whole legend block.
- **Colours traced:** legend swatch colours plus dominant saturated colours. The colour tolerance
  shrinks when two target colours are close, so shades of one palette aren't merged.
- **Tracing:** each pixel column is scanned, and each run of a colour gives a point. Rows or columns
  that are almost entirely that colour are gridlines and are removed. Dark curves are traced only
  when no coloured series exists, at lower confidence.
- **Measured against exact vector data:** trace error median 0.59% of span, 64% of points within 1%,
  p95 17%. Tracing is the weak link. It fails on dense palettes of near-identical colours and on
  overlapping curves.

## Verification (`verify.py`)

Paper2Agent showed that removing its test verifier hurts results. The equivalent check here:

- **Ink support:** the share of each series' points that land on ink in the original image
  (hollow markers are checked at a wider radius). It catches invisible or clipped paths and wrong
  objects.
- **Trace jump rate** (raster only): the share of steps where a trace leaps vertically. It catches
  hopping between neighbouring curves.
- Anything below the thresholds sets `needs_review` and adds a warning. Measured: flagged Tier C
  figures have twice the median trace error of passed ones (1.02% vs 0.47%).

**Overlay** (`<figure>_replot.png`): a faded copy of the figure with
- red dots at the lowest and highest tick of each axis;
- a thin line at every tick position the calibration predicts, which checks the whole fit at a
  glance;
- every extracted series drawn over it.

## Output schema (v2)

```json
{
  "schema": 2, "tier": "A_vector", "figure": "0709.0266/fig_p6_1",
  "panels": [{"x": {"scale": "log", "tick_labels": [{"text": "10^-2", "value": 0.01, "px": 178.0, "anchor": "tick_mark", "kept": true}],
                    "calibration": {"a": 57.109, "b": 292.127, "r2": 1.0, "rmse_px": 0.092}, "label": "f [Hz]"},
              "y": {"...": "..."}, "plot_box": [..], "data_box": [..]}],
  "series": [{"id": "p1_s1", "panel": 1, "name": "10 min", "name_source": "legend", "kind": "markers",
              "style": {"color": [0, 0, 0], "shape": [1, 25, 0.0, 0.0, 1.0]},
              "n_points": 45, "paths": [[[9907.57, 1.74677e-07]], "..."], "px_paths": ["..."]}],
  "legend": {"entries": [{"text": "10 min", "swatch": {"bbox": [..], "color": [0, 0, 0]}}]},
  "verification": {"series_support": {"p1_s1": 1.0}, "needs_review": false},
  "warnings": [], "routing": []
}
```

The calibration maps `pixel = a · f(value) + b`, where `f` is `log10` on log axes and the identity
otherwise.

## Axis multipliers (added 6 Oct)

Plotting programs print a scale factor beside an axis instead of on every tick: "1e22" above a y
axis, "×10³" at the end of an x axis. The printed ticks then mean value × factor.

Step 2 (`analysis.multiplier_exponent`) finds such text above the y ticks or right of the x ticks,
including a "1e22" that first joined the tick column and was rejected by the fit. It stores
`multiplier` on the axis; `series.to_value` / `to_pixel` apply it.

This was found on 2610.05436 fig. 30(b), where number densities came out 10²² too small. It is
fixed, and covered by `tests/test_ticks.py::test_axis_multiplier`.

## Faster corpus runs (added 6 Oct)

Vector figures don't need Step 2's OCR, because Tier A reads the PDF text. To process a large
corpus, run Tier A first and OCR only what is left:

```powershell
python -m src.step3_extraction.run_step3 --all --tiers A
python -m src.step2_context.run_step2 --all --only-needed
python -m src.step3_extraction.run_step3 --all
```

The agents (`src/agents/figure_agent.py`) do the same lazily: Step 2 runs only when a figure needs
Tier C.

## Known limitations

- **Second y axes** (e.g. phase on the right of an impedance plot) are detected and warned about,
  but series drawn against them are converted with the left axis.
- **Text drawn as outlines** (some LaTeX/MATLAB exports) can't be read, so such legends go unnamed.
  Glyph fragments are dropped as tiny unnamed groups, and the count is reported in the warnings.
- **Tier A splits markers from their connecting lines** into two series, both named when a legend
  matches.
- **Tier C:** dense same-palette curves fragment; black-and-white plots are traced as one dark
  series.
- **EPS source figures** are skipped (they would need Ghostscript).
- **Colorbars** and categorical axes are not handled.
