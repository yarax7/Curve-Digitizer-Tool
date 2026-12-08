# Step 2: Figure context reading

Step 1 produces cropped figures. Step 2 reads what surrounds the plotted data so that Step 3
(AI curve extraction) knows how to interpret pixels as numbers: which text names each axis, what
unit it uses, what value each tick represents, how far apart ticks are, and which line belongs to
which legend name.

Run it on curves only (`data/figures/<paper>/curves/`); images and diagrams are skipped.

```powershell
python -m src.step2_context.run_step2 --all
python -m src.step2_context.run_step2 --figure data/figures/2202.13945/curves/fig_p9_1.png
python -m src.step2_context.run_step2 --all --reuse-ocr     # redo the analysis from saved OCR (fast)
```

Output per figure, in `data/step2_output/<paper>/`:
`<figure>.json` (structured result) and `<figure>_debug.png` (boxes drawn over the figure, the
fastest way to see what was detected).

The raw OCR is stored inside each JSON under `_ocr`. Reading the image is the slow part (about 20 s
per figure on CPU); everything after it is geometry. `--reuse-ocr` reruns only the geometry, so
changes to the grouping and assignment logic take seconds instead of half an hour.

## Method: OCR plus geometry

Chosen over a vision-language model because the output has to be numeric and checkable. Every
number below is derived from pixel positions, so it can be verified and scored.

1. **Read all text.** surya text detection + recognition on the figure, upscaled to about 1600 px
   wide so small tick labels are detectable. Boxes are mapped back to the original coordinates.
   A line that OCR read as several numbers (`0 20 40 60`) is split into one item per token.
2. **Find tick labels.** Text that parses as a number (`ticks.parse_number`) is a tick candidate.
   Handles unicode minus, thousands separators, decimal commas, `1.2k` / `3M`, `1e-3`,
   `10^3` / `10³`, and OCR confusions (`O`→0, `l`→1, trailing `|` or `-` glued on by an axis line).
   Log axes are the hard case, because OCR drops superscripts (10⁻⁷ becomes `10-7`, 10⁰..10⁷
   become `100`..`107`). Such labels are recognized as powers of ten only when their exponents
   agree with a constant number of pixels per decade, so a misread like `108` is discarded and
   ordinary numbers such as `100, 101, 102` on a linear axis are not misinterpreted.
3. **Group ticks into axes by alignment.** Numbers sharing a row (same vertical center) are an
   x axis; numbers sharing a right edge are a y axis. Runs are split where values stop being
   monotonic, or where a large pixel gap comes with a different scale than the rest of the run.
   The second condition matters: an unread label leaves a big gap that must not cut one axis in
   two, while a real new panel changes the scale. It needs no axis lines, so it works on plots
   with light gridlines only.
4. **Pair panels.** Each y column is paired with the x row below it whose ticks start just to its
   right. Ranking by vertical distance first and horizontal gap second is what keeps
   side-by-side panels, which share one x row height, from taking each other's x axis.
5. **Calibrate each axis.** Fit tick pixel position against tick value with a consensus (RANSAC)
   fit over pairs of ticks, trying a linear and a log model; ticks that disagree by more than
   about 2% of the axis length are dropped as probable OCR misreads and reported in `warnings`.
   Consensus matters: a stray label such as the corner `0` at the end of a run fools a
   least-squares fit into discarding the good ticks. The result is
   `calibration {a, b, r2, rmse_px}`, meaning `pixel = a * f(value) + b` with `f` the identity or
   `log10`. **This is the pixel-to-data mapping Step 3 needs**, and a low R² is an objective signal
   that the tick reading is wrong. The tick `step` is the smallest gap between kept ticks, and
   `missing_ticks` counts labels the OCR skipped in between (a gap of two steps is a missed label,
   not an irregular axis).
6. **Assign the remaining text by position.** Above a panel's plot area is its title; centered
   just below its x tick row is the x label; immediately left of its y tick column is the y label.
   Vertical y labels are read by re-running OCR on a strip beside each panel, rotated 90 degrees.
   Text inside any plot area is never an axis label. It is kept as the panel's `annotations`
   (curve names, regime names such as "Spectral"). A short `(a)` / `(b)` below a panel is its
   `panel_label`. A unit is split off labels of the form `Name (unit)`, `Name [unit]`,
   `Name / unit` or `Name, unit`.
7. **Legend.** Text with a short line or marker immediately to its left, at the same height, is a
   legend entry. The swatch's median color is recorded so Step 3 can match a legend name to a
   drawn series. Requiring a swatch is what stops annotations, axis text and stray OCR characters
   from being counted as a legend.

## Output schema

```json
{
  "figure": "2202.13945/fig_p9_1",
  "size": [789, 511],
  "panels": [
    {
      "title": "P0001 0010",
      "panel_label": null,
      "annotations": [],
      "x": {
        "label": null, "label_name": null, "unit": null,
        "tick_labels": [{"text": "100", "value": 100.0, "px": 142.0, "box": [121.3, 487.7, 162.7, 510.4], "kept": true, "ocr_conf": 0.947}],
        "step": 100.0, "step_uniform": true, "missing_ticks": 0, "scale": "linear",
        "calibration": {"a": 0.6325, "b": 78.41, "r2": 0.99999, "rmse_px": 0.49}
      },
      "y": { "...": "same shape" }
    }
  ],
  "legend": {"present": true, "entries": [
    {"text": "Precision", "box": [..], "swatch": {"bbox": [600, 377, 644, 392], "color": [58, 135, 189]}}
  ]},
  "confidence": 0.952,
  "warnings": []
}
```

`confidence` is the mean over both axes of every panel of (mean OCR confidence of kept ticks) x
(1.0 if R² ≥ 0.999, 0.7 if ≥ 0.99, else 0.4), with a missing axis counting 0. `warnings` lists
dropped ticks, poor fits, unread tick labels, irregular steps, missing axes and single-entry
legends. These are the hooks for the "flag for human review" behavior planned for the agentic
version. `_ocr` and `_labels` hold the raw text and label positions used for the debug overlay.

## Behavior on the 15-paper corpus (96 curve-class figures)

These are self-consistency indicators: they say the axes are internally coherent. **Measured
accuracy now exists** for the figures that have a vector layer. There, the exact axes read from
the PDF are ground truth for Step 2's OCR reading of the same figure: median calibration error
0.27–0.29% of the axis span, 89–94% of points within 1%, scale correct on 94% of axes. See
[results.md](results.md), sections 1 and 4. Human-confirmed numbers for raster-only figures come
from `annotate.py`.

| Indicator | Value |
|---|---|
| Figures with at least one plot found | 84 / 96 |
| Figures where every panel has both axes | 42 |
| Panels found | 197 (56 figures are multi-panel) |
| Axes calibrated | 320, of which 305 (95%) have R² ≥ 0.999 and 11 have R² < 0.99 |
| Log axes recognized | 26 (23 before the sub-decade fix below) |
| Ticks discarded as inconsistent | 75 of 1798 (4%) |
| Axes with a label / with a unit | 251 / 111 |
| Figures with a legend / legend entries | 60 / 368 |
| Median figure confidence | 0.89 (2 figures below 0.5) |

For the 12 figures with no plot found, I inspected three: two schematics with symbolic axes (γ, t,
ε) and one equation image that Step 1 mis-cropped as a figure. The other nine were not reviewed.

## Baseline: Donut DocVQA

`donut_baseline.py` asks Donut four questions (title, x label, y label, legend names) and writes
the answers in the same schema under `data/step2_output_donut/`, so the same scorer compares both:

```powershell
python -m src.step2_context.donut_baseline --all
python -m src.evaluation.score_step2 --pred-root data/step2_output_donut --name donut
```

It covers labels only, with no tick values, spacing, calibration or swatch colors. It is kept as a
documented comparison, not part of the pipeline. It has been checked on one figure only: asked for
the legend names of `fig_p9_1` (Precision, Recall, F1) it answered `precision`, so it returns one
name where OCR + geometry returned all three. The full comparison waits for ground truth.

## Known limitations

- **Text OCR cannot read**: math and Greek (ψ₀⁺ is read as `Wo` or `vo`), and small punctuation
  (`P0001_0010` reads as `P0001 0010`). Legend entries and y labels made of symbols therefore come
  out as garbage even when their swatches and positions are right. The scorer ignores punctuation;
  symbol-only names need a math-capable recognizer, a candidate for Step 3's model.
- **Symbolic axes** (γ, t, ε with no numbers) yield no panel, since there are no tick values.
- **Colorbars** are read as a y axis without an x axis (a "half panel"). They also show that Step 1's
  CLIP classifier sometimes files heatmaps under `curves`.
- **Legend group headings** ("Aged" / "Reference" above a group of entries) are not captured.
- **Labels are assigned by position rules.** Unusual layouts (titles below plots, secondary y axes
  on the right, axis labels inside the plot) are not handled.
- **Secondary and shared axes.** A tick row shared by several plots may be attributed to only one.
- **CPU only**: surya recognition takes about 15 to 20 seconds per figure on CPU.

## Compatibility patches (surya 0.6.0 with transformers 4.57)

`ocr.py` patches two methods of `SuryaOCRConfig` at runtime, because surya 0.6.0 predates the
installed transformers: config logging raised a `KeyError`, and `get_text_config()` was ambiguous
for an encoder-decoder config. Site-packages are not modified. If surya or transformers are
changed, these patches may become unnecessary or need updating.

## Bugs found by running on the corpus

Recorded because they explain design choices above.

- Greedy "drop the worst residual" fitting removed the good ticks when a corner `0` label joined a
  y column. Replaced by the consensus fit.
- A missing tick label produced a big pixel gap that split one axis into two panels. Gap splits now
  require a change of scale.
- All side-by-side panels tied on vertical distance, so pairing assigned x axes arbitrarily. Ranking
  now uses horizontal gap as well.
- The y label of one panel was taken from an annotation inside its neighbor. Text inside any plot
  area is now excluded from labels.
- The log-vs-linear tie-break was inverted (it favored log when it should have needed to fit 3x
  tighter).
- Log axes spanning less than one decade (0.1–0.5, 500–2000) were never tested as log, because a
  log model was only tried when values spanned 10×. They were read as linear with up to 18.6% error.
  A log model is now tried whenever there are at least 4 positive ticks spanning 1.5×; linear still
  wins unless log fits clearly better. Regression tests: `tests/test_ticks.py`.

## Output used by Step 3

Each panel also records `plot_box` (`[left, top, right, bottom]` in figure pixels, bounded by the
tick labels). Step 3 grows it into the data area and uses it to match panels between methods.
