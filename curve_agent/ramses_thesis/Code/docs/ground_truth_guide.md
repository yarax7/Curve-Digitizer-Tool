# Ground-truth guide

Ground truth is what lets the thesis state accuracy numbers instead of impressions. It comes from
three sources, and only one of them needs you:

| Source | Covers | Your effort |
|---|---|---|
| **Vector figures** (`vector_as_gt.py`) | about half of real figures: exact axes and series, read from the PDF | spot-check about 10 overlays |
| **Your confirmations** (`annotate.py`) | raster figures: axis calibration | about 15–20 figures, mostly one key press each |
| **Synthetic plots** (`synth_plots.py`) | stress tests with known data | none |

Everything is stored as JSON: `data/ground_truth/<paper>/<figure>.json`, schema v2. The red dots
you see are only drawn from that JSON to check it; they are never the record.

## 1. Confirm or fix raster figures (the red dots)

```powershell
cd Code
.\.venv\Scripts\Activate.ps1
python -m src.evaluation.annotate --queue --limit 20
```

A window opens on the first figure. The pipeline's proposed calibration is drawn over it:
- a **red dot** at the lowest and at the highest tick of every axis;
- a **thin red line** at every tick position the fit predicts.

**If every thin line sits on a printed tick, press Enter.** That's the whole job for most figures.
If not, fix only what is wrong:

| Key | Does |
|---|---|
| `Enter` | accept this figure and go to the next |
| `x` then click | add a reference point on the X axis: click the **tick mark** (the little line on the axis, not the middle of the number), type its value in the box at the bottom, press Enter in the box |
| `y` then click | same for the Y axis |
| `l` | switch the current axis (after `x`/`y`) between linear and log |
| `u` | undo your last point |
| `n` / `p` | next / previous panel (multi-panel figures) |
| `s` | skip this figure (nothing saved) |
| `q` | quit; figures already accepted are saved |

Rules:
- **Two points per axis are enough.** The lowest and highest tick are best, since far apart means
  less error. As soon as an axis has 2 of your points, they replace the proposal for that axis.
- **You never need the origin.** Many axes don't include 0.
- **Log axes:** make sure the thin lines land on 1, 10, 100… If they drift, press `y` (or `x`),
  then `l`.
- **Skip what you can't judge:** colorbars, maps, schematics without numbers.

Each figure saves its JSON and a `<figure>_calib.png`, which shows your dots and the predicted tick
lines. Look at a few afterwards: every thin line should sit on a printed tick.

The queue shows raster figures only, least-confident first, alternating between papers. Vector
figures don't need you. Figures you already confirmed are skipped unless you add `--redo`.

## 2. Spot-check the automatic vector ground truth

```powershell
python -m src.evaluation.vector_as_gt
```

This saves a ground-truth file for every figure Tier A read from the vector layer, and never
overwrites a file you made. Open about 10 of the matching overlays,
`data/step3_output/<paper>/<figure>_replot.png`:

- The thin red lines should sit on the printed ticks.
- The coloured traces should sit on the curves.

If one is wrong, open its JSON in `data/ground_truth/<paper>/` and set `"_verified": false`. Then
it is not used, and please note the figure in `TODO.md` so the bug can be looked at.

## 3. Score

```powershell
python -m src.evaluation.score                    # everything, grouped by source and tier
python -m src.evaluation.score --source human     # only your confirmations
python -m src.evaluation.run_eval                 # full report -> docs/results.md
```

Vector ground truth is only used to score the raster pipeline, never Tier A against itself.

## The file (schema v2)

```json
{
  "_verified": true,
  "schema": 2,
  "source": "human",
  "method": "corrected",
  "figure": "2202.13945/fig_p9_1",
  "panels": [
    {
      "title": "P0001_0010",
      "plot_box": [120.5, 38.0, 745.2, 476.9],
      "x": {"label": null, "unit": null, "scale": "linear",
            "points": [{"pixel": 142.0, "value": 100}, {"pixel": 711.2, "value": 1000}],
            "tick_values": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]},
      "y": {"label": null, "unit": null, "scale": "linear",
            "points": [{"pixel": 426.1, "value": 0.2}, {"pixel": 64.3, "value": 0.9}],
            "tick_values": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
    }
  ]
}
```

(The pixel values above are illustrative. Real files hold the positions you clicked or confirmed.)

- `points` are the calibration reference points: a pixel in the figure PNG (200 DPI), and the value
  printed at that tick.
- `method` is `accepted` (the proposal was right) or `corrected` (you fixed something). The share of
  "accepted" is itself a result: it says how often the pipeline's calibration is right as proposed.
- `label`, `unit` and `tick_values` are copied from the proposal. If you also want to grade labels
  and units, correct those fields by hand in the JSON. It's optional; calibration is the core.

## Older files (schema v1)

`make_label_templates.py` and `score_step2.py` still work for the first two templates in
`data/ground_truth/2202.13945/`. `score.py` scores v1 files with the old rules. New labelling
should use `annotate.py`.
