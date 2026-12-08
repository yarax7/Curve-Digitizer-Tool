---
name: axis-reading
description: Read a plot's axes - labels, units, tick values, linear or log scale, pixel-to-value calibration and legend entries - by OCR plus geometry, or exactly from the PDF vector text. Use to diagnose a curve figure that produced no data or was flagged for review, or when only the axes are needed.
metadata:
  step: "2"
  tools: read_axes
  optional: "true"
---

# Axis reading

**Purpose.** Step 2 of the pipeline:
- surya OCR reads the tick labels and axis titles;
- geometry groups them into x and y axes per panel;
- a consensus fit (RANSAC) gives the calibration `pixel = a * f(value) + b`, with f = log10 on log axes.

`curve-extraction` already calls this internally for raster figures. Call it yourself only to find
out *why* a figure failed.

## How to run

```powershell
python -m src.agent.tools read_axes --run runs/<name> --paper <id> --figure <figure>
```

Returns, per panel, x/y `{label, unit, scale, ticks, calibration_r2}`, plus legend texts and warnings.

## Diagnose with it

| Symptom | Meaning | What to do |
|---|---|---|
| a panel without x or y | ticks not read: that panel gives no data | report "axes not read" in the review list |
| `calibration_r2` < 0.999 | a tick misread or the wrong scale | flag the figure for review |
| unit `None` | label printed without unit | `curve-extraction`'s context step looks in the caption; otherwise review |
| far fewer panels than the figure shows | panels merged or missed | known Step 2 weakness on unseen papers (`docs/curve_model.md`) |

## Quality

- Within 1% of the axis span on 94% of calibration points (against exact vector data).
- On unseen papers, Step 2's plot areas contain only 14–66% of the true curve points: this is
  the main bottleneck.
