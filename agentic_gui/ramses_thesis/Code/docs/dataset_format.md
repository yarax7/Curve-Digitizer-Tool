# Dataset format (draft 1.0, for review)

This is what one run of the pipeline hands over: the **dataset package**. It is written by every run
(web app, `cli run`, `offline build`). The goal is that a model can be trained from it without
reading the papers, and that every number can be traced back to its figure.

Format id: `figure-dataset/1.0` (in `manifest.json`). Open questions for the review are at the end.

## 1. Files

| File | One row / entry per | Use |
|---|---|---|
| `manifest.json` | run | what went in, how it was made, what came out |
| `points.csv` | data point | **the training data**: every point of every curve kept |
| `series.csv` | curve | what each curve is: axes, units, conditions, confidence |
| `dataset.csv` | point, in a data definition's variables | only with `--definition`: ready-made input/target table |
| `answer.csv` | value that answers a request | only with `--prompt` (Ask) |
| `tables.csv` | table row | tables printed in the papers (validated) |
| `micrographs.csv` | analysed micrograph | only when micrographs were analysed: scale bar, nm/px, experimental particle sizes (always `review`) |
| `agent_log.md`, `agent_trace.json` | agent step | which skill the pipeline agent used for each step, why, and the result |
| `dataset.xlsx` | — | the same content for people (Points thinned to 400 per curve) |
| `papers/<id>.json` | paper | full record: panels, axes, captions, agent conversation |

CSV files are UTF-8 (with BOM, so Excel opens them correctly), comma-separated, one header row.

## 2. `points.csv`: the data

| Column | Meaning | Example |
|---|---|---|
| `paper` | paper id (arXiv id or file name) | `2610.04866` |
| `figure` | figure id within the paper: page and position | `fig_p5_1` |
| `panel` | panel number within the figure (1 = first) | `2` |
| `series` | curve id within the figure | `p2_s3` |
| `name` | legend name of the curve, if read | `T = 450 K` |
| `i` | point index along the curve | `17` |
| `x`, `y` | values in the units printed on the axes | `0.052`, `412.3` |
| `x_unit`, `y_unit` | units as printed (parsed by `src/context/units.py`) | `%`, `MPa` |
| `method` | how the curve was read (see §5) | `A_vector` |
| `confidence` | 0–1, see §6 | `0.95` |
| `status` | `accept` or `review` (dropped curves are left out) | `accept` |

Values are **not converted**: they are in the paper's units. Conversion to fixed units happens in
`dataset.csv`, where a data definition says which units the model wants.

## 3. `series.csv`: one row per curve

`paper, figure, page, panel, series, name, kind, method, x_label, x_unit, x_quantity, x_scale,
y_label, y_unit, y_quantity, y_scale, conditions, n_points, confidence, status, notes`

- `kind`: `line`, `markers` (one point per marker), `trace` (traced from an image), `area` (a filled band).
- `x_quantity` / `y_quantity`: physical quantity from the unit's dimensions (`stress`,
  `temperature`, `specific capacity`…), so units can be checked and converted.
- `x_scale` / `y_scale`: `linear` or `log`.
- `conditions`: JSON list of the experimental conditions found for this curve, each
  `{"name", "value", "unit", "source"}`. The source says where it was read: `legend`,
  `panel title`, `caption (this panel)` or `caption`. Example:
  `[{"name": "T", "value": 450, "unit": "K", "source": "legend"}]`.
- `notes`: why confidence was lowered, e.g. `fragment: only 3 points traced`.

## 4. `dataset.csv`: with a data definition

A data definition (`definitions/*.json`) states the target and inputs with units. Columns:
`paper, figure, series, series name, <target [unit]>, <input 1 [unit]>, …, confidence, status, notes`.
Values are converted to the definition's units. Curves that do not fit (missing axis, missing
condition) are listed with the reason in the Excel sheet *Dataset - not used*.

## 5. Methods (`method` column)

| Method | Meaning | Typical accuracy |
|---|---|---|
| `A_vector` | read from the PDF's vector drawing: exact | 0.00% error on synthetic tests |
| `B_source_vector` | from the arXiv LaTeX source figure file | as A |
| `C_model` | traced from the image by the trained curve model | see `curve_model_eval.md` |
| `C_raster` | traced from the image by colour rules | median 0.6–0.7% of axis span |

## 6. Confidence and status

Every curve has a confidence in [0, 1]:
- starts at 0.95 for vector methods and 0.70 for image methods;
- lowered when the verifier doubts the curve, when it jumps between curves, when it has no
  legend name, or when it is a fragment of fewer than 5 points.

| Confidence | Status | In `points.csv` |
|---|---|---|
| ≥ 0.75 | `accept` | yes |
| 0.35 – 0.75 | `review` | yes, marked; a person should check it |
| < 0.35 | `drop` | no (kept in `series.csv` and the JSON with the reason) |

To train only on checked data, filter `status == "accept"`.

## 7. `manifest.json`

```json
{"format": "figure-dataset/1.0",
 "created": "2026-10-20T15:02:11", "offline": true,
 "pipeline": {"commit": "fde4cd0", "python": "3.13.1"},
 "inputs": [{"paper": "paper1", "file": "paper1.pdf", "sha256": "…"}],
 "models": {"OCR (surya)": "vikp/surya_rec2", "curve model": {"file": "models/curvenet.pt", "sha256": "…"}},
 "settings": {"accept_confidence": 0.75, "drop_confidence": 0.35, "definition": null, "request": null},
 "counts": {"papers": 1, "series": 12, "points": 3301, "series_by_status": {"accept": 9, "review": 3, "drop": 0}},
 "agent": {"planner": "rules", "skills_used": {"curve-extraction": 6, "table-extraction": 1, "…": 1}},
 "files": ["manifest.json", "series.csv", "points.csv", "…"]}
```

The SHA-256 of each input PDF and of the curve model make a dataset reproducible: the same PDFs
and the same commit give the same file.

## 8. Questions for the review

1. **Units:** keep the paper's units in `points.csv` (current), or always convert to SI as well?
2. **Point density:** curves are kept at their full resolution (vector curves can have thousands of
   points). Should the package also resample each curve to a fixed number of points or fixed x steps?
3. **Review items:** should `review` curves be in the training data at all, or only `accept`?
4. **Conditions:** is a JSON list in one column acceptable, or should frequent conditions
   (temperature, time, composition, rate) become their own columns?
5. **Material / sample identity:** curves name samples by legend text. Is a separate `material`
   column (from the legend, caption or title) needed for the NASA tasks?
6. **Other outputs:** is CSV + Excel + JSON enough, or is a specific format required (e.g. Parquet,
   HDF5, a database table, a format NASA uses)?
