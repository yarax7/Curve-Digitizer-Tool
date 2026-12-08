# Labelling guide: checking the reference answers behind the statistics

[pipeline_stats.md](pipeline_stats.md) is computed from **reference labels** in `data/labels/`.
An AI model made the first, provisional version of every label by looking at rendered pages and
figures (independently of the pipeline). A person has to check a sample before the numbers can go in
the thesis: you can't grade a pipeline only with answers written by an AI.

This guide extends [ground_truth_guide.md](ground_truth_guide.md), which covers the calibration
window (red dots).

## The short version (about 1–1.5 hours for the 10% sample)

```powershell
cd C:\Users\AORUS\Documents\UTEP\Tesis\Code
.\.venv\Scripts\Activate.ps1
python -m src.app.web
```
1. Open http://127.0.0.1:8000/labels (or the **Verify labels** link at the top of the extractor).
2. Pick a task tab. The page shows a seeded random **10% sample** per split (at least 5 items), one
   item at a time:
   - left: what the label is about (page, figure, review card, table, or text);
   - right: the provisional label.
3. If the label is right, press **Enter** (or "Correct").
4. If not, edit the label and press **Save my correction**. Add a note if useful.
5. When done, run `python -m src.evaluation.stats_report`. The "Who made the labels" table then shows
   how many labels you checked and how often you agreed with Claude.

Start with the most important tasks: **Figure classes**, **Extracted curves**, **Ask answer key**.

## What each label means

| Task | Item | Label | Correct when |
|---|---|---|---|
| Figure classes | a figure crop | `curves`, `images`, `diagrams`, `not_a_figure` | curves = chart with numeric axes (lines, markers, bars, spectra). images = photo, micrograph, 2D colour map, diffraction pattern. diagrams = schematic, drawing, flowchart, molecule render |
| Figure boxes | a page | `tp`: red boxes (D1, D2…) that each cover one whole paper figure; `fp`: boxes that are wrong or cover only part; `missed`: figures with no box | Count a multi-panel figure as one figure. Split boxes count as fp (and the figure as missed if no box covers half of it) |
| Extracted curves | a review card: original left, overlay right, series list below | `true` real data series; `found` of those, extracted; `spurious` extracted non-data; `splits` duplicates or fragments; `values_ok` found series lying on the right values; `named_ok`/`named_wrong` legend names; `calib` y/p/n; `x_unit`/`y_unit` y/n/- | Look at the overlay: thin red lines must sit on the printed ticks; coloured traces must sit on the curves |
| Tables | a page region with a red box | `data_table`, `data_table_partial` (box covers only part), `text_table`, `not_a_table` | A data table has numbers in rows and columns |
| Legend conditions | a legend text | `expected`: list of `{quantity, value, unit}` | Only experimental or simulation conditions of that curve (temperature, time, cycle, concentration, material…) |
| Requests | a request in words | `properties` (names from `definitions/properties.json`), `materials` | What a materials scientist would expect the tool to return |
| Ask answer key | a paper | `facts`: `{property, value, sample, where}` | Every reported mechanical property value in the paper's tables, text and labelled charts. Not thresholds ("> 1000 MPa"), model errors (MAE) or percentage changes |

## Rules that keep the numbers honest

- **Don't look at the pipeline's answer when you can avoid it.** Figure classes were labelled from
  crops without the classifier's answer; keep it that way when you fix one.
- **Never change a label to match the pipeline.** Change it only because the label is wrong.
- **Test papers are frozen.** If you notice a pipeline bug on a test paper, write it down (TODO.md)
  but don't fix it against the test set. Fixing rules by looking at test papers makes the test numbers optimistic: overfitting to the
  test set.
- **Disagreements are data.** Your agreement rate with the provisional labels is reported. A low
  rate means the numbers based on them should not be trusted.

## Where things are

- `data/labels/<task>.json`: the labels (each records `source: model | human`).
- `data/labels/raw/*.txt`: the labelling notes, one line per item, as written while labelling.
- `data/labels/sheets/`: the contact sheets the labels were made from.
- `python -m src.evaluation.import_labels`: rebuilds the label files from the raw notes. It never
  overwrites a label a person has checked.
- `python -m src.evaluation.contact_sheets <kind> --split <dev|new|test>`: renders new sheets.
