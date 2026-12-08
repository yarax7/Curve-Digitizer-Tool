# Weekly progress report: 20 October 2026

**Project:** Extracting calibrated data from figures in scientific papers (MS in Artificial
Intelligence thesis, UTEP)

**Tasks from the last meeting:**
1. a trained model for the curves;
2. an offline version of the pipeline for dataset generation;
3. go through the dataset format.

All three are done, in a separate branch (`curve-model-offline`), so the main version is unchanged
until reviewed.

---

## 1. Summary

- **Trained curve model.** It works, and it is slightly better than the hand-made rules on
  unseen papers:
  - curve recall 30% vs 28% (new papers) and 46% vs 42% (test papers);
  - series precision on test 90% vs 75%.

  It is far better than an existing pretrained chart model (DePlot: 3–12%).
- **Main finding: the bottleneck moved.** On unseen papers, the plot areas found by Step 2 (axis
  reading) contain only 14% (test) to 66% (new) of the true curve points, against 82% on the
  development papers. Step 2 now limits curve extraction more than the curve tracing does.
- **Offline dataset generation works.** Local PDFs in, dataset package out, with every network
  connection blocked. The models can be bundled to move the tool to a computer without internet.
- **The dataset format is written down** as a draft for review, with six open questions.

---

## 2. Trained curve model

**What it is.**
- A U-Net (3.7 M parameters) that marks which pixels belong to data curves and which curve each
  pixel belongs to.
- Axes still come from Step 2.
- Trained from scratch on the laptop GPU (18–35 min), so it needs no download and runs offline.

**Training data, without hand labelling.**
- 3,000 synthetic plots: random styles, with each curve rendered alone to get its exact pixels.
- Real paper figures whose curves are exact in the PDF's vector layer: 37 dev figures, or 112 with
  the new papers.
- The frozen test papers are never used for training; the code refuses them.

**Evaluation.**
- Exact vector curves are the reference; every method sees only the figure image.
- Methods compared:
  - the current colour rules;
  - the model alone;
  - the model + colour hybrid;
  - DePlot, an existing pretrained model (Google, 2023) that reads a chart into a data table.

| On unseen papers | rules | model alone | **hybrid** (deployed) | DePlot |
|---|---|---|---|---|
| Curve recall, new papers (75 figures, 550 curves) | 28% | 27% | **30%** | 3%* |
| Curve recall, test papers (9 figures, 76 curves) | 42% | 46% | **46%** | 12%* |
| Series precision, test | 75% | 79% | **90%** | 33%* |
| Point precision, test | 89% | 82% | **94%** | 57%* |

\* single-panel figures only, value space; DePlot cannot assign values to panels.

**Reading.**
- The model finds more curve pixels than the rules but separates neighbouring curves of one
  palette less well.
- The hybrid combines both and is the version deployed:
  - colour tracing runs inside the model's curve mask, so gridlines, text and legends are removed;
  - the model's own separation is used where there is no colour.
- **No overfitting gap:** the model trained without the new papers scores the same on them as the
  one trained with them.
- **Off-the-shelf models are not enough:** DePlot is built for simple business charts.

**Limits.**
- The gains over the rules are inside the 95% confidence intervals.
- The test set has only 9 vector figures.
- Post-processing was tuned on dev figures; one early look at 6 test figures motivated two
  generic fixes (disclosed).

---

## 3. Offline dataset generation

```powershell
python -m src.app.offline check                  # are all models on this computer?
python -m src.app.offline build my_pdfs\ --out datasets\batch1 --definition stress_strain
python -m src.app.offline bundle --out D:\offline_bundle     # to move to a computer without internet
```

- **Network blocked during the build.** Any connection to another computer raises an error, so a
  finished build proves nothing was downloaded or sent.
- **Tested end to end** on unseen PDFs: figure detection, classification, OCR, curves, the data
  definition and the package files.
- **Size.** Models are about 1.9 GB (OCR, layout, classifier) plus 14 MB (curve model). The
  optional local language model for Ask adds 3 GB.

---

## 4. Dataset format (draft for review)

Every run now writes the same **dataset package**:

| File | One row per |
|---|---|
| `points.csv` | data point: paper, figure, curve, x, y, units, method, confidence, status |
| `series.csv` | curve: axes, units, physical quantity, scale, conditions (temperature, rate…), confidence |
| `dataset.csv` | point in a data definition's variables, converted to its units |
| `manifest.json` | run: input PDFs with SHA-256, models used, settings, counts |
| `dataset.xlsx` + `papers/*.json` | the same for people; full records |

**Questions for the professor** (details in `dataset_format.md`, section 8):
1. Keep the papers' units, or also convert everything to SI?
2. Resample each curve to a fixed number of points?
3. Train only on `accept` curves, or also `review`?
4. Conditions as one JSON column, or a column per frequent condition?
5. Is a separate `material` column needed for the NASA tasks?
6. Is a specific file format required (Parquet, HDF5, a NASA format)?

---

## 5. Next steps (to decide together)

- **Step 2 on unseen papers** (axis and panel detection). It has the largest measured gain: it
  caps every curve method at 14–66% of the curves.
- **Curve model v2:**
  - more real training figures;
  - curves crossing in one colour;
  - the model also proposing plot areas, which would address the Step 2 bottleneck from the other side.
- **Human check** of 10% of the labels (from last week, still pending).
- **The NASA priorities**, once known, decide the target field and the data definition.
