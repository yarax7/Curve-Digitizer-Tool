# Pipeline statistics

*Generated 2026-10-16 by `python -m src.evaluation.stats_report` from the labels in `data/labels/`. Percentages show a 95% interval (resampling whole papers) and the counts behind them.*

Splits: **dev** = 15 papers the rules were developed on · **new** = 40 materials papers added on 6 Oct, seen only while fixing bugs · **test** = 14 alloy-property papers fetched on 16 Oct and never used for tuning.

## Findings in short

**What works.**
- Finding figures: about 92–97% recall with ~88–93% precision in every split.
- Reading exact values from vector figures (section 6, and tier A in section 3).
- Reading property *tables* when they are detected: 396 of 398 table values in the test papers match the answer key.
- Reading micrograph scale bars: never a wrong length, never a scale that is not there.

**What does not work yet.**
- **Finding every curve in a figure.** Per-figure median recall is 100% on dev but 33–42% on new and test papers
  (section 3). Image tracing (tier C) finds about 1 in 5 real curves in the sample: black-and-white, overlapping
  and many-curve figures are the failures.
- **Tables without ruling lines.** In the test papers, recall without the one table-rich paper is 30% (section 9),
  mostly because PyMuPDF does not detect borderless tables. See the table-tool comparison in `skills_evaluation.md`.
- **Figure classification on new material.** Accuracy is 72% on the 40 new papers: ARPES and other 2D maps,
  and molecule renders, are confused with curves.
- **Units and legend names.** About half of printed units are read; legend names are correct when given (~70%)
  but rarely given (coverage 10–19%).

**Overfitting: yes, in Step 3, and the split shows it.**
- The rules of Steps 2–3 were developed on the 15 dev papers, and they do clearly better there than on unseen
  papers. Per-figure curve recall falls from 100% (dev) to 33% (new) and 42% (test).
- Step 1 (detection, classification) uses pretrained models with no tuning on this corpus. Its dev/test gap is small.
  Test is even better than new: the alloy papers have plainer figures.
- Value accuracy for curves that *are* found does not drop (82–89% in all splits). The generalization problem is
  *finding* curves, not calibrating them.
- **Leakage to note.** Two rules were added after looking at test papers: curves on axes that say "predicted" get a
  low confidence (from 2604.19939, figure values, not scored in section 9), and the plausible range of strengths
  was widened to 25 GPa (from 2505.00401's nanowires; this keeps one correct text value, 11.5 GPa, in section 9).
  Fetch and freeze the next test set before any further change.

**Caveats.**
- Samples are small (30, 30 and 24 figures in section 3): intervals are wide.
- All labels are provisional (made by an AI model, not by the pipeline) until a person checks a sample (section "Who made the labels").

## Who made the labels

| Task | Items | Provisional (AI model) | Confirmed or fixed by a person | Agreement |
|---|---|---|---|---|
| detection | 419 | 419 | 0 | – |
| classification | 731 | 731 | 0 | – |
| curves | 84 | 84 | 0 | – |
| conditions | 120 | 120 | 0 | – |
| tables | 111 | 111 | 0 | – |
| ask | 10 | 10 | 0 | – |
| prompts | 40 | 40 | 0 | – |
| micrographs | 60 | 60 | 0 | – |

Until people check a sample (web app → *Verify labels*), every number here rests on provisional AI-model labels: useful for finding weak spots, not yet a thesis result.

## 1. Step 1 · figure detection

Pages were labelled by eye on page renders with the detected boxes (`pages_*` sheets): a detection is correct when it covers one paper figure with IoU ≥ 0.5 (judged visually); figures with no matching box are misses. Precision = correct / detections, recall = correct / figures.

| Split | Pages | Figures | Detections | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| dev | 248 | 129 | 135 | 92.6% (84–98) <sub>125/135</sub> | 96.9% (93–100) <sub>125/129</sub> | 94.7% |
| new | 81 | 34 | 36 | 86.1% (69–100) <sub>31/36</sub> | 91.2% (78–100) <sub>31/34</sub> | 88.6% |
| test | 90 | 37 | 41 | 87.8% (82–100) <sub>36/41</sub> | 97.3% (95–100) <sub>36/37</sub> | 92.3% |

**Typical errors** (12 pages): one multi-panel figure split into several boxes (the most common), two side-by-side figures merged, equations or sparse molecule drawings detected as figures.

## 2. Step 1 · figure classification (CLIP zero-shot: curves / images / diagrams)

All crops were labelled blind (without the classifier's answer). Crops that are not figures at all (equation, empty strip) are left out here and counted as detection errors.

| Split | Figures | Accuracy | Curves precision | Curves recall | Images F1 | Diagrams F1 |
|---|---|---|---|---|---|---|
| dev | 134 | 80.6% (73–90) <sub>108/134</sub> | 83.2% (72–95) <sub>79/95</sub> | 98.8% (96–100) <sub>79/80</sub> | 69.1% | 52.6% |
| new | 374 | 71.9% (64–80) <sub>269/374</sub> | 77.3% (66–86) <sub>197/255</sub> | 86.8% (80–93) <sub>197/227</sub> | 38.5% | 65.0% |
| test | 212 | 87.3% (82–92) <sub>185/212</sub> | 91.8% (87–96) <sub>123/134</sub> | 92.5% (87–97) <sub>123/133</sub> | 82.5% | 69.8% |

Confusion matrix, all splits (rows = truth, columns = classifier):

| truth \ predicted | curves | images | diagrams |
|---|---|---|---|
| **curves** | 399 | 24 | 17 |
| **images** | 48 | 87 | 0 |
| **diagrams** | 37 | 32 | 76 |

11 crops were not figures. Why curve recall matters: a curve plot sent to *images* or *diagrams* is never extracted. Why curve precision matters less: a non-curve sent to Step 3 usually yields no data or is flagged.

## 3. Steps 2–3 · axes, curves, names and units (labelled sample of extracted figures)

A seeded random sample of figures that produced output was checked on review cards (original | overlay | series list). Counts per figure: real series, series found, spurious and duplicate/fragment series, series with correct values, legend names right/wrong, units read.

| Split | Figures | Axes calibrated (all panels) | Series recall | Recall per figure (median) | Series precision | Values correct (of found) | Duplicates / fragments |
|---|---|---|---|---|---|---|---|
| dev | 30 | 63.3% (37–90) <sub>19/30</sub> | 41.3% (18–77) <sub>131/317</sub> | 100.0% | 45.8% (35–78) <sub>127/277</sub> | 82.4% (72–100) <sub>108/131</sub> | 43.0% (12–54) <sub>119/277</sub> |
| new | 30 | 40.0% (21–58) <sub>12/30</sub> | 40.1% (26–55) <sub>103/257</sub> | 33.3% | 44.1% (27–63) <sub>108/245</sub> | 89.3% (81–97) <sub>92/103</sub> | 34.3% (16–52) <sub>84/245</sub> |
| test | 24 | 62.5% (24–86) <sub>15/24</sub> | 38.3% (22–63) <sub>75/196</sub> | 41.7% | 75.2% (67–84) <sub>76/101</sub> | 86.7% (75–100) <sub>65/75</sub> | 9.9% (1–24) <sub>10/101</sub> |
| tier A (vector) | 37 | 62.2% (42–79) <sub>23/37</sub> | 68.0% (58–79) <sub>223/328</sub> | 100.0% | 50.0% (38–72) <sub>212/424</sub> | 84.8% (76–96) <sub>189/223</sub> | 41.5% (19–54) <sub>176/424</sub> |
| tier C (image) | 47 | 48.9% (26–69) <sub>23/47</sub> | 19.5% (11–31) <sub>86/442</sub> | 25.0% | 49.7% (31–70) <sub>99/199</sub> | 88.4% (79–96) <sub>76/86</sub> | 18.6% (6–31) <sub>37/199</sub> |

| Split | Legend names: accuracy | Legend names: coverage | Units read (where printed) |
|---|---|---|---|
| dev | 83.3% (56–100) <sub>25/30</sub> | 10.4% (0–33) <sub>25/240</sub> | 50.0% (17–82) <sub>15/30</sub> |
| new | 61.4% (38–82) <sub>27/44</sub> | 16.0% (7–30) <sub>27/169</sub> | 45.2% (23–66) <sub>14/31</sub> |
| test | 70.0% (42–94) <sub>28/40</sub> | 18.5% (6–48) <sub>28/151</sub> | 70.6% (52–91) <sub>24/34</sub> |
| tier A (vector) | 73.9% (33–93) <sub>34/46</sub> | 16.9% (3–39) <sub>34/201</sub> | 56.7% (28–88) <sub>17/30</sub> |
| tier C (image) | 67.6% (53–83) <sub>46/68</sub> | 12.8% (6–24) <sub>46/359</sub> | 55.4% (37–67) <sub>36/65</sub> |

*Series precision* = (extracted − spurious − duplicates) / extracted. *Coverage* = curves named correctly / curves that have a legend entry.

**Does the verifier's flag mean worse results?** Share of real series extracted with correct values:

| Verifier | Figures | Correct series / real series |
|---|---|---|
| flagged for review | 17 | 14.7% (5–39) <sub>36/245</sub> |
| passed | 67 | 43.6% (33–55) <sub>229/525</sub> |

## 4. Context · experimental conditions from legend text

120 legend names sampled from the corpus run (seed fixed) with the conditions a reader would extract. All splits pooled (the parser was developed on dev and new legends).

| Conditions expected | Found | Precision | Recall | F1 |
|---|---|---|---|---|
| 49 | 46 | 78.3% | 73.5% | 75.8% |

| Quantity | Correct | Spurious | Missed |
|---|---|---|---|
| material | 5 | 0 | 8 |
| concentration | 3 | 0 | 3 |
| temperature | 6 | 0 | 0 |
| time | 5 | 0 | 1 |
| energy | 5 | 0 | 0 |
| length | 3 | 1 | 0 |
| other | 0 | 3 | 0 |
| frequency | 3 | 0 | 0 |
| cycle | 3 | 0 | 0 |
| potential | 2 | 0 | 0 |
| angle | 1 | 0 | 1 |
| MPCA | 0 | 1 | 0 |
| t | 0 | 1 | 0 |
| α | 0 | 1 | 0 |
| ηgeo | 0 | 1 | 0 |
| at | 0 | 1 | 0 |
| θн | 0 | 1 | 0 |

Errors (all):

- missed `material=NO2/BNGr-3` in “NO2/BNGr-3”
- missed `concentration=0.005` in “0.0050 mol dm-3”
- spurious `other=0.005` from “0.0050 mol dm-3”
- spurious `MPCA=32.0` from “MPCA = 32”
- missed `concentration=0.001` in “0.0010 mol dm-3”
- spurious `other=0.001` from “0.0010 mol dm-3”
- missed `time=0.0` in “t = 0 fs”
- spurious `t=0.0` from “t = 0 fs”
- missed `material=CgMIM Cl` in “CgMIM Cl”
- missed `concentration=0.0` in “0.0000 mol dm-3”
- spurious `other=0.0` from “0.0000 mol dm-3”
- spurious `length=175.0` from “100 < r < 175 nm”
- spurious `α=0.0` from “α = 0.0”
- spurious `ηgeo=0.0` from “ηgeo = 0”
- spurious `at=0.0` from “^at = 0 me V”
- missed `material=NO/BNGr-3` in “NO/BNGr-3”
- missed `material=CgMImHSO4` in “CgMImHSO4”
- missed `angle=30.0` in “θн = 30 ·”
- spurious `θн=30.0` from “θн = 30 ·”
- missed `material=C4MImHSO4` in “C4MImHSO4”
- missed `material=CgMIM Br` in “CgMIM Br”
- missed `material=CgMImBr` in “CgMImBr”
- missed `material=WS2` in “WS2”

## 5. Context · tables (PyMuPDF find_tables + validator)

Candidates labelled on page renders: data table (full or partly boxed), text-only table, not a table. All candidates outside figures were labelled (new: a seeded sample of 40) plus a sample of those inside figures. *Kept* = validator status accept or review.

| Split | Candidates | Real data tables | Kept precision | Kept recall | Accept precision | Real tables boxed only partly |
|---|---|---|---|---|---|---|
| dev | 30 | 9 | 100.0% (100–100) <sub>8/8</sub> | 88.9% (40–100) <sub>8/9</sub> | 100.0% (100–100) <sub>1/1</sub> | 33.3% (0–55) <sub>3/9</sub> |
| new | 50 | 7 | 100.0% (100–100) <sub>3/3</sub> | 42.9% (0–69) <sub>3/7</sub> | 100.0% (100–100) <sub>3/3</sub> | 28.6% (0–100) <sub>2/7</sub> |
| test | 31 | 22 | 100.0% (100–100) <sub>17/17</sub> | 77.3% (17–100) <sub>17/22</sub> | 100.0% (100–100) <sub>16/16</sub> | 9.1% (0–33) <sub>2/22</sub> |

## 6. Accuracy of values (image method vs exact vector data)

On figures that are vector drawings, the exact vector reading is ground truth for the image method on the same figure (no human labels needed). Errors in % of the axis span. Source: `python -m src.evaluation.run_eval` ([results.md](results.md)).

| Measure | Median | p95 | Within 1% |
|---|---|---|---|
| Calibration (Step 2 OCR) | 0.270 | 7.653 | 90.3% |
| Trace (Tier C colour tracing) | 0.739 | 21.504 | 56.7% |

Coverage: 67.8% of the true curve points have a traced point within 1% of the span.

## 7. Combined: from a curve in a paper to a correct row in the workbook

Chained estimate for a curve plot in a PDF. Each factor is measured above on the dev+new+test labels; the product assumes the stages fail independently, which is optimistic.

| Stage | Rate |
|---|---|
| Figure detected (recall) | 96.0% |
| Curve plot classified as curves (recall) | 90.7% |
| Series of an extracted figure found (recall) | 40.1% |
| Found series with correct values | 85.8% |
| **End to end: real curve → correct data** | **30.0%** |

Not in the chain: curve figures for which Step 3 produced nothing (counted in the corpus statistics: about a third of curve figures). The sample in section 3 contains only figures with output, so the end-to-end rate over *all* curve plots is lower still; see section 8.

## 8. Yield over the whole corpus (no labels needed)

| Split | Curve figures | Vector (exact) | Image traced | No data |
|---|---|---|---|---|
| dev | 96 | 40 (42%) | 30 (31%) | 26 (27%) |
| new | 259 | 80 (31%) | 75 (29%) | 104 (40%) |
| test | 139 | 10 (7%) | 46 (33%) | 83 (60%) |

## 9. Ask: “extract the mechanical properties” on the frozen test papers

Answer key: 492 reported values (property, value, sample) in the 14 test papers, typed from the page images (tables, text, numbers printed on a bar chart). Thresholds, model errors and percentage changes are not facts. A returned value is correct when paper, property and value (±1%) match a fact; precision counts table and text values (not dropped); figure values are curve points and are reported separately.

| Parser | Papers | Precision | Recall | F1 |
|---|---|---|---|---|
| rules | all 14 test papers | 98.8% <sub>410/415</sub> | 86.4% <sub>425/492</sub> | 92.2% |
| rules | without 2405.08900 (its 396 table cells dominate) | 73.7% <sub>14/19</sub> | 30.2% <sub>29/96</sub> | 42.8% |

By source (table: 396 of 398 values match a fact; text: 14 of 17 values match a fact; figure: 157 of 1113 values match a fact). Figure values are points along curves, so most cannot match a single reported value.

## 10. Ask: understanding the request (40 requests, half of them colloquial)

Each request has the expected properties (dictionary names) and materials, written before running any parser (`data/labels/raw/prompts.txt`). q1–q20 name the property; q21–q40 describe it (“how stiff…”, “how much can it stretch…”).

| Parser | Exact property set | Property precision | Property recall | Materials found |
|---|---|---|---|---|
| rules | 50.0% <sub>20/40</sub> | 83.0% | 68.4% | 70.6% <sub>12/17</sub> |
| model only (local) | 35.0% <sub>14/40</sub> | 64.2% | 59.6% | 82.4% <sub>14/17</sub> |
| rules, model if no property (local) | 60.0% <sub>24/40</sub> | 78.0% | 80.7% | 76.5% <sub>13/17</sub> |

## 11. Micrograph prototype (the TEM-image-analyzer skill's workflow)

60 figures of class *images* in the test papers. Scale labels printed in each figure were labelled by eye.

| Scale bar | Figures |
|---|---|
| printed and read correctly | 26 of 50 (52.0%) |
| printed, read with a wrong length | 0 |
| printed, not found | 24 |
| none printed, none reported | 10 |
| none printed, but one reported | 0 |

| Figure kind (labelled) | Figures | Particles segmented anyway |
|---|---|---|
| map | 7 | 7 |
| micrograph | 30 | 30 |
| mixed | 12 | 12 |
| not | 11 | 11 |

Segmentation runs on every figure it is given, including schematics and colour maps: the prototype has no check that the input is a micrograph, and the 'images' class mixes micrographs, maps and renders.
