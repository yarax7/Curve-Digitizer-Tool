# Trained curve model (tier C_model)

**Why.** The 16 Oct statistics showed that the hand-made colour rules for raster figures (tier C)
overfit: they find every curve of a figure on the 15 papers they were built on, but only 33–42% on
unseen papers (median per figure). This model learns the same job, "which pixels are which curve",
from data instead of rules.

**What it does and does not do.** Axes, ticks and calibration still come from Step 2 (OCR). The
model only replaces the colour tracing: it marks curve pixels and separates the curves, so black
and white figures, markers and curves that cross can be handled. Results:
[curve_model_eval.md](curve_model_eval.md).

## Results in short (20 Oct, full tables in [curve_model_eval.md](curve_model_eval.md))

Measured against exact vector curves, on papers the model never saw (pixel space, same Step 2 axes for all):

| | rules (tier C) | model alone | **hybrid** (deployed) | DePlot (pretrained) |
|---|---|---|---|---|
| Curve recall, new papers (75 figures) | 28% | 27% | **30%** | 3%* |
| Curve recall, test papers (9 figures) | 42% | 46% | **46%** | 12%* |
| Series precision, test papers | 75% | 79% | **90%** | 33%* |
| Point precision, test papers | 89% | 82% | **94%** | 57%* |

\* DePlot on single-panel figures only, in value space (it cannot assign values to panels).

- **The model alone does not beat the rules.** It finds more curve pixels (point coverage on dev
  57% vs 50%), but separates neighbouring curves of a dense palette less well than colour does.
- **The hybrid is the best version, but the margin is small.** Colour tracing runs inside the
  model's curve mask, and the model separates curves where there is no colour. It matches or
  slightly beats the rules everywhere, with clearly higher precision on test. The recall gains
  (+2 to +4 points) are inside the confidence intervals.
- **No overfitting gap.** The model trained without the new papers (curvenet_dev) scores the same
  on them as the model trained with them (curvenet_full).
- **The off-the-shelf model is far behind.** DePlot finds 3–12% of curves. Pretrained chart models
  are built for simple business charts, not dense scientific plots.
- **The real bottleneck on unseen papers is Step 2, not curve tracing.** Only 14% of the true curve
  points of the test figures lie inside the plot areas Step 2 detects; for new papers it is 66%, for
  dev 82%. No tracer can find curves outside those areas. This is where the next effort should go.
- **Disclosure:**
  - The post-processing (legend masking, joining pieces, the marker rule, the hybrid) was tuned
    while looking at **dev** figures. Before that, one look at 6 **test** figures motivated the
    first fixes (legend masking and joining pieces).
  - The final numbers were computed once, after the code was frozen.

## 1. Training data (no hand labelling)

| Source | How the labels are made | Count |
|---|---|---|
| Synthetic plots (`src/curve_model/synth.py`) | matplotlib draws random scientific plots; each curve is rendered alone to get its exact pixels | 3,000 |
| Real paper figures (`src/curve_model/real.py`) | figures whose curves are exact in the PDF vector layer: ink pixels on each vector curve, in its colour | 37 (dev) / 112 (dev + new) |

The synthetic plots vary what papers vary:
- 1–3 panels and 1–10 curves;
- colour, black-and-white and gray palettes;
- dashed and dotted lines, filled and hollow markers;
- gridlines, legends over the data, error bars, reference lines and text annotations;
- log axes;
- 90–220 dpi.

Legend swatches, error bars, gridlines and text are labelled background, so the model learns to
ignore them.

Augmentation: scale 0.6–1.4, grayscale, blur, JPEG compression.

**Leakage rules.**
- The frozen test split is never used for training: the code refuses it.
- Each trained model's card (`models/<name>.json`) lists the exact real figures it saw.
- The evaluation marks any split a model was trained on.

## 2. Network

`src/curve_model/net.py`:
- A U-Net of 3.7 M parameters, trained from scratch (no pretrained download, so it works offline).
- **Output 1:** the probability that a pixel is part of a data curve (binary cross-entropy + Dice loss).
- **Output 2:** an 8-dimensional embedding per pixel, trained with the discriminative loss
  (De Brabandere et al., 2017). Pixels of one curve lie close together; different curves lie at
  least 3 units apart. This separates curves of the *same colour*, which colour rules cannot.

Training (`src/curve_model/train.py`):
- 6,000 steps of batch 8 on 384×384 crops (AdamW, one-cycle learning rate);
- RTX 4070, see the model card for the time.

## 3. From pixels to series (`src/curve_model/infer.py`)

Deployed mode, **hybrid** (`MODE = "hybrid"`):
- **Colour panels:** the rule tier's colour tracing runs only on pixels the model marks as curve,
  so gridlines, text, legends and the frame are already removed.
- **Black-and-white or single-colour panels** (where colour finds nothing): the model's own
  separation, by the steps below.

Model mode (`hybrid:` / `model:` prefixes in the evaluation):

1. **Predict** the whole figure (padded to a multiple of 16).
2. **Restrict** to each panel's data box from Step 2.
3. **Group** curve pixels by embedding (greedy mean-shift on the GPU).
4. **Trace** each group:
   - many small round blobs become a marker series, one point per marker;
   - otherwise column runs are traced, as the rule tier does.
5. **Convert** to data values with the Step 2 calibration.
6. **Name** the curve from the legend when the curve's colour matches a legend swatch.

## 4. In the pipeline

- **Tier order:** `A` vector → `B` LaTeX source → `M` curve model → `C` colour rules. The model tier is on
  when `models/curvenet.pt` exists. Force the tiers with `run_step3 --tiers ABC` (rules only) or `ABMC`.
- **Method label:** results have `tier: "C_model"` and `traced_by: "model"`; the dataset's `method` column
  says `C_model`.
- **Confidence:** starts at 0.70, as for any image method.
- **Retries:** the checker's "re-trace with stricter colours" applies only to the colour rules.

## 5. Commands

```powershell
python -m src.curve_model.synth --n 3000                      # synthetic training data
python -m src.curve_model.real --splits dev new               # real masks from vector figures
python -m src.curve_model.train --name curvenet_dev --real-splits dev
python -m src.curve_model.train --name curvenet_full --real-splits dev new
python -m src.curve_model.evaluate --models model:curvenet_dev hybrid:curvenet_dev hybrid:curvenet_full --deplot
copy models\curvenet_full.pt models\curvenet.pt              # deployed: curvenet_full, hybrid mode
```

## 6. Baseline: an existing pretrained model

DePlot (google/deplot, Liu et al., 2023) is a public pretrained model that writes the data table
behind a chart image. It is the off-the-shelf answer to "use a trained model for the curves" and is
compared on the same figures (`--deplot`). Two other well-known line-chart models were checked and
not run:
- **LineFormer** (ICDAR 2023): depends on mmdetection 2 / mmcv-full, which have no builds for
  Python 3.13 on Windows.
- **ChartOCR:** an old research codebase, not maintained.
