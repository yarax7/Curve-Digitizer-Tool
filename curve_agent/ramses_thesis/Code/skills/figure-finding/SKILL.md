---
name: figure-finding
description: Find every figure in a paper's PDF, crop it, and classify it as curves (plots with numeric axes), images (micrographs, photos) or diagrams. Use once per paper before any figure skill; its classes decide which skill handles each figure.
metadata:
  step: "1"
  tools: find_figures
  optional: "false"
---

# Figure finding

**Purpose.** Step 1 of the pipeline:
- surya layout detection finds figure regions on 200 DPI page renders;
- boxes grow to include clipped axis labels, never captions;
- CLIP classifies each crop zero-shot into `curves`, `images` or `diagrams`.

## How to run

```powershell
python -m src.agent.tools find_figures --run runs/<name> --paper <id>
```

Returns `{"paper", "figures": [{"figure", "page", "class", "class_confidence"}], "by_class": {...}}`.
Results are cached in `data/figures/<id>/`; a second call costs nothing.

## Route each figure by class

| Class | Skill | Why |
|---|---|---|
| `curves` | `curve-extraction` | plots with numeric axes hold the data |
| `images` | `micrograph-analysis`, only if the goal needs sizes or scales | microscopy: scale bars, particle sizes |
| `diagrams` | none | schematics hold no numeric data; record the skip |

## Quality

Measured on the reference labels (`docs/pipeline_stats.md`):
- detection F1 89–95%;
- class accuracy 72–87%.

A curve figure classified as `images` is the most common error. If a researcher says a figure is
missing, look in the `images` class first.
