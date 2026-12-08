---
name: micrograph-analysis
description: Calibrate microscopy images (TEM, SEM, optical) from their scale bar - find the bar, read its label such as 200 nm, compute nm per pixel - and attempt particle or grain size statistics. Use only for figures classified as images, and only when the goal involves sizes, grains, particles, scale or microstructure.
metadata:
  step: "3c"
  tools: analyze_micrograph
  optional: "true"
---

# Micrograph analysis

**Purpose.** The workflow of the tem-image-analyzer skill (a5c-ai/babysitter), implemented in
`src/images/micrograph.py`:
1. scale bar → nm/px;
2. threshold + watershed;
3. equivalent diameter and Feret statistics.

## How to run

```powershell
python -m src.agent.tools analyze_micrograph --run runs/<name> --paper <id> --figure <figure>
```

Returns `{"scale_bar": {"label", "length_nm", "length_px"}, "nm_per_px", "particles": {...}, "warnings"}`.
An overlay image is written to `data/micro_output/<id>/`.

## Trust only the scale

- **Scale-bar reading:** 26 of 50 labelled micrographs read, **0 wrong**. A returned `nm_per_px` can
  be used.
- **Particle statistics are not reliable** on published micrographs: generic segmentation fails.
  Report them as *experimental, needs review*. Never put them in the dataset as accepted values.
- **Multi-panel figures** share one scale bar: there is a warning, and the scale may not apply to
  every panel.
