---
name: dataset-builder
description: Write the run's dataset package - points.csv (training-ready), series.csv, tables.csv, micrographs.csv, the Excel workbook, per-paper JSON and a manifest with input hashes and models - and, with a data definition, a dataset.csv in the definition's variables and units. Use as the last step of every run.
metadata:
  step: "6"
  tools: build_dataset
  optional: "false"
---

# Dataset builder

**Purpose.** Hand over the data in the documented format (`docs/dataset_format.md`).

A **data definition** (`definitions/*.json`) says what a model will predict and from what, with
units, for example stress [MPa] from strain [%], temperature and strain rate. Curves that do not fit
are listed with the reason.

## How to run

```powershell
python -m src.agent.tools build_dataset --run runs/<name>
python -m src.agent.tools build_dataset --run runs/<name> --definition stress_strain
```

Returns the manifest's counts and the list of files written.

## Rules

- **Only `accept` and `review` curves are written** to `points.csv`; `drop` curves stay in
  `series.csv` with the reason.
- **Values stay in the paper's units** in `points.csv`. `dataset.csv` converts them to the
  definition's units, and marks assumed units in `notes`.
- **The manifest records:**
  - the SHA-256 of every input PDF and of the curve model, so a dataset can be reproduced;
  - the skills the agent used.
