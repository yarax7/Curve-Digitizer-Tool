---
name: quality-review
description: Collect everything in a run that a person must check - curves with review or drop status, figures the checker flagged, figures with no data and why, tables sent to review, experimental micrograph statistics - with the reason for each. Use after extraction and before building the dataset, so the researcher sees what is trustworthy.
metadata:
  step: "5"
  tools: review
  optional: "false"
---

# Quality review

**Purpose.** No value goes into a training dataset without a status. This skill lists what is not
`accept`, groups it by reason, and gives the researcher a short checklist. It applies the
confidence policy of the scientific-data-extraction skill:
- one method: at most 0.70;
- two methods agree: raised;
- impossible values: capped.

## How to run

```powershell
python -m src.agent.tools review --run runs/<name>
```

Returns `{"curves": {"accept", "review", "drop"}, "items": [{"where", "what", "reason"}], "by_reason": {...}}`.

## What to tell the researcher

- How many curves are ready (`accept`) and how many need a look (`review`).
- The top reasons:
  - "traced from image" (normal for raster figures);
  - "verifier doubts the curve";
  - "fragment";
  - "no unit".
- Figures with **no data**, and why: no axes read, schematic, not a plot.
- **Do not fix values here.** Corrections are made in the web app's review screen
  (`python -m src.app.web`), which records them.
