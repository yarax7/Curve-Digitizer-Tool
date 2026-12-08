---
name: paper-intake
description: Bring scientific papers into a run - local PDF files, folders of PDFs, or arXiv ids - and give each a paper id. Use first, whenever a task starts from papers; refuse arXiv ids in offline mode.
metadata:
  step: "0"
  tools: add_papers
  optional: "false"
---

# Paper intake

**Purpose.** Every later skill works on *paper ids*. This skill turns what the researcher gives
(PDF files, a folder, arXiv ids such as `2405.08900`) into paper ids in `data/pdfs/` and records them
in the run.

## How to run

From the `Code/` folder:

```powershell
python -m src.agent.tools add_papers --run runs/<name> --inputs my_papers\ 2405.08900 paper.pdf
```

Returns `{"papers": [ids], "added": n}`. The run folder is created if it does not exist.

## Rules

- **PDF files and folders** are copied into `data/pdfs/`; the file name (without `.pdf`) becomes the id.
- **arXiv ids** are downloaded and need the internet. In offline mode (`--offline`, or
  `python -m src.app.offline`), refuse them and ask for the PDF instead.
- **A known paper id** (already in `data/pdfs/`) is accepted as is.
- **Papers of the frozen test split** (manifest field `test-mech`) may be processed, but never use
  them to change rules or retrain models.

## Next

`figure-finding` for every paper.
