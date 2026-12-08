---
name: table-extraction
description: Extract the tables printed in a paper (property tables, compositions, test results) with PyMuPDF, validate that they are real tables (not tick labels or reference lists), and split multi-line cells. Use when the goal needs tabulated values - most requests for material properties - or to include tables in the dataset package.
metadata:
  step: "3b"
  tools: extract_tables
  optional: "true"
---

# Table extraction

**Purpose.**
- PyMuPDF `find_tables()` reads the tables on each page.
- A validator marks each candidate accept/review/drop. It drops numbers inside figures and
  reference lists, and sends merged-column tables to review.
- `property-request` then matches column headers to properties.

## How to run

```powershell
python -m src.agent.tools extract_tables --run runs/<name> --paper <id>
```

Returns `{"tables": [{"table_id", "page", "status", "n_rows", "header"}], "kept": n}`; the rows are
saved in the run record.

## Quality and limits

- 100% of kept candidates are real tables.
- Recall of real tables: 89% (dev), 43% (new), 77% (test).
- **Tables without ruling lines are often missed.** PyMuPDF4LLM reads 35 of the 46 missed values
  (`docs/skills_evaluation.md`); it is not wired in yet.
- Confidence of table values follows the scientific-data-extraction skill's ladder:
  - 0.70 for one method;
  - +0.10 when pdfplumber reads the same cell.
