# Agent log

**Goal:** Extract all data from the papers' figures and tables into a dataset

**Planner:** rules. **Skills chosen:** curve-extraction, table-extraction.

| # | skill | action | target | why | result | s |
|---|---|---|---|---|---|---|
| 1 | planner | rules | goal | goal: Extract all data from the papers' figures and tables into a dataset | skills: curve-extraction, table-extraction | 0.0 |
| 2 | paper-intake | add_papers | inputs | every run starts from papers | 1 paper(s) | 0.0 |
| 3 | figure-finding | find_figures | Zeng_2010 | figure skills need the paper's figures | error: TypeError: cannot unpack non-iterable numpy.int32 object | 19.3 |
| 4 | table-extraction | extract_tables | Zeng_2010 | tables go in the dataset package | 0 table(s) kept | 12.8 |
| 5 | quality-review | review | run | every run lists what a person must check | 0 curves accept, 0 review, 0 drop; 0 item(s) to check | 0.0 |
| 6 | dataset-builder | build_dataset | run | every run ends with the dataset package | package: 0 series, 0 points | 0.7 |
