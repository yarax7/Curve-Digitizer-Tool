# Agent log

**Goal:** Extract all data from the papers' figures and tables into a dataset

**Planner:** rules. **Skills chosen:** curve-extraction, table-extraction.

| # | skill | action | target | why | result | s |
|---|---|---|---|---|---|---|
| 1 | planner | rules | goal | goal: Extract all data from the papers' figures and tables into a dataset | skills: curve-extraction, table-extraction | 0.0 |
| 2 | paper-intake | add_papers | inputs | every run starts from papers | 1 paper(s) | 0.0 |
| 3 | figure-finding | find_figures | zeng2010 | figure skills need the paper's figures | 4 curves | 511.4 |
| 4 | curve-extraction | extract_curves | zeng2010/fig_p2_1 | figure classified as curves | tier -: 0 curve(s), 0 accept, needs review | 2238.4 |
| 5 | axis-reading | read_axes | zeng2010/fig_p2_1 | curve extraction gave no data: find out why | 1 complete panel(s) of 1; no warnings | 312.0 |
| 6 | curve-extraction | extract_curves | zeng2010/fig_p3_1 | figure classified as curves | tier C_model: 9 curve(s), 0 accept, needs review | 16.1 |
| 7 | curve-extraction | extract_curves | zeng2010/fig_p4_1 | figure classified as curves | tier A_vector: 3 curve(s), 3 accept | 22.3 |
| 8 | curve-extraction | extract_curves | zeng2010/fig_p5_1 | figure classified as curves | tier A_vector: 11 curve(s), 11 accept | 8.9 |
| 9 | table-extraction | extract_tables | zeng2010 | tables go in the dataset package | 0 table(s) kept | 12.5 |
| 10 | quality-review | review | run | every run lists what a person must check | 14 curves accept, 9 review, 0 drop; 11 item(s) to check | 0.0 |
| 11 | dataset-builder | build_dataset | run | every run ends with the dataset package | error: IllegalCharacterError: Fig. 3. Deviator stress versus axial strain recorded in triaxial tests on JSC-1A density=1,659 kg/m3 cannot be used in worksheets. | 0.2 |
