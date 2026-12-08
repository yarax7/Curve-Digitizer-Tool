# Agent log

**Goal:** Request: JSC material specific information

**Planner:** rules. **Skills chosen:** curve-extraction, property-request, table-extraction.

| # | skill | action | target | why | result | s |
|---|---|---|---|---|---|---|
| 1 | planner | rules | goal | goal: Request: JSC material specific information | skills: curve-extraction, property-request, table-extraction | 0.0 |
| 2 | paper-intake | add_papers | inputs | every run starts from papers | 1 paper(s) | 0.0 |
| 3 | figure-finding | find_figures | Zeng_2010 | figure skills need the paper's figures | error: TypeError: cannot unpack non-iterable numpy.int32 object | 1.3 |
| 4 | table-extraction | extract_tables | Zeng_2010 | the request can be answered from tables | 0 table(s) kept | 12.4 |
| 5 | property-request | answer_request | papers | the goal is a request in words | 0 value(s): 0 accept, 0 review | 343.7 |
| 6 | quality-review | review | run | every run lists what a person must check | 0 curves accept, 0 review, 0 drop; 0 item(s) to check | 0.0 |
| 7 | dataset-builder | build_dataset | run | every run ends with the dataset package | package: 0 series, 0 points | 0.2 |
