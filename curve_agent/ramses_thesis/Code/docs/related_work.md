# Related work and positioning

Prepared for discussion with the thesis committee. It covers what already exists, what this project
measured on its own corpus, and where the contribution sits. Everything marked **measured** was
run on this project's 15-paper corpus; the scripts are named so the numbers can be reproduced.

## 1. Paper2Agent (Nature, 2026)

Miao, Davis, Zhang, Pritchard & Zou, *Reimagining research papers as interactive and reliable AI
agents*, Nature (published 16 Sept 2026), doi:10.1038/s41586-026-11044-y.
Code: https://github.com/jmiao24/Paper2Agent

**What it does.** Converts a paper plus its public code repository into an MCP server whose tools
run the paper's methods. It is built on Claude Code's Agent SDK: an orchestrator dispatches
sub-agents through six steps:
1. locate the code;
2. set up the environment;
3. discover tutorials;
4. execute and audit the tutorials;
5. extract tools, then test and refine them;
6. assemble the MCP server.

The central mechanism is that tutorials are the unit of extraction. Their outputs become the test
ground truth, and tools that keep failing are removed.

**Reported results.**
- 74 of 100 computational-biology papers were agentified, yielding 593 validated tools.
- 91.2 ± 1.6% accuracy on 300 benchmark questions, against 80.3% for Claude Code working directly
  on the repository.
- About 45 minutes and $14 per paper, on a laptop.

**What it does not do.** It never reads figures. The full text contains no figure, chart, plot or
vision processing; "figures" appear only as outputs produced by running tutorial code. For papers
without executable code it still exposes a *resource layer* (manuscript, supplementary tables,
datasets), which scored 89% on synthesis questions. That layer is text, tables and data; figure
content is outside it. Its main failure mode is papers with missing code or data. For those papers,
figures are often the only place the numbers exist.

**Use in this project.**
- **Adopted, as patterns:**
  - the stages of the pipeline become tools, exposed as an MCP server (`src/mcp_server/figure2data.py`);
  - a verifier that checks every result and flags it for review instead of trusting it (`verify.py`);
  - its evaluation design: ground truth, repeated runs, and ablations that remove one component at
    a time (`run_eval.py`).
- **Not adopted, as code:** its code turns code repositories into MCP servers, which is a
  different input.

**Positioning sentence.** Paper2Agent makes a paper's *code* callable; its resource layer does not
cover the *figures*, which is where papers without code keep their quantitative results. This
project fills that gap.

## 2. Existing AI chart-to-data work ("Anthropic already did this")

- **PlotPick** (Carstensen, April 2026). Batch extraction from scientific figures with a
  vision-language model (default: Claude Haiku).
  - Recall on ChartX: 88.5–95.8% across models (Claude Sonnet 4.6: 92.0%).
  - RMSF1 on PlotQA: 96.3–99.1%.
  - Beats DePlot, which scores 70.5% on ChartX.
  - Reported weakness: charts whose values must be read from the axis scale, with "scale and
    magnitude errors".
- **PlotExtract** (arXiv 2503.12326). Claude 3.5 Sonnet extracts the data, then writes code that
  re-plots it for a visual check.
  - Precision/recall 92.7% / 91.3%.
  - Mean absolute error about 2.4–2.9% of the axis.

So general "image of a chart → table" with a large model is solved and published. Both papers
share three properties:
1. They rasterize the figure and ask a model to estimate values.
2. They evaluate mainly on generated chart benchmarks.
3. Neither produces values that can be checked independently of the model.

Paper2Agent itself runs entirely on Anthropic's stack (Claude Code Agent SDK, Claude Sonnet 4) and
was still publishable in Nature. The contribution was the system, the method and the evaluation,
not the model. Building on Claude is therefore not in itself an objection to novelty.

## 2b. Elhuyar (AAAI 2026): the closest work to this project's goal

Jacobson et al., *A Multi-Agent Human-LLM Collaborative Framework for Closed-Loop Scientific
Literature Summarization*, arXiv 2604.01452 (Purdue / Oak Ridge). Attached by the student; shared
by the professors.

**What it does.** A scientist gives a corpus, a question and a **data definition** (required and
preferred variables with units). Agents then work in sequence:
1. a yes/no filter agent keeps relevant papers;
2. an extractor agent pulls numbers out of the text;
3. **iterative consensus scoring** runs the extraction k = 10 times — values found ≤ 2 times are
   dropped, 3–5 go to a human inspector, more are accepted;
4. a model agent fits linear or exponential models;
5. a report agent answers the question.

Deployed on helium bubbles in irradiated tungsten: 64 papers → **14 data points from 5 papers**.

**The key sentence for us:** *"Only the text of these PDFs was made available to our system –
figures were excluded."*

**Relation to this project.** Elhuyar is the text half of the same goal (literature → dataset →
model); this project is the figure half. Ideas adopted:
- **Data definition:** `definitions/*.json`, with units and required/preferred inputs.
- **Consensus confidence with a human middle band:** accept / review / drop.
- **Consensus over k LLM runs** in the optional LLM agent.
- **Specialised agents with clear inputs and outputs:** `src/agents/`.

What this project adds:
- figures as a data source, giving many points per curve instead of single values from text;
- exact extraction where the PDF is vector;
- a verifier;
- a web app plus a CLI.

## 2c. Tools suggested by the professors

| Tool | What it is | Decision |
|---|---|---|
| **PyMuPDF** | PDF library: text with positions, vector drawings, images, tables (`find_tables`), OCR hook | Already the core of Tier A. Now also used for **tables** (`src/context/tables.py`, with validation: of 17 candidates on the original corpus, the real ones are kept or sent to review and tick-label/reference "tables" are dropped). AGPL licence (open-source use is fine). |
| **PDF-Extract-Kit** (OpenDataLab) | Layout detection (DocLayout-YOLO), formula detection and recognition (UniMERNet), OCR (PaddleOCR), table recognition (StructTable) | **Not adopted now.** It does **not** extract data from charts. It needs Python 3.10, while we use 3.13. AGPL. Its authors recommend MinerU for end-to-end use. Recorded as a future option for Step 1 layout and for tables with merged columns. |
| **arXiv cond-mat.mtrl-sci recent** | Newest materials-science papers (about 50–60 per day) | Used to grow the corpus: `fetch_papers --recent cond-mat.mtrl-sci --max 40`. |
| **`arxiv` (PyPI)** | Python wrapper for the arXiv API (paging, retries, 3-second delay) | Adopted: `src/corpus/fetch_papers.py` now searches with it. Version 4 has no download helper; our verified downloader fetches the PDFs. |
| **scientific-data-extraction skill** (jkitchin/skillz) | Agent instructions: tool hierarchy for PDFs/tables/graphs, multi-method validation, confidence ladder | Confidence ladder and plausibility ranges **adopted** in Ask; PyMuPDF4LLM table fallback to adopt next; its graph digitization (manual or LLM vision) is less exact than ours. Details: [skills_evaluation.md](skills_evaluation.md) |
| **tem-image-analyzer skill** (a5c-ai/babysitter) | Agent instructions: scale-bar calibration, threshold + watershed, particle statistics | Implemented as a prototype (`src/images/micrograph.py`): scale bars read correctly in 26/50 figures with no wrong lengths; generic segmentation not usable on published micrographs. Details: [skills_evaluation.md](skills_evaluation.md) |

## 3. What this project measured

### Figure sources (measured)

| Finding | Number | Script |
|---|---|---|
| Papers with arXiv LaTeX source | 8 of 15 (7 are PDF-only) | `src/corpus/fetch_source.py` |
| Curve figures that are **vector inside the paper PDF** | 49 of 96 (51%), including PDF-only papers | Tier A router |
| Figures Tier B (LaTeX source) added beyond Tier A | 0 | `run_step3 --tiers AB` |

The professor's advice to use the LaTeX source is right in spirit: don't work from rasterized
pages. The stronger version of it is to read the PDF's own vector layer. That works for every paper
with vector figures, source or not. The source still helps with captions, figure isolation, and
original-resolution raster images.

### Accuracy (measured)

| | Median error | Within 1% of axis span |
|---|---|---|
| Tier A (vector) on synthetic plots with exact truth | 0.00% (11 of 12 plots) | 100% of calibration points |
| Step 2 OCR calibration vs exact vector data, same real figures | 0.27% | 94% |
| Tier C colour tracing vs exact vector data, same real figures | 0.59% | 64% (p95 17%) |
| Published VLM extraction (PlotExtract) | about 2.5% MAE | not reported |

These rows are not strictly comparable: they use different figures and different metric
definitions. The PlotExtract row is their number on their data. A same-data comparison is possible
with the optional AI tier (`run_eval --vlm-runs N`) once API access exists.

### The "red dot" calibration question (measured)

- **Two reference points per axis are enough.** Fitting with only the extreme two ticks predicts
  the ticks in between with 0.16% median error, and 96% of them within 1%.
- **The origin cannot be required.** Only 63% of axes include 0.
- **The ticks in between are the error detector.** The worst two-point errors (18.6%) came from two
  sub-decade log axes read as linear, and only the interior ticks exposed them (R² 0.945). Both are
  now fixed.
- **Mark the tick mark, not the label.** Ablation on synthetic plots: p95 calibration error is
  0.11% on tick marks vs 0.38% on label centres (`run_eval.py`, section 3).

## 4. Proposed contribution (draft, pending professor approval)

Exact, verifiable extraction of data from real scientific figures. It uses the document's own
structure where it exists (the vector layer, for about half of real figures) and AI or computer
vision only where it does not. Every value carries a self-check. It is evaluated on a ground-truth
benchmark of complex engineering curves, with free exact ground truth coming from vector figures.

## Sources

- Paper2Agent: https://www.nature.com/articles/s41586-026-11044-y · https://github.com/jmiao24/Paper2Agent · preprint https://arxiv.org/abs/2509.06917
- PlotPick: https://arxiv.org/abs/2605.06021
- PlotExtract: https://arxiv.org/abs/2503.12326
