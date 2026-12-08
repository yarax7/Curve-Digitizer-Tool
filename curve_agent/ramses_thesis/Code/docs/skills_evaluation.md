# Two agent skills, checked against this project

The professors suggested two "skills": instruction files that tell an AI agent such as Claude Code how
to do a task. Names alone were ambiguous, so the closest public matches were evaluated.

| Skill | Where | What it is |
|---|---|---|
| **scientific-data-extraction** | [jkitchin/skillz](https://github.com/jkitchin/skillz) `skills/research/scientific-data-extraction` (John Kitchin, CMU) | A guide: pick tools by input format (PDF, HTML, image), escalate from quick to deep methods, validate with several methods, score confidence. No code of its own. |
| **tem-image-analyzer** | [a5c-ai/babysitter](https://github.com/a5c-ai/babysitter) `library/specializations/domains/science/nanotechnology/skills/tem-image-analyzer` | A one-page guide for TEM images: calibrate from the scale bar, threshold + watershed, size statistics; plus crystallography. No code. |

Neither skill can be "installed into" the pipeline: both are instructions for an agent, not
libraries. Their ideas were tested by implementing them and measuring the result on this project's
labelled data (the numbers are in [pipeline_stats.md](pipeline_stats.md)).

## 1. scientific-data-extraction

| Idea in the skill | What we did | Result | Verdict |
|---|---|---|---|
| **Confidence ladder**: one method ≤ 0.7, two methods agree 0.8, + LLM 0.9, + database 0.95 | Adopted in Ask (`src/ask/sources.py`): a table value read by PyMuPDF starts at 0.70, +0.10 when pdfplumber reads the same number in the same region, +0.10 when the text states the same value; out-of-range → 0.2 | In the test papers 396 of 398 accepted table values are correct | **Adopted.** Fits the existing accept / review / drop policy |
| **Plausibility check**: flag values outside expected ranges | Every property in `definitions/properties.json` has a plausible range | Drops model-error tables read as properties (R² = 0.91 as "yield strength") | **Adopted** |
| **Several table tools** (Camelot, Tabula, pdfplumber) | Compared on the property tables PyMuPDF missed (`python -m src.evaluation.table_tools`) | Answer-key values read: PyMuPDF (lines) 10/46, PyMuPDF (text) 25/46, pdfplumber (lines) 0/46, **pdfplumber (text) 40/46**, **PyMuPDF4LLM 35/46**. But pdfplumber-text also reports a "table" on all 17 pages that have none; PyMuPDF4LLM on 1 | **Adopt next**: PyMuPDF4LLM as a fallback on pages whose caption says "Table". Not switched on yet: the gap was found on the test papers, so it must be measured on a fresh set |
| **PyMuPDF4LLM** for quick text | Used inside the comparison above | Good tables-as-markdown, fast | Adopt with the table fallback |
| **Graph digitization**: WebPlotDigitizer (manual) or LLM vision | Already covered, more exactly: vector reading (exact) and calibrated tracing; the optional Claude vision tier exists | The skill states "graph digitization is approximate". Here, vector figures are exact | **Not needed**. Our figure work goes beyond the skill |
| **ChemDataExtractor v2 / OpenChemIE** for chemistry text | Not installed: they need older Python (3.8–3.10) and heavy dependencies; this project runs Python 3.13 | – | **Blocked**; possible later in a separate environment for chemistry papers |
| **Database cross-check** (Materials Project, NIST) | Not done (needs API keys and a material→database mapping) | – | **Future**: useful for sanity checks of extracted properties |
| **LLM extraction with verification questions** | Ask can use a local model or Claude for the request only, never for values | Rules + local model fallback: exact request understanding 50% → 60%, property recall 68% → 81% | **Adopted in a limited, safe place** |

**Good:** a clear tool map and a confidence ladder that fits this project. **Bad:** it is generic. It
does not say how to tell a real table from a figure's tick labels, or how to read figures
exactly, which is where most of the errors are.

## 2. tem-image-analyzer

Implemented as `src/images/micrograph.py` (prototype) and run on all 60 *images* figures of the test
papers. Results in [pipeline_stats.md](pipeline_stats.md), section 11.

| Step in the skill | Implementation | Result |
|---|---|---|
| Calibrate pixel size from the scale bar | Find solid thin bars; read their label from the PDF text layer or OCR; nm per pixel | **26 of 50** printed scales read correctly; **0 wrong lengths, 0 invented scales**. Misses: bars inside dark images, labels drawn as pictures, very small bars |
| Threshold + watershed for particles | Otsu on the smoothed image, minority phase = particles, watershed on the distance transform | **Not usable as is.** It "finds particles" in every image, including schematics and colour maps. On real micrographs it outlines plates, grain boundaries and background gradients (overlays in `data/micro_output/`) |
| ≥ 200 particles, Feret / equivalent diameter, mean ± sd, histogram | Done; warns when fewer than 200 | Correct arithmetic; meaningless on wrong segmentations |
| SAED indexing, lattice fringes, zone axis | Not implemented | Out of scope for extracting data from papers |

**Good:** scale-bar calibration works and is safe: it never gave a wrong length. That alone
turns a micrograph into a measurable image, the same idea as axis calibration for plots. **Bad:**
one threshold for all micrographs does not work. Published micrographs differ too much: optical,
SEM, TEM, EBSD maps, with arrows, labels and insets. The skill's workflow assumes one clean image of
particles.

**What it would take:**
- a classifier that separates micrographs from maps and schematics (the *images* class is mixed: in
  the test papers 30 of 60 are micrographs);
- a per-type segmentation, or a pretrained model (e.g. SAM / micro-SAM);
- a human confirm-or-fix step, like the curve review.

That is a project of its own. Recommendation: keep the scale-bar reader (it can label every
micrograph with nm/px in the workbook) and discuss with the professor whether particle statistics
from micrographs are in scope.

## Sources

- jkitchin/skillz, `skills/research/scientific-data-extraction/SKILL.md` and `references/*.md` (read 16 Oct 2026).
- a5c-ai/babysitter, `.../skills/tem-image-analyzer/SKILL.md` (read 16 Oct 2026).
- Related, not a skill: Wall et al., *TEM Agent*, npj Computational Materials (2026), arXiv:2511.08819: an LLM
  controlling a microscope through MCP tools. It works at the instrument, not on images in papers.
