# From figures to datasets: agents, data definitions, Excel, web app

This is the part of the pipeline a researcher touches: put papers in, get curves out as clean,
labelled data (Excel + JSON), optionally shaped into a training table for one engineering field.

```
papers (PDF / folder / arXiv ids)
   │
   ▼
agents, per figure ──► paper record (JSON) ──► Excel workbook ──► optional "Dataset" sheet
   FigureAgent  ─ extracts the curves (Step 3 tiers)            (data definition)
   ContextAgent ─ caption, conditions, units
   CheckerAgent ─ checks, sends work back
   DatasetAgent ─ fits the data definition?
   LLMAgent     ─ optional: legends the rules cannot read
```

How to run it:

```powershell
# terminal (shows the agents' conversation with -v)
python -m src.app.cli run paper.pdf 2604.01452 --definition battery_voltage_capacity -v
python -m src.app.cli review runs/<run>

# web app for researchers: open http://127.0.0.1:8000
python -m src.app.web
```

## 1. Agents talking to each other

Each figure gets a blackboard: shared working data plus a message log. Agents never call each other
directly. They answer messages addressed to them with new messages, and the orchestrator
(`src/agents/orchestrator.py`) delivers them until none are left. The whole conversation is saved in
the figure's JSON as `trace` and shown in the web app under "Agent conversation".

| Agent | Receives | Does | Sends |
|---|---|---|---|
| FigureAgent | `extract`, `retry_raster`, `alternative` | Runs Step 3 (vector → source → image tracing), or re-traces with stricter colours | `extracted`, `extracted_retry`, `alternative_result` |
| ContextAgent | `extracted`, `find_unit`, `conditions_suggested` | Finds the caption; parses conditions from legend, panel and caption; finds missing units in the caption | `context_ready`, `unit_answer`, `ask_conditions` |
| CheckerAgent | `context_ready`, `extracted_retry`, `alternative_result`, `unit_answer` | Verifier results, curve hopping, plausibility (below absolute zero, ≤ 0 on a log axis), agreement between methods | `retry_raster`, `alternative`, `find_unit`, `checked` |
| DatasetAgent | `checked` | Marks each curve "used" or "not used: reason" for the data definition | `done` |
| LLMAgent (optional) | `ask_conditions` | Asks Claude k times; keeps conditions at least `agree` answers share | `conditions_suggested` |

Real example (paper 1605.05477, a dense battery plot):

```
orchestrator -> figure   extract
figure  -> context       extracted: used saved Step 3 result (tier C_raster)
context -> checker       context_ready: caption from page; conditions found for 10 of 10 series
checker -> figure        retry_raster: 4 trace(s) jump between curves: re-trace with stricter colours (x0.60)
figure  -> checker       extracted_retry: traced the image (colour tolerance x0.6): 10 series
checker -> context       extracted: adopted stricter trace: worst jump rate 0.242 -> 0.232
context -> checker       context_ready: ...
checker -> figure        retry_raster: ... (x0.36)
figure  -> checker       extracted_retry: ...
checker -> checker       context_ready: kept the first trace (stricter one was not better)
checker -> dataset       checked: checks done (0 plausibility issue(s))
dataset -> orchestrator  done
```

Rules that keep the conversation safe:
- Each kind of request is sent at most twice per figure.
- The orchestrator stops after 25 messages.
- A re-trace is adopted only if it hops less **and** keeps every curve.

Tests: `tests/test_agents.py` (bounded retries, refused retries, cross-checks, LLM consensus).

### Confidence policy (after Elhuyar's consensus scoring)

Every curve gets a confidence in [0, 1] and a status:

| Confidence | Status | What happens |
|---|---|---|
| ≥ 0.75 | accept | goes into the data |
| 0.35 – 0.75 | review | goes into the data, marked; listed on the Review sheet and first in the web app |
| < 0.35 | drop | left out of the Points sheet and the dataset; kept in JSON with the reason |

The starting value depends on the method: 0.95 for vector (exact), 0.7 for image tracing. It is
lowered when the verifier doubts the curve (−0.35), when it hops between curves (−0.3), or when it
has fewer than 5 points (a fragment). It is raised when the image method confirms a doubtful vector
result (+0.25).

## 2. Conditions, units, captions, tables (`src/context/`)

- **`units.py`.** A small unit system: SI prefixes, composite units (`mA cm-2`, `S/cm`, `mAh/g`,
  `J/(g K)`), temperature scales, %, wt%, a.u., dpa, cycles, potentials against a reference electrode
  (`V vs SCE`). It checks dimensions, so MPa never mixes with %, and converts values. Unknown units
  are reported as unknown, never guessed.
- **`conditions.py`.** Reads `T = 300 K`, `Tp=513 K; Vp = 250V; d = 0.90mm`, `10 min`, `450 °C`,
  `100th` (cycle), `0.1 C` (C-rate, only in battery context), `0.001 mol dm3`, alloy grades
  (`Ti-6Al-4V`, `6061-T6`) and formulas (`LiFePO4`). Tested on 28 strings, most of them real legend
  entries from the corpus.
- **`captions.py`.** The LaTeX caption when the source matches, otherwise the printed caption.
  Captions split by panel ("(a) … (b) …") give each panel only its own conditions.
- **`tables.py`.** PyMuPDF `find_tables()` plus validation:
  - accept / review / drop;
  - drops tick labels inside figures and reference lists;
  - splits multi-line cells.

  On the original corpus all three real tables were kept, and the false ones were dropped.

Fixes for PDF text artefacts: the superscript minus is often lost. `mA cm2` under "current density"
becomes mA cm⁻², and `mol dm3` becomes mol dm⁻³.

## 3. Excel workbook (`src/dataset/export.py`)

| Sheet | One row per | Contents |
|---|---|---|
| Papers | paper | title, field, date, category |
| Figures | curve figure | page, method (tier), number of curves, review flag, caption |
| Series | curve | name, x/y label, unit, quantity, scale, conditions, confidence, status, notes |
| Points | point | paper, figure, series, x, y, units, status (up to 400 per curve; JSON has all) |
| Tables | table row | validated tables from the text |
| Review | flagged item | what needs a human and why |
| Dataset | point | only with a data definition: target + inputs in the definition's units |
| Dataset - not used | curve | why a curve did not fit the definition |

## 4. Data definitions (`definitions/*.json`)

The researcher states what the downstream model predicts, the same idea as Elhuyar's "data
definition":

```json
{"name": "battery_voltage_capacity",
 "target": {"name": "voltage", "unit": "V", "synonyms": ["E", "V", "voltage", "potential"]},
 "inputs": [
   {"name": "specific capacity", "unit": "mAh/g", "source": "axis", "required": true, "synonyms": ["capacity"]},
   {"name": "cycle", "source": "condition", "synonyms": ["cycle"]},
   {"name": "C-rate", "source": "condition", "synonyms": ["C-rate", "rate"]}],
 "points_per_series": 60}
```

Matching per curve:
- **Axis variables:** the axis unit must have the variable's dimension (GPa fits MPa), and the label
  should contain a synonym. A synonym with no printed unit is accepted, noted as "unit assumed".
  Symbols of one or two characters ("V", "Q", "E") count only when they are the whole label: inside
  longer labels ("bias V", "γ+q") they matched curves from other fields.
- **Condition variables:** from the curve's conditions, by name or by quantity, converted to the
  definition's units.
- **Rejections:** a curve missing a required variable is listed on "Dataset - not used" with the
  reason.

Shipped examples, chosen from what the corpus contains:
- `stress_strain`;
- `battery_voltage_capacity`: 1,074 rows with voltage, capacity, cycle, C-rate from 18 curves
  (1605.05477, 10 cycles, 586 rows; 2610.06253, sodium cells with and without FEC, 488 rows);
- `corrosion_polarization`: 2102.02006, current density vs potential.

To add a field, copy one and change the names, units and synonyms.

## 5. Ask: request in words → values (`src/ask/`, 16 Oct)

The researcher types what to extract; the tool searches figures, tables and text of the papers.

```powershell
python -m src.app.cli ask "mechanical properties of Ti-6Al-4V" my_papers\
python -m src.app.cli ask "how stiff are the alloys" paper.pdf --ask-llm local
```
In the web app, type the request in "What should be extracted?". The answer opens first; Excel gets an
`Answer` sheet and a `Request` sheet.

**How it works**

1. **Understand the request** (`parse.py`). The property dictionary `definitions/properties.json` holds
   names, synonyms, symbols (YS, UTS, E, HV…), the unit answers are converted to, and a plausible
   range. Groups expand ("mechanical" → yield strength, UTS, elongation, modulus, hardness…).
   Materials come from alloy/formula patterns ("Ti-6Al-4V", "AA6061-T6", "CoCrFeNi").
   *Versus* phrases ("versus aging time") are kept.
   - If the rules find no property, an optional model reads the request (`llm.py`):
     - `local`: Qwen2.5-1.5B-Instruct on this computer, free, offline once downloaded;
     - `claude`: the API, needs a key and credits.
   - The model returns JSON constrained to dictionary names, and only for the *request*, never for
     values.
2. **Find values** (`sources.py`).
   - **Tables:** the validated PyMuPDF tables. Header levels are joined per column ("Tension Test
     Properties" + "YS (MPa)"), and each column is matched by synonym or by symbol + unit
     dimension. MPa never answers elongation; "E (GPa)" is a modulus, not a voltage. Transposed
     tables are read too.
   - **Figures:** curves from the run whose y axis is the property. One row per point, with the x
     axis as *versus*.
   - **Text:** sentences like "a yield strength of 950 ± 12 MPa".
3. **Confidence** (from the scientific-data-extraction skill):
   - a single method gives 0.70;
   - +0.10 when pdfplumber reads the same table cell;
   - +0.10 when text and table agree;
   - −0.15 when the unit is assumed;
   - out of range, or an axis that says "predicted"/"model", caps it at 0.2–0.3.

   Then the usual accept / review / drop.
4. **Material filter:**
   - keep values whose sample, caption/context or paper title names the material;
   - if the paper names it but no value is tied to it, return the paper's values for review rather
     than nothing.

**Measured** (frozen test papers, answer key of 492 values; [pipeline_stats.md](pipeline_stats.md) §9–10):
- 98.8% precision and 86.4% recall overall.
- Without the one table-rich paper: 74% precision, 30% recall. The misses are tables PyMuPDF does not
  detect.
- Request understanding: 50% exact with rules, 60% with the local model as fallback.

**Better later:**
- PyMuPDF4LLM as a fallback table reader (reads 35 of the 46 missed values, almost no false tables;
  [skills_evaluation.md](skills_evaluation.md));
- category labels on bar charts (values per alloy printed under the bars are not tied to bars yet);
- the group-word bug: "thermal conductivity" also expands the *thermal* group.

## 6. Known limitations and where another method could do better later

| Limitation | Today | Better later |
|---|---|---|
| Many axes have no detected label/unit (89 of ~125 panels on the first corpus) | curves still exported; definitions can't match them | LLM/VLM agent to read axis titles; MinerU/DocLayout-YOLO layout for figure text |
| Conditions written in the methods section, not in legend/caption | not read | LLM agent over the methods text (Elhuyar-style, with consensus) |
| Pale or semi-transparent markers (Tier C) | fragments; dropped as < 5 points | marker-shape detection instead of colour tracing; a chart-specific vision model |
| Tables with merged columns | sent to review | PDF-Extract-Kit / MinerU table recognition (StructTable) |
| Bare "C" after a number (°C? C-rate? coulomb?) | read only as C-rate in battery text | context from the LLM agent |
| One curve split into markers + line (Tier A) | two series, same name | merge by colour and position |
| Second y axis on the right | flagged, converted with the left axis | assign curves to the axis by colour/legend |
