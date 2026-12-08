---
name: property-request
description: Answer a researcher's request in words, such as "extract the mechanical properties of Ti-6Al-4V", by mapping it to known properties and materials and collecting matching values from the papers' tables, curve figures and text, each with source, unit conversion, confidence and notes. Use whenever the goal includes a request in words.
metadata:
  step: "4"
  tools: answer_request
  optional: "true"
---

# Property request ("Ask")

**Purpose.**
1. **Understand the request** with the property dictionary (`definitions/properties.json`):
   - synonyms, symbols (YS, UTS, HV…), units and plausible ranges;
   - groups ("mechanical" expands to yield strength, UTS, elongation, modulus, hardness…).
2. **Find values** in:
   - tables (header matching by synonym, or by symbol + unit dimension);
   - curves (y axis = the property);
   - sentences ("a yield strength of 950 MPa").
3. **Filter** by material.
4. **Score:** the scientific-data-extraction confidence ladder.

## How to run

Run after `curve-extraction` and `table-extraction` for the run's papers:

```powershell
python -m src.agent.tools answer_request --run runs/<name> --prompt "yield strength of Ti-6Al-4V"
python -m src.agent.tools answer_request --run runs/<name> --prompt "how stiff are the alloys" --llm local
```

Returns `{"understood": {...}, "rows": n, "by_status": {...}, "examples": [...]}`. The answer is saved
as `answer.json` / `answer.csv` in the run.

## Language model

- **Default:** rules only.
- **`--llm local`:** a free local model (Qwen2.5-1.5B) reads requests the rules cannot.
- **`--llm claude`:** needs an API key and is never used offline.
- **The model reads only the request, never values.**

## Quality

On the frozen test papers' answer key:
- 98.8% precision, 86.4% recall;
- without the one table-rich paper: 74% / 30%, because of missed borderless tables.

Request understanding: 50% exact with rules, 60% with the local model as fallback.
