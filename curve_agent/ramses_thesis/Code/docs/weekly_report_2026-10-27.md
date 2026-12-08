# Weekly progress report: 27 October 2026

**Project:** Extracting calibrated data from figures in scientific papers (MS in Artificial
Intelligence thesis, UTEP)

**Task from the last meeting:** make the entire pipeline an agent that uses different skills for
different steps.

Done, in a new branch (`pipeline-agent`) of the project's GitHub repository.

---

## 1. Summary

- **The whole pipeline is now one agent.** For a goal (papers plus a request or a data
  definition), it chooses which skills are needed, uses a different skill for each step, calls a
  diagnostic skill when a step fails, and writes down every decision with its reason.
- **Nine skills, one per step,** in the open Agent Skills format (`SKILL.md`), the format of the
  two skills reviewed on 16 Oct. They are in the repository, so collaborators get them, and other
  agents (for example Claude Code) can use them too.
- **Nothing was lost.** Six papers give **identical** results through the agent and through the old
  fixed pipeline. One pre-existing crash was found on the way and fixed.
- **Choosing skills, measured on 32 goals:**
  - the rules are right 53–62% of the time and never skip a needed skill;
  - a free local model is right 81% of the time but sometimes drops one.

---

## 2. The skills

| Step | Skill | Does | Used when |
|---|---|---|---|
| 0 | paper-intake | PDFs / arXiv ids → paper ids | always |
| 1 | figure-finding | find, crop, classify figures | always |
| 2 | axis-reading | axes, ticks, units, calibration | to diagnose a curve figure that gave no data |
| 3 | curve-extraction | curves → data (vector / trained model / tracing) + checks | curve figures |
| 3b | table-extraction | validated tables | the goal needs tables |
| 3c | micrograph-analysis | scale bar → nm/px; sizes (experimental) | image figures, if the goal needs sizes |
| 4 | property-request | "yield strength of …" → values | the goal is a request in words |
| 5 | quality-review | what a person must check, and why | always |
| 6 | dataset-builder | the dataset package | always |

Each `SKILL.md` says:
- what the step does and **when to use it** (the planner chooses skills by this description);
- how to run it;
- how to judge its result;
- its measured quality.

---

## 3. How the agent works

```
goal → planner (which skills?) → per paper: intake → figure finding
     → per figure by class: curves → curve-extraction (no data → axis-reading)
                            images → micrograph-analysis (if sizes are needed)
                            diagrams → skipped (no numbers)
     → tables → request → quality review → dataset package + step-by-step log
```

**Example:** one paper and the request *"tensile strength of the steels and their grain size
from the micrographs"*. The agent:
- chose 4 optional skills;
- extracted 10 curve figures;
- diagnosed the 4 that gave no data (the y-axis ticks were not read);
- calibrated 10 micrographs from their scale bars (e.g. "200 nm = 1.55 nm/px");
- skipped 2 diagrams;
- answered the request;
- listed 30 items for review;
- wrote the dataset.

Where it shows up:
- **Web app:** the researcher sees every step in a new **Agent steps** tab.
- **Resuming:** a stopped run continues where it stopped.
- **Offline:** it runs offline with the network blocked.

---

## 4. Measurements

**No regression.**
- Six papers (dev, new and frozen test), old pipeline vs agent: identical figures, curves, points,
  confidence, status and tables.
- The comparison exposed a crash in axis reading: a regular expression matched letters as exponent
  signs, so an OCR text `E T6` crashed it. It is fixed.

**Skill selection** (32 goals, each with required and acceptable skills):

| Who chooses | Correct | Misses a needed skill? |
|---|---|---|
| Rules (as frozen) | 53% | never |
| Rules (after fixing a keyword bug the test found*) | 62% | never |
| Local model alone (Qwen2.5-1.5B, free) | 22% | often (forgets the request skill) |
| Local model + hard constraints | **81%** | sometimes (curves in 3 goals) |

\* "tem" (TEM) also matched "temperature"; the 62% is therefore not a held-out number.

**Reading.**
- The local model makes fewer unnecessary steps.
- The rules never lose data: a skipped skill loses data, an extra skill only costs time. So the
  default is the rules, and the local model is an option.
- Limits: the goals were written by the author of the rules, and 32 goals is a small set.

---

## 5. Questions for the professor

1. **Default planner:** rules (complete, slower) or local model (precise, may skip a step)?
2. **What "agent" should mean in the thesis.** One option is this design (planner + skills +
   tools, free and offline). The other is a large language model driving every step with the same
   skills, such as Claude Code on a Pro plan, with no API cost. Both work now; which one should be
   the thesis's main claim?
3. **A goal set for the planner** written by the group rather than by the author of the rules,
   to make the evaluation independent.

---

## 6. Next steps

- Improve the **axis-reading** skill: Step 2 is the measured bottleneck on unseen papers (20 Oct).
- A planner that **asks the researcher** when a goal is ambiguous, instead of guessing.
- Still pending from before: the human check of 10% of the labels; the dataset-format questions
  (20 Oct).
