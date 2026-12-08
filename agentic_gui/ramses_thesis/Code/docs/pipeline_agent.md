# The pipeline as one agent that uses a skill per step (27 Oct)

**Request (professor, 27 Oct):** make the entire pipeline an agent that uses different skills for
different steps.

**What changed.** Before, the steps ran in a fixed order and agents existed only inside one figure
(extract → context → check). Now **one pipeline agent** decides, for a goal:
- which skills are needed;
- which skill handles each paper, figure and table;
- when a diagnostic skill is called.

Every decision is written down with its reason. The CLI, the web app and the offline mode all run
through it.

```
goal (papers + request / data definition)
  │
  ▼
planner ── reads the skills' descriptions ──► skills for this goal (+ hard constraints)
  │
  ▼  per paper:  paper-intake → figure-finding
  │  per figure, by class:
  │     curves   → curve-extraction ──(no data?)──► axis-reading (diagnosis)
  │     images   → micrograph-analysis          (only if the goal needs sizes)
  │     diagrams → skipped, with the reason
  │  per paper:  table-extraction              (if the goal needs tables)
  ▼
property-request (if a request) → quality-review → dataset-builder
  │
  ▼
dataset package + agent_trace.json + agent_log.md (one line per step: skill, why, result)
```

## 1. Skills

There are nine skills in `Code/skills/`, one folder each, in the open Agent Skills format
(`SKILL.md`: front matter with `name` and `description`, then instructions). Each says what the step
does, when to use it, how to run its tool, how to judge the result, and its measured quality. The
format is the same as the scientific-data-extraction and tem-image-analyzer skills reviewed on
16 Oct; their ideas live on in `table-extraction` and `property-request` (the confidence ladder)
and in `micrograph-analysis` (the scale-bar workflow).

**Why skills.** The instructions a human or an agent needs per step are in one place, versioned in
the GitHub repo. Any agent that reads skills can run the pipeline, not only ours. Collaborators get
the skills with the repo.

## 2. The agent (`src/agent/`)

| File | Role |
|---|---|
| `skills.py` | loads and validates `skills/*/SKILL.md` |
| `tools.py` | one tool per skill action, all working on a run folder; also a CLI that prints JSON |
| `planner.py` | chooses the optional skills: `rules` (default), `local` (free local model), `claude` (API) |
| `pipeline_agent.py` | the loop: plan → next pending action → its skill's tool → record → repeat |

- **Resumable.** The run folder keeps the state (`agent_state.json`). Run the same goal again and
  the agent continues where it stopped, without repeating steps.
- **Robust.** A failing step is recorded with its error; the run goes on, as before.
- **Transparent.**
  - `agent_log.md` is a table of every step;
  - the web app has an **Agent steps** tab;
  - the manifest lists the skills used.

## 3. Measured

**No regression.** Six papers from dev, new and test were run through the old fixed pipeline and
through the agent. The results are **identical**: same figures, curves, points, confidence, status
and tables.

The comparison found one pre-existing bug, which is fixed: the axis-multiplier regex `[+-−]` was a
character range that matched letters, so an OCR text `E T6` crashed Step 2 on one figure.

**Skill selection** ([agent_eval.md](agent_eval.md)): 32 goals, each with the skills it requires
and the skills that are acceptable extras.

| Planner | Correct | Never misses a needed skill? | Unneeded skills | Time |
|---|---|---|---|---|
| rules, as frozen before the test | 17/32 (53%) | yes (recall 100%) | often (tables, micrographs) | 0 s |
| rules, after fixing the `tem` keyword bug* | 20/32 (62%) | yes | often (tables) | 0 s |
| local model alone (Qwen2.5-1.5B) | 7/32 (22%) | no: it usually forgets property-request | rarely | 0.8 s |
| local model + hard constraints | **26/32 (81%)** | no: misses curves in 3 goals (recall 88%) | rarely | 0.8 s |

\* The keyword `tem` (for TEM) also matched "temperature". It was found by this evaluation and
fixed afterwards, so the 62% is not a held-out number.

**Reading.** There is a real trade-off:
- **The local model is more precise.** It runs fewer unneeded steps, which saves time on large
  batches.
- **The rules never skip a needed skill.** For building datasets a skipped skill loses data, while
  an extra skill only costs time. So the default stays `rules`, and `--planner local` is an option.
- **Limits:** the goals and their expected skills were written by the author of the rules, after
  the rules (favours the rules); 32 goals is a small set. A larger local model or the API would
  likely do better (not tested: no API key; one 3 GB model downloaded).

## 4. How to use it

```powershell
cd Code
python -m src.agent run my_papers\ --out runs\demo --prompt "yield strength of Ti-6Al-4V"
python -m src.agent run my_papers\ --out runs\demo2 --definition stress_strain --planner local
python -m src.agent run my_papers\ --out runs\demo3 --offline          # network blocked
python -m src.agent skills                                             # list the skills
python -m src.agent.tools list                                         # list the tools
python -m src.agent install --target claude-code                       # skills for an external agent
python -m src.agent.evaluate --planners rules local                    # skill-selection evaluation
```

The web app (`python -m src.app.web`) has a "Who chooses the skills" option and an **Agent steps** tab.
`python -m src.app.cli run …` and `python -m src.app.offline build …` use the agent with the rules
planner.

## 5. Next

- More goals for the planner evaluation, written by someone other than the rules' author (the
  professor or the group).
- A planner that asks the researcher when a goal is ambiguous ("tables too?") instead of guessing.
- Skills as the unit of improvement: Step 2 (axis-reading) is the measured bottleneck (20 Oct),
  so its skill is the next one to improve.
