# Skills: the pipeline, step by step

Each folder is one step of the figure-to-data pipeline, written as a skill: a `SKILL.md` with a
short description (when to use it) and instructions (how to run it, how to judge the result, what
to do next). The format is the open Agent Skills format, the same as the scientific-data-extraction
and tem-image-analyzer skills reviewed on 16 Oct.

| Step | Skill | Does | Runs when |
|---|---|---|---|
| 0 | [paper-intake](paper-intake/SKILL.md) | PDFs / arXiv ids → paper ids | always |
| 1 | [figure-finding](figure-finding/SKILL.md) | find, crop, classify figures | always |
| 2 | [axis-reading](axis-reading/SKILL.md) | axes, ticks, units, calibration | a curve figure gave no data (diagnosis) |
| 3 | [curve-extraction](curve-extraction/SKILL.md) | curves → data (vector / model / tracing) + checks | curve figures, if the goal needs curves |
| 3b | [table-extraction](table-extraction/SKILL.md) | validated tables | if the goal needs tables |
| 3c | [micrograph-analysis](micrograph-analysis/SKILL.md) | scale bar → nm/px, sizes (experimental) | image figures, if the goal needs sizes |
| 4 | [property-request](property-request/SKILL.md) | "yield strength of …" → values | if the goal is a request in words |
| 5 | [quality-review](quality-review/SKILL.md) | what a person must check | always |
| 6 | [dataset-builder](dataset-builder/SKILL.md) | the dataset package | always |

## Who uses them

1. **The built-in pipeline agent** (`python -m src.agent run …`). It reads these files, chooses
   the skills a goal needs, and runs each one's tool. It is free, runs offline, and is used by the
   CLI, the web app and the offline mode. See [docs/pipeline_agent.md](../docs/pipeline_agent.md).
2. **An external coding agent** that supports skills (for example Claude Code with a Pro plan, or
   Codex). Install the skills where it looks for them:
   ```powershell
   cd Code
   python -m src.agent install --target claude-code     # -> Tesis/.claude/skills/ (not committed)
   ```
   Then ask it, from the `Tesis` folder, e.g. *"extract the stress-strain curves of paper.pdf into a
   dataset"*. It runs the same tools, one step at a time, from `Code/` (`python -m src.agent.tools …`).

All tools work on a run folder (`runs/<name>/`), so either agent can continue the other's run.

## Adding a skill

1. Copy a folder and rename it. The `name` in the front matter must equal the folder name.
2. Write the `description`: what the skill does **and when to use it**. The planner and external
   agents choose skills by this sentence.
3. Add its tool to `src/agent/tools.py` (a function decorated with `@tool`).
4. List it in `metadata.tools`.
5. Run `python -m tests.test_pipeline_agent`.
