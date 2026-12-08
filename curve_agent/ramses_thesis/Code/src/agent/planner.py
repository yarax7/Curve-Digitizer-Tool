"""Which skills does a goal need?

Some skills always run (intake, figure finding, quality review, dataset builder). The others are
chosen per goal from their SKILL.md descriptions:

    curve-extraction, table-extraction, micrograph-analysis, property-request

Planners
    rules   keyword and request-parsing rules (default; deterministic, offline)
    local   a free local language model reads the skill descriptions and picks (offline once downloaded)
    claude  the same through the Anthropic API (needs ANTHROPIC_API_KEY; never offline)

A model's choice is checked against hard constraints (a request needs property-request; a data
definition needs curve-extraction), and every correction is written to the trace.
"""
import json
import re

SELECTABLE = ("curve-extraction", "table-extraction", "micrograph-analysis", "property-request")
# whole words only for the abbreviations: "tem" must not match "temperature" (bug found in the 27 Oct evaluation)
SIZE_WORDS = re.compile(r"\b(grain|particle|crystallite|precipitate|size|diameter|micrograph|microstructure|"
                        r"scale bar|porosity|morpholog)|\b(tem|sem|ebsd)\b", re.I)


def goal_text(goal):
    parts = []
    if goal.get("prompt"):
        parts.append(f"Request: {goal['prompt']}")
    if goal.get("definition"):
        parts.append(f"Build a training table with the data definition '{goal['definition']}'")
    if goal.get("text"):
        parts.append(goal["text"])
    return ". ".join(parts) or "Extract all data from the papers' figures and tables into a dataset"


def _sources(prompt):
    from src.ask.parse import parse
    return set(parse(prompt)["sources"]) if prompt else {"tables", "figures", "text"}


class RulePlanner:
    name = "rules"

    def select(self, goal, skills):
        prompt, text = goal.get("prompt"), goal_text(goal)
        src = _sources(prompt)
        out = {}
        if goal.get("definition") or not prompt or "figures" in src:
            out["curve-extraction"] = "the goal needs data from curve figures" if prompt or goal.get("definition") \
                else "no request: extract every curve figure"
        if not prompt or "tables" in src:
            out["table-extraction"] = "the request can be answered from tables" if prompt else "tables go in the dataset package"
        if SIZE_WORDS.search(text):
            out["micrograph-analysis"] = "the goal mentions sizes, grains or micrographs"
        if prompt:
            out["property-request"] = "the goal is a request in words"
        return out


SYSTEM = ("You plan a data-extraction pipeline for scientific papers. Given a goal and a list of skills with "
          "descriptions, choose the skills the goal needs. Reply with JSON only: "
          '{"skills": [names copied exactly from the list], "reason": "one short sentence"}')


class LLMPlanner:
    def __init__(self, backend):
        self.backend = backend
        self.name = backend.name

    def _ask(self, system, user):
        if hasattr(self.backend, "complete"):
            return self.backend.complete(system, user, max_new_tokens=120)
        raise RuntimeError(f"backend {self.backend.name} cannot complete text")

    def select(self, goal, skills):
        listing = "\n".join(f"- {skills[n].brief()}" for n in SELECTABLE if n in skills)
        text = self._ask(SYSTEM, f"Goal: {goal_text(goal)}\n\nSkills:\n{listing}")
        m = re.search(r"\{.*\}", text, re.S)
        chosen, reason = [], ""
        if m:
            try:
                d = json.loads(m.group(0))
                chosen = [str(s) for s in d.get("skills", [])]
                reason = str(d.get("reason", ""))[:200]
            except json.JSONDecodeError:
                pass
        out = {s: f"{self.name} model: {reason or 'chosen from the skill description'}" for s in chosen if s in SELECTABLE}
        self.rejected = [s for s in chosen if s not in SELECTABLE]
        return out


def constrain(goal, selected):
    """Hard constraints on any planner's selection; returns (selection, corrections)."""
    sel, fixes = dict(selected), []
    if goal.get("prompt") and "property-request" not in sel:
        sel["property-request"] = "required: the goal is a request in words"
        fixes.append("added property-request (a request needs it)")
    if not goal.get("prompt") and "property-request" in sel:
        del sel["property-request"]
        fixes.append("removed property-request (there is no request)")
    if goal.get("definition") and "curve-extraction" not in sel:
        sel["curve-extraction"] = "required: a data definition is built from curves"
        fixes.append("added curve-extraction (a data definition needs it)")
    if not any(s in sel for s in ("curve-extraction", "table-extraction", "micrograph-analysis")):
        sel["curve-extraction"] = "required: at least one extraction skill"
        fixes.append("added curve-extraction (no extraction skill was chosen)")
    return sel, fixes


def get_planner(name):
    if not name or name == "rules":
        return RulePlanner()
    from src.ask.llm import get_backend
    return LLMPlanner(get_backend(name))
