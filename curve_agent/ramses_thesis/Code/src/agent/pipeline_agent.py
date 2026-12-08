"""The pipeline agent: one goal in, a different skill for each step, a dataset package out.

    plan       which optional skills the goal needs (planner.py: rules or a language model)
    loop       take the next pending action, run its skill's tool, record the result, repeat:
                 paper-intake -> figure-finding -> per figure, by class:
                     curves   -> curve-extraction  (no data? -> axis-reading to find out why)
                     images   -> micrograph-analysis (only if planned)
                     diagrams -> skipped (no numeric data)
                 -> table-extraction -> property-request -> quality-review -> dataset-builder
    trace      every step: skill, tool, target, why, result, time  ->  agent_trace.json, agent_log.md

The run folder keeps the state, so a stopped run continues where it stopped. The CLI, the web app
and the offline mode all run through this agent (src/app/runner.py).
"""
import datetime
import json
import os
import time

from src.agent import tools as T
from src.agent.planner import constrain, get_planner, goal_text
from src.agent.skills import load_skills
from src.common import paths

ALWAYS = ("paper-intake", "figure-finding", "quality-review", "dataset-builder")


def _short(tool, out):
    if "error" in out:
        return "error: " + out["error"]
    if tool == "add_papers":
        return f"{out['added']} paper(s)"
    if tool == "find_figures":
        return ", ".join(f"{n} {c}" for c, n in sorted(out["by_class"].items())) or "no figures"
    if tool == "extract_curves":
        acc = sum(1 for s in out["series"] if s["status"] == "accept")
        return f"tier {out['tier'] or '-'}: {len(out['series'])} curve(s), {acc} accept" + \
            (", needs review" if out.get("needs_review") else "")
    if tool == "read_axes":
        full = sum(1 for p in out.get("panels", []) if p.get("x") and p.get("y"))
        return f"{full} complete panel(s) of {len(out.get('panels', []))}; " + ("; ".join(out.get("warnings", []))[:120] or "no warnings")
    if tool == "extract_tables":
        return f"{out['kept']} table(s) kept"
    if tool == "analyze_micrograph":
        sb = out.get("scale_bar")
        return f"scale bar {sb['label']} = {out['nm_per_px']:.3g} nm/px" if sb else "; ".join(out.get("warnings", []))[:120]
    if tool == "answer_request":
        b = out["by_status"]
        return f"{out['rows']} value(s): {b['accept']} accept, {b['review']} review"
    if tool == "review":
        c = out["curves"]
        return f"{c['accept']} curves accept, {c['review']} review, {c['drop']} drop; {out['items']} item(s) to check"
    if tool == "build_dataset":
        c = out["counts"]
        return f"package: {c.get('series', 0)} series, {c.get('points', 0)} points" + \
            (f", {c['dataset_rows']} dataset rows" if c.get("dataset_rows") is not None else "")
    return "done"


class PipelineAgent:
    def __init__(self, run, goal, planner="rules", definition=None, use_llm=False, ask_llm=None, offline=False,
                 log=print, progress=None):
        self.run_dir = run
        self.goal = {k: goal.get(k) for k in ("inputs", "prompt", "definition", "text")}
        self.definition = definition
        self.planner = get_planner(planner)
        self.use_llm, self.ask_llm, self.offline = use_llm, ask_llm, offline
        self.log, self.progress = log or (lambda s: None), progress
        self.skills = load_skills()
        os.makedirs(os.path.join(run, "papers"), exist_ok=True)
        st = T.state(run)
        same_goal = st.get("goal") == self.goal
        self.done = st.get("done", {}) if same_goal else {}
        self.trace = st.get("trace", []) if same_goal else []
        self.selected = st.get("selected") if same_goal else None
        self.papers = st.get("papers", []) if same_goal else []

    # ------------------------------------------------------------ bookkeeping
    def _save(self):
        paths.save_json(os.path.join(self.run_dir, "agent_state.json"), {
            "goal": self.goal, "planner": self.planner.name, "selected": self.selected, "papers": self.papers,
            "done": self.done, "trace": self.trace, "updated": datetime.datetime.now().isoformat(timespec="seconds")})

    def _note(self, skill, tool, target, why, result, seconds=0.0, ok=True):
        step = {"i": len(self.trace) + 1, "skill": skill, "tool": tool, "target": target, "why": why,
                "result": result, "seconds": round(seconds, 1), "ok": ok}
        self.trace.append(step)
        self.log(f"[{skill}] {tool} {target}: {result}")

    def _act(self, skill, tool, target, why, **args):
        key = f"{tool}:{target}"
        if key in self.done:
            return self.done[key]
        t0 = time.time()
        try:
            out = T.TOOLS[tool](self.run_dir, **args)
        except Exception as e:                      # one failing step must not stop the run
            out = {"error": f"{type(e).__name__}: {e}"}
        self._note(skill, tool, target, why, _short(tool, out), time.time() - t0, "error" not in out)
        keep = {k: out[k] for k in ("tier", "by_class", "kept", "error", "needs_review", "rows", "papers", "counts") if k in out}
        if tool == "extract_curves":
            keep["n_series"] = len(out.get("series", []))
        if tool == "find_figures":
            keep["figures"] = out.get("figures", [])
        self.done[key] = keep
        self._save()
        return keep

    # ------------------------------------------------------------ plan
    def plan(self):
        if self.selected is not None:
            return self.selected
        t0 = time.time()
        try:
            sel = self.planner.select(self.goal, self.skills)
            fallback = None
        except Exception as e:                      # model not available: fall back to the rules
            from src.agent.planner import RulePlanner
            sel, fallback = RulePlanner().select(self.goal, self.skills), f"{type(e).__name__}: {e}"
        sel, fixes = constrain(self.goal, sel)
        self.selected = sel
        why = f"goal: {goal_text(self.goal)}"
        res = "skills: " + ", ".join(sorted(sel)) + (f"; corrections: {'; '.join(fixes)}" if fixes else "") + \
            (f"; planner failed ({fallback}), rules used" if fallback else "")
        self._note("planner", self.planner.name, "goal", why, res, time.time() - t0)
        for name, reason in sorted(sel.items()):
            self.trace[-1].setdefault("reasons", {})[name] = reason
        self._save()
        return sel

    # ------------------------------------------------------------ run
    def run(self):
        sel = self.plan()
        if not self.papers:
            out = self._act("paper-intake", "add_papers", "inputs", "every run starts from papers",
                            inputs=self.goal["inputs"], offline=self.offline)
            if "error" in out:
                raise ValueError(out["error"])
            self.papers = out["papers"]
            self._save()
        for pid in self.papers:
            figs = self._act("figure-finding", "find_figures", pid, "figure skills need the paper's figures",
                             paper=pid, log=self.log).get("figures", [])
            curves = [f for f in figs if f["class"] == "curves"]
            for i, f in enumerate(figs, 1):
                target = f"{pid}/{f['figure']}"
                if f["class"] == "curves" and "curve-extraction" in sel:
                    if self.progress:
                        self.progress(pid, f["figure"], curves.index(f) + 1, len(curves))
                    r = self._act("curve-extraction", "extract_curves", target, "figure classified as curves",
                                  paper=pid, figure=f["figure"], definition=self.definition, use_llm=self.use_llm)
                    if r.get("n_series", 1) == 0 or "error" in r:
                        self._act("axis-reading", "read_axes", target, "curve extraction gave no data: find out why",
                                  paper=pid, figure=f["figure"])
                elif f["class"] == "images" and "micrograph-analysis" in sel:
                    self._act("micrograph-analysis", "analyze_micrograph", target, "image figure and the goal needs sizes",
                              paper=pid, figure=f["figure"])
                elif f"skip:{target}" not in self.done:
                    why = {"diagrams": "diagrams hold no numeric data",
                           "images": "image figure; the goal does not need micrograph sizes",
                           "curves": "curve figure; the goal does not need curves"}.get(f["class"], "unknown class")
                    self._note("-", "skip", target, why, "skipped")
                    self.done[f"skip:{target}"] = {}
            if "table-extraction" in sel:
                self._act("table-extraction", "extract_tables", pid, sel["table-extraction"], paper=pid)
            if not os.path.exists(T.record_path(self.run_dir, pid)):
                T.save_record(self.run_dir, T.load_record(self.run_dir, pid))
            self._save()
        if "property-request" in sel:
            self._act("property-request", "answer_request", "papers", sel["property-request"],
                      prompt=self.goal["prompt"], llm=self.ask_llm, log=self.log)
        self._act("quality-review", "review", "run", "every run lists what a person must check")
        self.done.pop("build_dataset:run", None)          # always rebuild the package from the current records
        self._act("dataset-builder", "build_dataset", "run", "every run ends with the dataset package",
                  definition=self.definition, offline=self.offline)
        self._write_trace()
        return self.summary()

    def summary(self):
        uses = {}
        for s in self.trace:
            if s["tool"] not in ("skip",) and s["skill"] not in ("planner", "-"):
                uses[s["skill"]] = uses.get(s["skill"], 0) + 1
        return {"papers": self.papers, "planner": self.planner.name, "skills_selected": sorted(self.selected),
                "skills_used": uses, "steps": len(self.trace), "counts": self.done.get("build_dataset:run", {}).get("counts", {})}

    def _write_trace(self):
        summ = self.summary()
        man_p = os.path.join(self.run_dir, "manifest.json")
        man = paths.load_json(man_p, default=None)
        if man is not None:
            man["agent"] = {"planner": summ["planner"], "skills_selected": summ["skills_selected"],
                            "skills_used": summ["skills_used"], "steps": summ["steps"], "trace": "agent_trace.json"}
            if "agent_trace.json" not in man["files"]:
                man["files"] += ["agent_trace.json", "agent_log.md"]
            paths.save_json(man_p, man)
        paths.save_json(os.path.join(self.run_dir, "agent_trace.json"),
                        {"goal": self.goal, "planner": self.planner.name, "selected": self.selected, "steps": self.trace})
        lines = ["# Agent log", "", f"**Goal:** {goal_text(self.goal)}", "",
                 f"**Planner:** {self.planner.name}. **Skills chosen:** {', '.join(sorted(self.selected))}.", "",
                 "| # | skill | action | target | why | result | s |", "|---|---|---|---|---|---|---|"]
        for s in self.trace:
            cells = [str(s["i"]), s["skill"], s["tool"], s["target"], s["why"], s["result"], str(s["seconds"])]
            lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
        with open(os.path.join(self.run_dir, "agent_log.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
