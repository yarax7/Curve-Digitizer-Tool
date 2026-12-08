"""Pipeline agent: skills are valid, the planner's constraints hold, the tool CLI works, and a real
run uses a skill per step and writes its trace into the dataset package.

Run from Code/:  python -m tests.test_pipeline_agent
"""
import io
import json
import os
import shutil
import tempfile
from contextlib import redirect_stdout

from src.agent import tools as T
from src.agent.planner import SELECTABLE, RulePlanner, constrain
from src.agent.skills import load_skills


def test_skills_are_valid():
    skills = load_skills()
    assert len(skills) >= 9
    for name, s in skills.items():
        assert s.description and len(s.description) <= 1024, name
        assert s.tools and all(t in T.TOOLS for t in s.tools), f"{name}: unknown tool in {s.tools}"
        assert "## How to run" in s.body and "python -m src.agent.tools" in s.body, name
    assert set(SELECTABLE) <= set(skills)
    assert [s.step for s in skills.values()] == sorted(s.step for s in skills.values())


def test_rule_planner_and_constraints():
    skills = load_skills()
    p = RulePlanner()
    sel = p.select({"prompt": "yield strength of AA6061-T6 from the tables"}, skills)
    assert set(sel) == {"table-extraction", "property-request"}
    assert "micrograph-analysis" in p.select({"prompt": "grain size from the TEM images"}, skills)
    assert "micrograph-analysis" not in p.select({"prompt": "thermal conductivity versus temperature"}, skills)
    fixed, fixes = constrain({"prompt": "hardness", "definition": "stress_strain"}, {})
    assert {"property-request", "curve-extraction"} <= set(fixed) and len(fixes) == 2
    fixed, fixes = constrain({}, {"property-request": "x"})
    assert "property-request" not in fixed and "curve-extraction" in fixed


def test_tool_cli():
    with tempfile.TemporaryDirectory() as run:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = T.main(["add_papers", "--run", run, "--inputs", "0709.0266"])
        assert code == 0 and json.loads(buf.getvalue())["papers"] == ["0709.0266"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert T.main(["nope", "--run", run]) == 2
        assert T._parse(["--inputs", "a", "b", "--paper", "x"]) == {"inputs": ["a", "b"], "paper": "x"}


def test_agent_run_uses_a_skill_per_step():
    from src.agent.pipeline_agent import PipelineAgent
    run = tempfile.mkdtemp()
    try:
        agent = PipelineAgent(run, {"inputs": ["0709.0266"], "prompt": "conductivity versus frequency"}, log=None)
        out = agent.run()
        used = out["skills_used"]
        for s in ("paper-intake", "figure-finding", "curve-extraction", "property-request", "quality-review",
                  "dataset-builder"):
            assert used.get(s), f"{s} not used: {used}"
        assert "micrograph-analysis" not in used          # the goal does not need sizes
        man = json.load(open(os.path.join(run, "manifest.json"), encoding="utf-8"))
        assert man["agent"]["skills_used"] == used and "agent_trace.json" in man["files"]
        steps = json.load(open(os.path.join(run, "agent_trace.json"), encoding="utf-8"))["steps"]
        assert steps[0]["skill"] == "planner" and all(s["why"] for s in steps)
        # a second run with the same goal continues from the saved state: no step is repeated
        n = len(steps)
        PipelineAgent(run, {"inputs": ["0709.0266"], "prompt": "conductivity versus frequency"}, log=None).run()
        steps2 = json.load(open(os.path.join(run, "agent_trace.json"), encoding="utf-8"))["steps"]
        assert len(steps2) == n + 1 and steps2[-1]["skill"] == "dataset-builder"
    finally:
        shutil.rmtree(run, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
