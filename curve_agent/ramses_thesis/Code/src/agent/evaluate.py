"""How well does each planner choose the skills a goal needs?

32 goals (requests in words, data definitions, plain task descriptions). Each has the skills it
REQUIRES and the skills that are acceptable but not needed (OPTIONAL). A choice is correct when
it contains every required skill and nothing outside required + optional.

Planners: rules, local (free local model), claude (only with an API key). Scored on the model's
own choice ("raw") and after the hard constraints ("final", what the agent actually runs).

The goals and their expected skills were written by the same author as the rule planner, after the
rules were written and frozen; that favours the rules (disclosed in docs/pipeline_agent.md).

Usage (from Code/):  python -m src.agent.evaluate --planners rules local
Writes docs/agent_eval.md.
"""
import argparse
import os
import time

from src.agent.planner import SELECTABLE, constrain, get_planner
from src.agent.skills import load_skills
from src.common import paths

C, T, M, P = "curve-extraction", "table-extraction", "micrograph-analysis", "property-request"

# (goal, required, optional)
GOALS = [
    ({}, {C, T}, {M}),
    ({"prompt": "extract the mechanical properties of Ti-6Al-4V"}, {C, T, P}, set()),
    ({"prompt": "yield strength of AA6061-T6 from the tables"}, {T, P}, set()),
    ({"prompt": "hardness versus aging time from the figures"}, {C, P}, set()),
    ({"prompt": "grain size of the steels from the micrographs"}, {M, P}, set()),
    ({"prompt": "particle size distribution of the nanoparticles in the TEM images"}, {M, P}, set()),
    ({"definition": "stress_strain"}, {C}, set()),
    ({"definition": "battery_voltage_capacity"}, {C}, set()),
    ({"text": "Collect all curve data from these papers"}, {C}, set()),
    ({"text": "Get every table of material properties"}, {T}, set()),
    ({"prompt": "band gap of the perovskites"}, {C, T, P}, set()),
    ({"prompt": "thermal conductivity versus temperature"}, {C, P}, {T}),
    ({"prompt": "how stiff are these alloys"}, {P}, {C, T}),
    ({"prompt": "capacity retention over cycles for the battery cells"}, {C, P}, {T}),
    ({"prompt": "porosity of the printed parts from the SEM images"}, {M, P}, {T}),
    ({"text": "Measure the scale bars in the microscopy figures"}, {M}, set()),
    ({"prompt": "compositions of the alloys listed in the tables"}, {T, P}, set()),
    ({"prompt": "stress-strain curves at different temperatures"}, {C, P}, {T}),
    ({"prompt": "Vickers hardness HV of the welds"}, {P}, {C, T}),
    ({"prompt": "XRD peak positions"}, {C, P}, {T}),
    ({"prompt": "elongation at break, from the text and tables only"}, {T, P}, set()),
    ({"prompt": "corrosion current density from the polarization curves"}, {C, P}, {T}),
    ({"definition": "corrosion_polarization"}, {C}, set()),
    ({"text": "Build a dataset of everything numeric in these papers"}, {C, T}, {M}),
    ({"prompt": "grain size and yield strength for a Hall-Petch fit"}, {P}, {C, T, M}),
    ({"prompt": "dislocation density measured by TEM"}, {M, P}, {T}),
    ({"prompt": "fatigue life S-N data"}, {C, P}, {T}),
    ({"prompt": "Young's modulus values reported in tables"}, {T, P}, set()),
    ({"text": "Only the figures, I do not need the tables"}, {C}, set()),
    ({"prompt": "melting temperature of the alloys"}, {P}, {C, T}),
    ({"prompt": "size of the precipitates and the hardness"}, {M, P}, {C, T}),
    ({"text": "Check the microstructure images and calibrate them"}, {M}, set()),
]


def judge(chosen, required, optional):
    chosen = set(chosen)
    return required <= chosen <= (required | optional)


def evaluate(planner_name):
    skills = load_skills()
    planner = get_planner(planner_name)
    rows, t0 = [], time.time()
    for goal, req, opt in GOALS:
        raw = set(planner.select(goal, skills))
        final, fixes = constrain(goal, {s: "" for s in raw})
        rows.append({"goal": goal, "required": req, "optional": opt, "raw": raw, "final": set(final), "fixes": fixes,
                     "rejected": list(getattr(planner, "rejected", []))})
    secs = (time.time() - t0) / len(GOALS)
    return rows, secs


def per_skill(rows, key):
    out = {}
    for s in SELECTABLE:
        tp = sum(1 for r in rows if s in r[key] and s in r["required"])
        fp = sum(1 for r in rows if s in r[key] and s not in r["required"] | r["optional"])
        fn = sum(1 for r in rows if s not in r[key] and s in r["required"])
        out[s] = (tp, fp, fn)
    return out


def describe(goal):
    if goal.get("prompt"):
        return f'request: "{goal["prompt"]}"'
    if goal.get("definition"):
        return f"definition: {goal['definition']}"
    return f'task: "{goal["text"]}"' if goal.get("text") else "(no goal: everything)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planners", nargs="+", default=["rules", "local"])
    a = ap.parse_args()
    res = {}
    for p in a.planners:
        try:
            res[p] = evaluate(p)
            print(p, "done")
        except Exception as e:
            print(f"{p}: not available ({type(e).__name__}: {e})")
    short = {C: "curves", T: "tables", M: "micrographs", P: "request"}
    L = ["# Pipeline agent: skill selection", "", "*Generated by `python -m src.agent.evaluate`. Do not edit by hand.*", "",
         f"{len(GOALS)} goals. A choice is **correct** when it contains every required skill and nothing outside "
         "required + acceptable. *Raw* is the planner's own choice; *final* is after the hard constraints "
         "(a request needs property-request, a data definition needs curve-extraction, at least one extraction skill).",
         "", "| planner | correct (raw) | correct (final) | constraint fixes | unknown skill names | time per goal |",
         "|---|---|---|---|---|---|"]
    for p, (rows, secs) in res.items():
        raw = sum(judge(r["raw"], r["required"], r["optional"]) for r in rows)
        fin = sum(judge(r["final"], r["required"], r["optional"]) for r in rows)
        fixes = sum(len(r["fixes"]) for r in rows)
        unk = sum(len(r["rejected"]) for r in rows)
        L.append(f"| {p} | {raw}/{len(rows)} ({100 * raw / len(rows):.0f}%) | {fin}/{len(rows)} ({100 * fin / len(rows):.0f}%) "
                 f"| {fixes} | {unk} | {secs:.2f} s |")
    L += ["", "### Per skill (final choice): precision / recall", "", "| skill | " + " | ".join(res) + " |",
          "|---|" + "---|" * len(res)]
    for s in SELECTABLE:
        cells = []
        for p, (rows, _) in res.items():
            tp, fp, fn = per_skill(rows, "final")[s]
            pr = f"{100 * tp / (tp + fp):.0f}%" if tp + fp else "–"
            rc = f"{100 * tp / (tp + fn):.0f}%" if tp + fn else "–"
            cells.append(f"{pr} / {rc}")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "### Every goal (final choice; ✓ correct)", "",
          "| goal | required (+ acceptable) | " + " | ".join(res) + " |", "|---|---|" + "---|" * len(res)]
    for i, (goal, req, opt) in enumerate(GOALS):
        exp = ", ".join(short[s] for s in SELECTABLE if s in req) + (" (+ " + ", ".join(short[s] for s in SELECTABLE if s in opt) + ")" if opt else "")
        cells = []
        for p, (rows, _) in res.items():
            r = rows[i]
            mark = "✓" if judge(r["final"], req, opt) else "✗"
            cells.append(f"{mark} " + ", ".join(short[s] for s in SELECTABLE if s in r["final"]))
        L.append(f"| {describe(goal)} | {exp} | " + " | ".join(cells) + " |")
    out = os.path.join(paths.ROOT, "docs", "agent_eval.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"written {out}")


if __name__ == "__main__":
    main()
