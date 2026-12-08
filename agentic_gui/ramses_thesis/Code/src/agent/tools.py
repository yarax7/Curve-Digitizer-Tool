"""The actions behind the skills. Every tool works on a run folder, so the pipeline agent, an
external agent calling the CLI, and a person can all continue the same run:

    <run>/agent_state.json   goal, papers, what has been done (written by the pipeline agent)
    <run>/papers/<id>.json   the paper records (figures, tables, micrographs) the tools fill in
    <run>/...                the dataset package, once build_dataset has run

CLI (from Code/), one JSON object printed per call:
    python -m src.agent.tools list
    python -m src.agent.tools add_papers --run runs/demo --inputs my_papers\\ 2405.08900
    python -m src.agent.tools extract_curves --run runs/demo --paper 2405.08900 --figure fig_p6_1
"""
import inspect
import json
import os
import sys

from src.common import paths

TOOLS = {}


def tool(fn):
    TOOLS[fn.__name__] = fn
    return fn


# ---------------------------------------------------------------- run folder

def record_path(run, pid):
    return os.path.join(run, "papers", f"{pid}.json")


def load_record(run, pid):
    from src.agents.orchestrator import manifest_row
    return paths.load_json(record_path(run, pid), default=None) or \
        {"paper": manifest_row(pid), "figures": [], "tables": [], "micrographs": []}


def save_record(run, rec):
    paths.save_json(record_path(run, rec["paper"]["id"]), rec)


def load_records(run):
    d = os.path.join(run, "papers")
    return [paths.load_json(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")] \
        if os.path.isdir(d) else []


def state(run):
    return paths.load_json(os.path.join(run, "agent_state.json"), default={})


def _definition(run, definition=None):
    if isinstance(definition, dict):
        return definition
    from src.app.runner import get_definition
    return get_definition(definition or state(run).get("goal", {}).get("definition"))


def _figure_rec(pid, figure):
    recs = paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])
    rec = next((r for r in recs if r["file"][:-4] == figure), None)
    if rec is None:
        raise ValueError(f"figure {pid}/{figure} not found (run find_figures first)")
    return rec


# ---------------------------------------------------------------- tools (one or more per skill)

@tool
def add_papers(run, inputs, offline=False):
    """paper-intake: PDF files, folders or arXiv ids -> paper ids."""
    from src.app import runner
    if isinstance(inputs, str):
        inputs = [inputs]
    if offline:
        bad = [i for i in inputs if runner.ARXIV_ID.match(i) and not os.path.exists(i)
               and not os.path.exists(paths.pdf_path(i))]
        if bad:
            raise ValueError(f"offline: arXiv ids need the internet ({', '.join(bad)}); give the PDF files instead")
    ids = runner.resolve_inputs(inputs)
    os.makedirs(os.path.join(run, "papers"), exist_ok=True)
    return {"papers": ids, "added": len(ids)}


@tool
def find_figures(run, paper, log=None):
    """figure-finding: detect, crop and classify the figures of one paper."""
    from src.agents.orchestrator import ensure_step1
    ensure_step1(paper, log=log or (lambda s: None))
    recs = paths.load_json(os.path.join(paths.figures_dir(paper), "figures.json"), default=[])
    figs = [{"figure": r["file"][:-4], "page": r["page"], "class": r.get("class"),
             "class_confidence": r.get("class_confidence")} for r in recs]
    by = {}
    for f in figs:
        by[f["class"]] = by.get(f["class"], 0) + 1
    return {"paper": paper, "figures": figs, "by_class": by}


@tool
def read_axes(run, paper, figure):
    """axis-reading: axes, units, ticks, calibration and legend of one figure."""
    from src.agents.figure_agent import ensure_step2
    from src.mcp_server.figure2data import read_axes as _read
    if not paths.load_json(os.path.join(paths.step3_dir(paper), f"{figure}.json")):
        ensure_step2(paper, figure)
    return _read(paper, figure)


@tool
def extract_curves(run, paper, figure, definition=None, use_llm=False, log=None):
    """curve-extraction: data series of one curve figure (figure agents: extract, context, check)."""
    from src.agents.orchestrator import process_figure
    rec = _figure_rec(paper, figure)
    try:
        fig = process_figure(paper, rec, _definition(run, definition), use_llm, log=log)
    except Exception as e:                  # same record as the orchestrator writes: the figure stays visible
        fig = {"figure": figure, "page": rec["page"], "class": rec.get("class"), "tier": None, "caption": None,
               "conditions": [], "panels": [], "series": [], "needs_review": True,
               "review_reasons": [f"error: {type(e).__name__}: {e}"], "trace": []}
    r = load_record(run, paper)
    r["figures"] = [f for f in r["figures"] if f["figure"] != figure] + [fig]
    r["figures"].sort(key=lambda f: (f["page"], f["figure"]))
    save_record(run, r)
    return {"paper": paper, "figure": figure, "tier": fig.get("tier"),
            "series": [{"id": s["series_id"], "name": s.get("name"), "kind": s["kind"], "n_points": s["n_points"],
                        "confidence": s["confidence"], "status": s["status"],
                        "x_unit": (s.get("x") or {}).get("unit"), "y_unit": (s.get("y") or {}).get("unit"),
                        "conditions": [f"{c['name']}={c['value']}{c.get('unit') or ''}" for c in s.get("conditions", [])]}
                       for s in fig["series"]],
            "needs_review": fig.get("needs_review"), "review_reasons": fig.get("review_reasons", [])[:5],
            "trace": [m["note"] for m in fig.get("trace", [])][:12]}


@tool
def extract_tables(run, paper):
    """table-extraction: validated tables of one paper."""
    from src.context.tables import extract_tables as _tables
    tables = _tables(paper)
    r = load_record(run, paper)
    r["tables"] = tables
    save_record(run, r)
    return {"paper": paper, "kept": sum(1 for t in tables if t["status"] != "drop"),
            "tables": [{"table_id": t["table_id"], "page": t["page"], "status": t["status"], "n_rows": len(t["rows"]),
                        "header": [c for c in (t["rows"][0] if t["rows"] else []) if c][:8]}
                       for t in tables if t["status"] != "drop"]}


@tool
def analyze_micrograph(run, paper, figure):
    """micrograph-analysis: scale bar -> nm/px, experimental particle statistics."""
    import warnings

    from src.images.micrograph import analyze
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = analyze(paper, _figure_rec(paper, figure))
    res["status"] = "review"                      # particle sizes are experimental; the scale is the result
    r = load_record(run, paper)
    r.setdefault("micrographs", [])
    r["micrographs"] = [m for m in r["micrographs"] if m["figure"] != figure] + [res]
    save_record(run, r)
    return {k: res.get(k) for k in ("paper", "figure", "scale_bar", "nm_per_px", "particles", "warnings")} | \
        {"particles": ({k: v for k, v in res["particles"].items() if k != "histogram"} if res.get("particles") else None)}


@tool
def answer_request(run, prompt, llm=None, log=None):
    """property-request: values that answer a request in words."""
    from src.app.runner import ask_records
    answer = ask_records(prompt, load_records(run), run, llm, log=log or (lambda s: None))
    by = {"accept": 0, "review": 0, "drop": 0}
    for r in answer["rows"]:
        by[r["status"]] += 1
    q = answer["query"]
    return {"understood": {k: q.get(k) for k in ("properties", "materials", "versus", "sources", "method")},
            "rows": len(answer["rows"]), "by_status": by,
            "examples": [f"{r['paper']} {r['property']} = {r['value']:g} {r['unit'] or ''} ({r['source']}, {r['status']})"
                         for r in answer["rows"][:6]], "message": answer.get("message")}


@tool
def review(run):
    """quality-review: everything a person must check, with reasons."""
    items, curves = [], {"accept": 0, "review": 0, "drop": 0}
    by_reason = {}

    def add(where, what, reason):
        items.append({"where": where, "what": what, "reason": reason})
        key = reason.split(":")[0][:60]
        by_reason[key] = by_reason.get(key, 0) + 1

    for rec in load_records(run):
        pid = rec["paper"]["id"]
        for f in rec["figures"]:
            where = f"{pid}/{f['figure']}"
            if not f["series"]:
                add(where, "figure", "no data: " + ("; ".join(f.get("review_reasons", [])) or "no series")[:200])
            elif f.get("needs_review"):
                add(where, "figure", "checker flagged: " + "; ".join(f.get("review_reasons", []))[:200])
            for s in f["series"]:
                curves[s["status"]] += 1
                if s["status"] != "accept":
                    why = "; ".join(s.get("notes", [])) or (
                        "traced from image" if (f.get("tier") or "").startswith("C") else f"confidence {s['confidence']}")
                    add(f"{where}/{s['series_id']}", f"curve ({s['status']})", why)
        for t in rec.get("tables", []):
            if t["status"] == "review":
                add(f"{pid}/{t['table_id']}", "table", "; ".join(t["reasons"]) or "table needs review")
        for m in rec.get("micrographs", []):
            if m.get("particles"):
                add(f"{pid}/{m['figure']}", "micrograph", "particle statistics are experimental")
    return {"curves": curves, "items": len(items), "by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
            "first_items": items[:15]}


@tool
def build_dataset(run, definition=None, offline=False):
    """dataset-builder: the dataset package (docs/dataset_format.md)."""
    from src.app.runner import export
    counts = export(load_records(run), run, _definition(run, definition), offline=offline)
    man = paths.load_json(os.path.join(run, "manifest.json"), default={})
    return {"counts": counts, "files": man.get("files", []), "package": os.path.abspath(run)}


# ---------------------------------------------------------------- CLI

def _parse(argv):
    """--key value [value ...] pairs; several values become a list."""
    out, key = {}, None
    for tok in argv:
        if tok.startswith("--"):
            key = tok[2:].replace("-", "_")
            out[key] = True
        elif key is not None:
            out[key] = tok if out[key] is True else (out[key] + [tok] if isinstance(out[key], list) else [out[key], tok])
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "list"):
        print(json.dumps({name: {"doc": fn.__doc__, "args": [p for p in inspect.signature(fn).parameters if p != "log"]}
                          for name, fn in TOOLS.items()}, indent=1))
        return 0
    name, args = argv[0], _parse(argv[1:])
    if name not in TOOLS:
        print(json.dumps({"error": f"unknown tool {name}", "tools": list(TOOLS)}))
        return 2
    if "run" not in args:
        print(json.dumps({"error": "give --run <folder>"}))
        return 2
    if name == "add_papers" and isinstance(args.get("inputs"), str):
        args["inputs"] = [args["inputs"]]
    try:
        out = TOOLS[name](**args)
    except Exception as e:
        out = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    return 1 if "error" in out else 0


if __name__ == "__main__":
    sys.exit(main())
