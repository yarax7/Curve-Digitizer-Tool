"""Runs the agents on every figure of a paper and returns the paper record.

    process_paper("0709.0266", definition=None, use_llm=False) -> record (see src/dataset/records.py)

Per figure, the orchestrator posts one "extract" message to the FigureAgent and then delivers
messages until none are left (or MAX_STEPS, a safety stop). The conversation goes into the
figure's `trace`. Papers that have not been through Step 1 yet are processed first (figure
detection and classification), so a PDF dropped into the web app works end to end.
"""
import os

from src.agents.base import Blackboard, Message
from src.agents.checker_agent import CheckerAgent
from src.agents.context_agent import ContextAgent
from src.agents.dataset_agent import DatasetAgent
from src.agents.figure_agent import FigureAgent
from src.agents.llm_agent import LLMAgent
from src.common import paths

MAX_STEPS = 25
_MODELS = {}


def ensure_step1(pid, log=print):
    """Figure detection + classification for a paper that has not had them yet."""
    if os.path.exists(os.path.join(paths.figures_dir(pid), "figures.json")):
        return
    from src.step1_extraction.classify_figures import classify_paper, load_clip
    from src.step1_extraction.extract_figures import extract_and_crop_figures, load_layout_models
    if "layout" not in _MODELS:
        _MODELS["layout"] = load_layout_models()
    if "clip" not in _MODELS:
        _MODELS["clip"] = load_clip()
    log(f"{pid}: finding figures (Step 1)")
    extract_and_crop_figures(pid, _MODELS["layout"])
    classify_paper(pid, *_MODELS["clip"])


def _save_result(pid, stem, res):
    """An agent changed the extraction (e.g. adopted a stricter re-trace): keep data and overlay in step."""
    from PIL import Image

    from src.step3_extraction.series import write_outputs
    from src.step3_extraction.verify import overlay
    fig = next((p for _, p in paths.find_figures(pid) if os.path.basename(p) == stem + ".png"), None)
    out = paths.step3_dir(pid)
    write_outputs(out, stem, res)
    if fig and res["tier"].startswith("C"):
        overlay(res, Image.open(fig).convert("RGB")).save(os.path.join(out, f"{stem}_replot.png"))


def make_agents(llm_agent=None):
    agents = [FigureAgent(), ContextAgent(), CheckerAgent(), DatasetAgent(), llm_agent or LLMAgent()]
    return {a.name: a for a in agents}


def process_figure(pid, rec, definition=None, use_llm=False, agents=None, log=None):
    agents = agents or make_agents()
    board = Blackboard(pid, rec, definition, use_llm)
    queue = [Message("orchestrator", "figure", "extract", note="extract the data from this figure")]
    steps = 0
    while queue and steps < MAX_STEPS:
        msg = queue.pop(0)
        board.log.append(msg.summary())
        if log:
            log(f"  [{msg.sender} -> {msg.to}] {msg.kind}: {msg.note}")
        steps += 1
        if msg.to == "orchestrator":
            continue
        agent = agents.get(msg.to)
        if agent is None:
            continue
        queue.extend(agent.handle(msg, board))
    if steps >= MAX_STEPS:
        board.log.append(Message("orchestrator", "-", "stopped", note="safety stop: too many messages").summary())
    if board.state.get("result_changed") and pid != "stub":
        _save_result(pid, board.figure, board.state["result"])
    record = board.state.get("record")
    if record is None:                                   # no data: keep a record so the figure is visible
        record = {"figure": board.figure, "page": rec["page"], "class": rec.get("class"), "tier": None,
                  "caption": board.state.get("caption"), "conditions": [], "panels": [], "series": [],
                  "needs_review": False, "review_reasons": [m["note"] for m in board.log if m["kind"] == "no_data"]}
    record["trace"] = board.log
    return record


def manifest_row(pid):
    for m in paths.load_json(paths.MANIFEST, default=[]):
        if m["id"] == pid:
            return {k: m.get(k) for k in ("id", "title", "field", "published", "primary_category", "query")}
    return {"id": pid, "title": None, "field": "uploaded"}


def process_paper(pid, definition=None, use_llm=False, classes=("curves",), log=print, progress=None,
                  tables=True, llm_agent=None):
    ensure_step1(pid, log)
    from src.context.tables import extract_tables
    recs = [r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])
            if r.get("class") in classes]
    agents = make_agents(llm_agent)
    figures = []
    for i, rec in enumerate(recs, 1):
        if progress:
            progress(pid, rec["file"][:-4], i, len(recs))
        log(f"{pid}/{rec['file'][:-4]}")
        try:
            figures.append(process_figure(pid, rec, definition, use_llm, agents, log=log))
        except Exception as e:                           # one bad figure must not stop the paper
            figures.append({"figure": rec["file"][:-4], "page": rec["page"], "class": rec.get("class"), "tier": None,
                            "caption": None, "conditions": [], "panels": [], "series": [], "needs_review": True,
                            "review_reasons": [f"error: {type(e).__name__}: {e}"], "trace": []})
            log(f"  ERROR {type(e).__name__}: {e}")
    return {"paper": manifest_row(pid), "figures": figures,
            "tables": extract_tables(pid) if tables else []}
