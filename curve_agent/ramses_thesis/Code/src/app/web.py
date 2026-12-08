"""Web app: drop in papers, review what the agents extracted, download Excel + JSON.

Runs on the researcher's own computer (http://127.0.0.1:8000); nothing leaves the machine unless
the optional Claude agent is switched on.

Start (from Code/):  python -m src.app.web            # then open http://127.0.0.1:8000
                     python -m src.app.web --port 8080

API (used by static/index.html)
  GET  /api/definitions                      data definitions with descriptions
  POST /api/runs                             form: files (PDFs), arxiv (ids), definition, llm, prompt, ask_llm, planner
  GET  /api/runs/{run}/agent                 the pipeline agent's steps (skill, action, why, result)
  GET  /api/runs                             all runs, newest first
  GET  /api/runs/{run}                       status, progress, log tail, counts
  GET  /api/runs/{run}/figures               figures with series, conditions, review status, agent trace
  GET  /api/runs/{run}/answer                the answer to the run's request (prompt), if any
  GET  /labels                               label verification page (src/app/static/labels.html)
  GET  /api/labels/{task}/queue              items to verify, a stratified sample first
  POST /api/labels/{task}                    {item, label, agree, note}: saved as a human label
  GET  /api/runs/{run}/overlay/{paper}/{fig} overlay PNG
  POST /api/runs/{run}/review                {paper, figure, series_id, action: approve|reject|rename, name}
  GET  /api/runs/{run}/download/{xlsx|json}
"""
import argparse
import datetime
import json
import os
import queue
import re
import secrets
import threading
import traceback

from starlette.applications import Starlette
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from src.app import runner
from src.common import paths

STATIC = os.path.join(os.path.dirname(__file__), "static")
SAFE = re.compile(r"^[A-Za-z0-9._-]+$")
JOBS = queue.Queue()
LOCK = threading.Lock()


def _run_dir(run_id):
    if not SAFE.match(run_id or ""):
        raise ValueError("bad run id")
    return os.path.join(runner.RUNS_DIR, run_id)


def _status(run_id):
    return paths.load_json(os.path.join(_run_dir(run_id), "status.json"), default=None)


def _set_status(rid, **kw):
    with LOCK:
        st = _status(rid) or {}
        st.update(kw)
        paths.save_json(os.path.join(_run_dir(rid), "status.json"), st)
        return st


def _log(run_id):
    def log(line):
        with LOCK:
            st = _status(run_id) or {}
            tail = st.get("log", [])[-199:] + [line]
            st["log"] = tail
            paths.save_json(os.path.join(_run_dir(run_id), "status.json"), st)
    return log


def worker():
    """One run at a time: the models share one GPU."""
    while True:
        run_id = JOBS.get()
        st = _status(run_id)
        try:
            _set_status(run_id, state="running", started=datetime.datetime.now().isoformat(timespec="seconds"))
            definition = runner.get_definition(st.get("definition"))
            ids = runner.resolve_inputs(st["inputs"])
            _set_status(run_id, papers=ids)

            def progress(pid, fig, i, n):
                _set_status(run_id, progress={"paper": pid, "figure": fig, "i": i, "n": n,
                                              "paper_index": ids.index(pid) + 1, "papers": len(ids)})
            summary = runner.run_papers(ids, _run_dir(run_id), definition, st.get("llm", False),
                                        log=_log(run_id), progress=progress, prompt=st.get("prompt"),
                                        ask_llm=st.get("ask_llm"), planner=st.get("planner") or "rules")
            _set_status(run_id, state="done", counts=summary["counts"], finished=summary["finished"])
        except Exception as e:
            _log(run_id)(traceback.format_exc()[-1500:])
            _set_status(run_id, state="error", error=f"{type(e).__name__}: {e}")
        JOBS.task_done()


# ---------------------------------------------------------------- handlers

async def index(request):
    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())


async def definitions(request):
    out = []
    for name in runner.list_definitions():
        d = runner.get_definition(name)
        out.append({"name": name, "description": d.get("description", ""), "target": d["target"]["name"],
                    "inputs": [v["name"] for v in d["inputs"]]})
    return JSONResponse(out)


async def create_run(request):
    form = await request.form()
    # validate everything before creating the run folder, so rejected requests leave nothing behind
    uploads, ids = [], []
    for up in form.getlist("files"):
        if not getattr(up, "filename", None):
            continue
        data = await up.read()
        if not data.startswith(b"%PDF"):
            return JSONResponse({"error": f"{up.filename} is not a PDF"}, status_code=400)
        uploads.append((runner.safe_id(os.path.splitext(os.path.basename(up.filename))[0]) + ".pdf", data))
    for tok in re.split(r"[\s,;]+", form.get("arxiv", "") or ""):
        if tok:
            if not runner.ARXIV_ID.match(tok):
                return JSONResponse({"error": f"'{tok}' is not an arXiv id like 2604.01452"}, status_code=400)
            ids.append(tok)
    if not uploads and not ids:
        return JSONResponse({"error": "add at least one PDF or arXiv id"}, status_code=400)
    definition = form.get("definition") or None
    if definition and definition not in runner.list_definitions():
        return JSONResponse({"error": f"unknown data definition '{definition}'"}, status_code=400)

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    d = _run_dir(run_id)
    os.makedirs(os.path.join(d, "uploads"), exist_ok=True)
    inputs = []
    for name, data in uploads:
        dest = os.path.join(d, "uploads", name)
        with open(dest, "wb") as f:
            f.write(data)
        inputs.append(dest)
    inputs += ids
    ask_llm = form.get("ask_llm") or "none"
    if ask_llm not in ("none", "local", "claude"):
        return JSONResponse({"error": f"unknown language model option '{ask_llm}'"}, status_code=400)
    planner = form.get("planner") or "rules"
    if planner not in ("rules", "local", "claude"):
        return JSONResponse({"error": f"unknown planner '{planner}'"}, status_code=400)
    _set_status(run_id, run_id=run_id, state="queued", inputs=inputs, definition=definition,
                llm=form.get("llm") in ("1", "true", "on"), created=datetime.datetime.now().isoformat(timespec="seconds"),
                prompt=(form.get("prompt") or "").strip() or None, ask_llm=ask_llm, planner=planner, log=[])
    JOBS.put(run_id)
    return JSONResponse({"run_id": run_id})


async def list_runs(request):
    out = []
    if os.path.isdir(runner.RUNS_DIR):
        for r in sorted(os.listdir(runner.RUNS_DIR), reverse=True):
            st = paths.load_json(os.path.join(runner.RUNS_DIR, r, "status.json"), default=None)
            if st:
                out.append({k: st.get(k) for k in ("run_id", "state", "created", "definition", "papers", "counts")})
    return JSONResponse(out)


async def run_status(request):
    st = _status(request.path_params["run"])
    if st is None:
        return JSONResponse({"error": "no such run"}, status_code=404)
    st = dict(st)
    st["log"] = st.get("log", [])[-40:]
    return JSONResponse(st)


def _records(run_id):
    return runner.load_records(_run_dir(run_id))


async def run_figures(request):
    run_id = request.path_params["run"]
    out = []
    for rec in _records(run_id):
        pid = rec["paper"]["id"]
        for f in rec["figures"]:
            series = [{k: s.get(k) for k in ("series_id", "name", "kind", "x", "y", "conditions", "n_points",
                                             "confidence", "status", "notes", "dataset")} for s in f["series"]]
            pending = sum(1 for s in f["series"] if s["status"] == "review")
            out.append({"paper": pid, "title": rec["paper"].get("title"), "figure": f["figure"], "page": f["page"],
                        "tier": f.get("tier"), "caption": (f.get("caption") or {}).get("text"),
                        "needs_review": f.get("needs_review"), "pending": pending,
                        "reasons": f.get("review_reasons", [])[:6], "series": series,
                        "trace": [{"from": m["sender"], "to": m["to"], "kind": m["kind"], "note": m["note"]}
                                  for m in f.get("trace", [])]})
    out.sort(key=lambda f: (-f["pending"], not f["needs_review"], f["paper"], f["figure"]))
    return JSONResponse(out)


async def run_agent(request):
    t = paths.load_json(os.path.join(_run_dir(request.path_params["run"]), "agent_trace.json"), default=None)
    return JSONResponse(t) if t is not None else JSONResponse({"error": "no agent trace yet"}, status_code=404)


async def run_answer(request):
    a = paths.load_json(os.path.join(_run_dir(request.path_params["run"]), "answer.json"), default=None)
    return JSONResponse(a) if a is not None else JSONResponse({"error": "this run has no request"}, status_code=404)


# ---------------------------------------------------------------- label verification

LABEL_TASKS = ("classification", "detection", "curves", "tables", "conditions", "prompts", "ask")


def _label_split(task, item):
    from src.evaluation import labels
    return labels.split_of(item.split("/")[0]) if "/" in item else "all"


async def labels_page(request):
    with open(os.path.join(STATIC, "labels.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())


async def label_queue(request):
    """A stratified 10% sample per split (at least 5 items), not yet checked by a person, then the rest."""
    import random
    from src.evaluation import labels
    task = request.path_params["task"]
    if task not in LABEL_TASKS:
        return JSONResponse({"error": "unknown task"}, status_code=404)
    items = labels.items(task)
    by_split = {}
    for k in sorted(items):
        by_split.setdefault(_label_split(task, k), []).append(k)
    sample = []
    for s, ks in sorted(by_split.items()):
        sample += random.Random(16102026).sample(ks, min(len(ks), max(5, round(0.1 * len(ks)))))
    human = [k for k, v in items.items() if v["source"] == "human"]
    todo = [k for k in sample if k not in human]
    return JSONResponse({"task": task, "total": len(items), "sample": len(sample), "checked": len(human),
                         "checked_in_sample": len([k for k in sample if k in human]),
                         "queue": [{"item": k, "split": _label_split(task, k), **items[k]} for k in todo]})


async def label_image(request):
    """Render what the label is about: page with boxes, crop, review card, or table region."""
    import io
    from src.evaluation import contact_sheets as C
    task, item = request.path_params["task"], request.query_params.get("item", "")
    parts = item.split("/")
    if not parts or not SAFE.match(parts[0]) or any(not SAFE.match(p) for p in parts):
        return Response(status_code=400)
    pid = parts[0]
    try:
        if task == "detection":
            img = C.tile_pages(pid, [int(parts[1][1:])], height=900)[0][1]
        elif task in ("classification", "curves"):
            recs = {os.path.splitext(r["file"])[0]: r for r in C.figure_records(pid)}
            rec = recs[parts[1]]
            img = C.card(pid, rec) if task == "curves" else \
                __import__("PIL.Image", fromlist=["Image"]).open(
                    [q for c, q in paths.find_figures(pid) if os.path.basename(q) == rec["file"]][0]).convert("RGB")
        elif task == "tables":
            from src.context.tables import extract_tables
            t = next(t for t in extract_tables(pid) if t["table_id"] == parts[1])
            img = C.tile_table(pid, t, width=900)
        else:
            return Response(status_code=404)
    except (KeyError, StopIteration, IndexError, ValueError):
        return Response(status_code=404)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


async def label_save(request):
    from src.evaluation import labels
    task = request.path_params["task"]
    if task not in LABEL_TASKS:
        return JSONResponse({"error": "unknown task"}, status_code=404)
    body = await request.json()
    item = body.get("item")
    items = labels.items(task)
    if item not in items:
        return JSONResponse({"error": "unknown item"}, status_code=404)
    label = items[item]["label"] if body.get("agree") else body.get("label")
    if label is None:
        return JSONResponse({"error": "send agree=true or a corrected label"}, status_code=400)
    rec = labels.put(task, item, label, source="human", note=body.get("note"))
    return JSONResponse({"ok": True, "item": item, "label": rec})


async def overlay(request):
    pid, fig = request.path_params["paper"], request.path_params["fig"]
    if not (SAFE.match(pid) and SAFE.match(fig)):
        return Response(status_code=400)
    for p in (os.path.join(paths.step3_dir(pid), f"{fig}_replot.png"),
              *[q for _, q in paths.find_figures(pid) if os.path.basename(q) == fig + ".png"]):
        if os.path.exists(p):
            return FileResponse(p, media_type="image/png")
    return Response(status_code=404)


async def review(request):
    run_id = request.path_params["run"]
    body = await request.json()
    pid, fig, sid, action = body.get("paper"), body.get("figure"), body.get("series_id"), body.get("action")
    if action not in ("approve", "reject", "rename") or not (SAFE.match(pid or "") and SAFE.match(fig or "")):
        return JSONResponse({"error": "bad request"}, status_code=400)
    path = os.path.join(_run_dir(run_id), "papers", f"{pid}.json")
    rec = paths.load_json(path)
    if rec is None:
        return JSONResponse({"error": "no such paper in this run"}, status_code=404)
    hit = None
    for f in rec["figures"]:
        if f["figure"] == fig:
            for s in f["series"]:
                if s["series_id"] == sid:
                    hit = s
    if hit is None:
        return JSONResponse({"error": "no such series"}, status_code=404)
    if action == "approve":
        hit["status"] = "accept"
        hit["notes"].append("approved by reviewer")
    elif action == "reject":
        hit["status"] = "drop"
        hit["notes"].append("rejected by reviewer")
    else:
        from src.context.conditions import merge, parse_conditions
        hit["name"] = (body.get("name") or "").strip() or None
        hit["conditions"] = merge(parse_conditions(hit["name"], "legend (edited)"),
                                  [c for c in hit["conditions"] if c["source"] != "legend"])
        hit["notes"].append("renamed by reviewer")
    paths.save_json(path, rec)
    st = _status(run_id) or {}
    runner.export(_records(run_id), _run_dir(run_id), runner.get_definition(st.get("definition")))
    return JSONResponse({"ok": True, "series": {k: hit.get(k) for k in ("series_id", "name", "status", "conditions", "notes")}})


async def download(request):
    run_id, kind = request.path_params["run"], request.path_params["kind"]
    d = _run_dir(run_id)
    if kind == "xlsx":
        p = os.path.join(d, "dataset.xlsx")
        return FileResponse(p, filename=f"figure-data-{run_id}.xlsx") if os.path.exists(p) else Response(status_code=404)
    if kind == "json":
        p = os.path.join(d, "all_papers.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(_records(run_id), f, ensure_ascii=False)
        return FileResponse(p, filename=f"figure-data-{run_id}.json")
    return Response(status_code=404)


routes = [
    Route("/", index),
    Route("/api/definitions", definitions),
    Route("/api/runs", create_run, methods=["POST"]),
    Route("/api/runs", list_runs),
    Route("/api/runs/{run}", run_status),
    Route("/api/runs/{run}/figures", run_figures),
    Route("/api/runs/{run}/answer", run_answer),
    Route("/api/runs/{run}/agent", run_agent),
    Route("/labels", labels_page),
    Route("/api/labels/{task}/queue", label_queue),
    Route("/api/labels/{task}/image", label_image),
    Route("/api/labels/{task}", label_save, methods=["POST"]),
    Route("/api/runs/{run}/overlay/{paper}/{fig}", overlay),
    Route("/api/runs/{run}/review", review, methods=["POST"]),
    Route("/api/runs/{run}/download/{kind}", download),
]


def create_app(start_worker=True):
    app = Starlette(routes=routes)
    if start_worker:
        threading.Thread(target=worker, daemon=True).start()
    return app


def main():
    import uvicorn
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    print(f"Open http://127.0.0.1:{a.port} in your browser (Ctrl+C to stop)")
    uvicorn.run(create_app(), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
