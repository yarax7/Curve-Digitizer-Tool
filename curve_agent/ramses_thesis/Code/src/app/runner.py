"""One run: papers in, Excel + JSON out. Shared by the CLI and the web app.

    resolve_inputs(["paper.pdf", "folder/", "2604.01452"]) -> paper ids (PDFs copied into data/pdfs)
    run_papers(ids, out_dir, definition=None) -> summary dict; writes the dataset package
        (docs/dataset_format.md): manifest.json, series.csv, points.csv, tables.csv, dataset.xlsx,
        papers/<id>.json, run.json
"""
import datetime
import glob
import json
import os
import re
import shutil

from src.common import paths

DEFINITIONS_DIR = os.path.join(paths.ROOT, "definitions")
RUNS_DIR = os.path.join(paths.ROOT, "runs")
ARXIV_ID = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")


def list_definitions():
    """Data definitions (properties.json, the property dictionary for Ask, is not one)."""
    if not os.path.isdir(DEFINITIONS_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(DEFINITIONS_DIR) if f.endswith(".json") and f != "properties.json")


def get_definition(name_or_path):
    from src.dataset.build import load_definition
    if not name_or_path:
        return None
    p = name_or_path if os.path.exists(name_or_path) else os.path.join(DEFINITIONS_DIR, f"{name_or_path}.json")
    return load_definition(p)


def safe_id(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "paper"


def add_pdf(src_path, paper_id=None):
    """Copy a PDF into the corpus; returns its paper id."""
    pid = safe_id(paper_id or os.path.splitext(os.path.basename(src_path))[0])
    dest = paths.pdf_path(pid)
    os.makedirs(paths.PDFS, exist_ok=True)
    if os.path.abspath(src_path) != os.path.abspath(dest):
        shutil.copyfile(src_path, dest)
    manifest = paths.load_json(paths.MANIFEST, default=[])
    if not any(m["id"] == pid for m in manifest):
        manifest.append({"id": pid, "title": os.path.basename(src_path), "field": "uploaded", "query": "upload",
                         "downloaded": datetime.date.today().isoformat()})
        paths.save_json(paths.MANIFEST, manifest)
    return pid


def add_arxiv(arxiv_id):
    from src.corpus.fetch_papers import download_pdf
    pid = ARXIV_ID.match(arxiv_id).group(1)
    if not os.path.exists(paths.pdf_path(pid)):
        download_pdf(pid, paths.pdf_path(pid))
        manifest = paths.load_json(paths.MANIFEST, default=[])
        if not any(m["id"] == pid for m in manifest):
            manifest.append({"id": pid, "title": None, "field": "arxiv", "query": "id",
                             "downloaded": datetime.date.today().isoformat()})
            paths.save_json(paths.MANIFEST, manifest)
    return pid


def resolve_inputs(inputs):
    ids = []
    for item in inputs:
        if os.path.isdir(item):
            ids += [add_pdf(p) for p in sorted(glob.glob(os.path.join(item, "*.pdf")))]
        elif item.lower().endswith(".pdf") and os.path.exists(item):
            ids.append(add_pdf(item))
        elif ARXIV_ID.match(item):
            ids.append(add_arxiv(item))
        elif os.path.exists(paths.pdf_path(item)):
            ids.append(item)                              # already in the corpus
        else:
            raise ValueError(f"not a PDF, folder, arXiv id or known paper: {item}")
    return list(dict.fromkeys(ids))


def export(records, out_dir, definition=None, answer=None, offline=False):
    from src.dataset.build import build
    from src.dataset.export import write_excel, write_json
    from src.dataset.package import write_package
    dataset = build(records, definition) if definition else None
    write_json(records, os.path.join(out_dir, "papers"))
    if answer is None:
        answer = paths.load_json(os.path.join(out_dir, "answer.json"), default=None)
    counts = write_excel(records, os.path.join(out_dir, "dataset.xlsx"), dataset, answer)
    write_package(records, out_dir, definition, dataset, answer, inputs=[r["paper"]["id"] for r in records],
                  offline=offline)
    if answer is not None:
        counts["answer_rows"] = len(answer["rows"])
        counts["answer_accept"] = sum(1 for r in answer["rows"] if r["status"] == "accept")
    if dataset:
        counts["dataset_rows"] = len(dataset["rows"])
        counts["dataset_series_used"] = dataset["n_series_used"]
        counts["dataset_series_not_used"] = len(dataset["rejected"])
    return counts


def ask_records(prompt, records, out_dir, llm_backend=None, log=print):
    """Answer a request over a run's papers; saves <out_dir>/answer.json."""
    from src.ask.answer import ask
    from src.ask.llm import get_backend
    llm = None
    if llm_backend and llm_backend != "none":
        try:
            llm = get_backend(llm_backend)
        except Exception as e:
            log(f"language model '{llm_backend}' not available ({type(e).__name__}: {e}); using rules only")
    answer = ask(prompt, [r["paper"]["id"] for r in records], records=records, llm=llm, log=log)
    paths.save_json(os.path.join(out_dir, "answer.json"), answer)
    return answer


def run_papers(ids, out_dir, definition=None, use_llm=False, log=print, progress=None, prompt=None, ask_llm=None,
               offline=False, planner="rules"):
    """The whole pipeline as one agent (src/agent/pipeline_agent.py): it chooses a skill per step."""
    from src.agent.pipeline_agent import PipelineAgent
    os.makedirs(out_dir, exist_ok=True)
    goal = {"inputs": ids, "prompt": prompt, "definition": definition["name"] if definition else None}
    agent = PipelineAgent(out_dir, goal, planner=planner, definition=definition, use_llm=use_llm, ask_llm=ask_llm,
                          offline=offline, log=log, progress=progress)
    result = agent.run()
    counts = result["counts"]           # export() counts, incl. answer and dataset rows
    summary = {"papers": result["papers"], "definition": definition["name"] if definition else None, "prompt": prompt,
               "planner": result["planner"], "skills_used": result["skills_used"],
               "finished": datetime.datetime.now().isoformat(timespec="seconds"), "counts": counts}
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def load_records(out_dir):
    d = os.path.join(out_dir, "papers")
    return [paths.load_json(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".json")] if os.path.isdir(d) else []
