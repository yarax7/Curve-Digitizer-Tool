#!/usr/bin/env python3
"""
agent_bridge.py
---------------
Connects the curve digitizer GUI to the thesis pipeline (Tesis/Code).

Thesis code runs in its own environment (Tesis/Code/.venv) through gui_worker.py, in a separate process, so his
pinned packages (torch, surya-ocr, pillow 10.4, ...) never mix with the GUI's. This module only starts that
process, reads its JSON result and turns it into the GUI's Digitization (calibration crosses + pixel points), so
editing, saving and reopening work exactly as before.

Where thesis code is (defaults: the folder layout in the README):
    TESIS_CODE     path to Tesis/Code                     default: <this folder>/../Tesis/Code
    TESIS_PYTHON   Python of his environment              default: <TESIS_CODE>/.venv/Scripts/python.exe (Windows)
                                                                   <TESIS_CODE>/.venv/bin/python (macOS / Linux)
"""
import collections
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import curve_digitizer as cd

HERE = Path(__file__).resolve().parent
WORKER = HERE / "gui_worker.py"
ACCEPT, REVIEW, DROP = "accept", "review", "drop"


def code_dir():
    return Path(os.environ.get("TESIS_CODE") or HERE.parent / "ramses_thesis" / "Code").resolve()


def python_exe():
    if os.environ.get("TESIS_PYTHON"):
        return Path(os.environ["TESIS_PYTHON"])
    venv = code_dir() / ".venv"
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def problem():
    """Why the pipeline cannot run (a message for the user), or None if it looks ready."""
    c, py = code_dir(), python_exe()
    if not (c / "src" / "agent" / "tools.py").is_file():
        return (f"The researcher's code was not found at\n  {c}\n\nPut the ramses_thesis folder next to this program's "
                "folder, or set the TESIS_CODE environment variable to its Code folder.")
    if not py.is_file():
        return (f"The researcher's Python environment was not found at\n  {py}\n\nCreate it (see the README: "
                "python -m venv .venv, then pip install -r requirements.txt and torch), or set TESIS_PYTHON.")
    if not WORKER.is_file():
        return f"gui_worker.py is missing from {HERE}."
    return None


def _tail(text, n=25):
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    return "\n".join(lines[-n:])


def _call(*args):
    """Run gui_worker.py in his environment; returns its JSON result. Raises RuntimeError if it crashed."""
    msg = problem()
    if msg:
        raise RuntimeError(msg)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "result.json"
        cmd = [str(python_exe()), str(WORKER), "--code", str(code_dir()), *map(str, args), "--out", str(out)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        print(f"[researcher's pipeline] {' '.join(map(str, args))}", file=sys.stderr, flush=True)
        proc = subprocess.Popen(cmd, cwd=str(code_dir()), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log = collections.deque(maxlen=200)
        for line in proc.stderr:                              # his progress, shown live in the terminal
            print("  " + line, end="", file=sys.stderr, flush=True)
            log.append(line)
        proc.wait()
        print(f"[researcher's pipeline] finished (exit code {proc.returncode})", file=sys.stderr, flush=True)
        if not out.is_file():
            raise RuntimeError(f"The researcher's pipeline stopped without a result (exit code {proc.returncode}).\n\n"
                               + _tail("".join(log)))
        with open(out, encoding="utf-8") as f:
            res = json.load(f)
    if not res.get("ok"):
        raise RuntimeError(f"The researcher's pipeline failed: {res.get('error')}\n\n{_tail(res.get('traceback'), 12)}")
    return res


# --------------------------------------------------------------------------- figure finding (his Step 1)
def find_figures(pdf_path):
    """His figure finder on a PDF: [{figure, page (1-based), class, confidence, box_pt}] (box in PDF points)."""
    return _call("figures", "--pdf", Path(pdf_path))["figures"]


def match_figure(figures, page_index, box_px):
    """His figure (name) that best covers a box on a page (GUI pixels at RENDER_DPI), or None.
    `figures` as returned by find_figures."""
    x0, y0, x1, y1 = (v / cd.K for v in box_px)                  # GUI pixels -> PDF points
    best, best_score = None, 0.0
    for f in figures:
        if f["page"] != page_index + 1:
            continue
        a0, b0, a1, b1 = f["box_pt"]
        iw, ih = max(0.0, min(x1, a1) - max(x0, a0)), max(0.0, min(y1, b1) - max(y0, b0))
        inter = iw * ih
        small = min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0))
        score = inter / small if small > 0 else 0.0
        if score > best_score:
            best, best_score = f["figure"], score
    return best if best_score >= 0.5 else None


def page_figure(figures, page_index):
    """The figure to digitize when a whole page is shown: the largest curve figure of the page (any figure if
    none is classed as curves), or None."""
    on_page = [f for f in figures if f["page"] == page_index + 1]
    pool = [f for f in on_page if f.get("class") == "curves"] or on_page
    area = lambda f: (f["box_pt"][2] - f["box_pt"][0]) * (f["box_pt"][3] - f["box_pt"][1])
    return max(pool, key=area)["figure"] if pool else None


# --------------------------------------------------------------------------- curve extraction (his Step 3 + agents)
def digitize_pdf_figure(pdf_path, figure, label, offset=(0.0, 0.0)):
    """His agents on one of his figures of a PDF -> [Digitization, one per panel with curves].
    offset: top-left of the GUI view on the page (GUI pixels), when a figure crop is shown."""
    res = _call("extract", "--pdf", Path(pdf_path), "--figure", figure)
    return to_digitizations(res, cd.K, offset, Path(pdf_path).name, res.get("page") or 1, label)


def digitize_image(img, label, source, page=1):
    """His agents on a picture (PIL image: a PNG/JPG the user opened, or the figure / page shown in the GUI),
    without making a PDF -> [Digitization]. Pixel positions are the picture's own pixels."""
    side = max(img.width, img.height, 1)
    f = 1.0 if side >= 600 else min(3.0, 900.0 / side)
    big = img.convert("RGB")
    if f > 1.0:
        from PIL import Image
        big = big.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS)
    keep = code_dir() / "runs" / "gui"                # the last picture sent, kept for checking by hand
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "figure.png"
        big.save(p)
        try:
            keep.mkdir(parents=True, exist_ok=True)
            big.save(keep / "last_input.png")
            print(f"[researcher's pipeline] picture sent: {big.width} x {big.height} px (enlarged x{f:.2f}), "
                  f"copy in {keep / 'last_input.png'}", file=sys.stderr, flush=True)
        except OSError:
            pass
        res = _call("extract", "--image", p)
    return to_digitizations(res, 1.0 / f, (0.0, 0.0), source, page, label)


def to_digitizations(res, scale, offset, source, page, label):
    """Worker result -> GUI Digitizations. Axis ticks (value, pixel) and curves in data values become a figure
    description that curve_digitizer already reads (_figure_spec_to_dig): it sets the four calibration crosses
    and places every point through the axes, so the GUI converts pixels back to exactly his values."""
    dx, dy = offset
    used = [(pi, P) for pi, P in enumerate(res.get("panels", []), 1)
            if P and any(s["panel"] == pi and s["points"] for s in res["series"])]
    out, problems = [], []
    for pi, P in used:
        ser = [s for s in res["series"] if s["panel"] == pi and s["points"]]
        ax = lambda a, off: {**a, "points": [{"value": p["value"], "pixel": p["pixel"] * scale - off}
                                             for p in a["points"]]}
        spec = {"schema": 2, "figure": res.get("figure"),
                "panels": [{"title": P.get("title") or "", "x": ax(P["x"], dx), "y": ax(P["y"], dy)}],
                "series": [{"name": s["name"], "panel": 1, "points": s["points"]} for s in ser]}
        try:
            d = cd._figure_spec_to_dig(spec, 1)
        except ValueError as e:
            problems.append(f"panel {pi}: {e}")
            continue
        d.source, d.page = source, page
        d.label = label + (f" panel {pi}" if len(used) > 1 else "")
        counts = {k: sum(s.get("status") == k for s in ser) for k in (ACCEPT, REVIEW, DROP)}
        status = ", ".join(f"{g.name}: {s.get('status') or '?'}"
                           + (f" ({s['confidence']:.2f})" if isinstance(s.get("confidence"), (int, float)) else "")
                           for g, s in zip(d.groups, ser))
        reasons = "; ".join(res.get("review_reasons") or [])
        d.notes = (f"Auto-digitized by the thesis pipeline (method {res.get('tier')}, figure "
                   f"{res.get('figure')}). Curve status from his checker: {status}."
                   + (f" Checker notes: {reasons}." if reasons else "") + " Check the overlay.")
        d.agent_summary = (f"Thesis pipeline checker: {counts[ACCEPT]} accept, {counts[REVIEW]} review, "
                           f"{counts[DROP]} drop (method {res.get('tier')}).")
        d.agent_panel = P.get("title") or f"panel {pi}"
        out.append(d)
    if not out:
        why = "; ".join(problems + list(res.get("review_reasons") or [])) or "no series"
        raise ValueError(f"The pipeline found no curves to show ({why}).\n\nDigitize this figure by "
                         "clicking, or choose a single figure in the Figure list and try again.")
    return out
