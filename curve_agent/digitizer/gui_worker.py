#!/usr/bin/env python3
"""
gui_worker.py
-------------
Runs the thesis pipeline (Tesis/Code) for the curve digitizer GUI. It is started by agent_bridge.py with the
Python of the thesis own environment (Tesis/Code/.venv), so his packages never mix with the GUI's.
His repository is not changed: this file stays in the GUI folder and only imports his code.

    python gui_worker.py --code <Tesis/Code> figures --pdf paper.pdf               --out result.json
    python gui_worker.py --code <Tesis/Code> extract --pdf paper.pdf --figure fig_p3_1 --out result.json
    python gui_worker.py --code <Tesis/Code> extract --image figure.png             --out result.json

figures   paper-intake + figure-finding skills: his layout model finds and classifies the figures.
extract   curve-extraction skill: his figure, context and checker agents read one figure.
          PDF: vector layer (exact) first, then the trained curve model, then colour tracing.
          Image: the same agents on the picture itself (trained curve model, then colour tracing; no PDF needed).

The result (JSON, written to --out) gives, per panel, axis ticks as (value, pixel) pairs and every curve in data
values; agent_bridge.py turns that into the GUI's calibration and pixel points. Pixels are PDF points on the page
("coords": "pdf_points") for PDFs, and pixels of the given picture ("coords": "image_px") for images.
"""
import argparse
import contextlib
import hashlib
import json
import os
import sys
import traceback

RUN = os.path.join("runs", "gui")       # his run folder for GUI work (relative to Tesis/Code)
PT_PER_PX = 72.0 / 200.0                # his Step 1 crops are 200-dpi renders of the page
FIGURE_STEM = "fig_p1_1"                # name of a staged picture in his folder layout


def _sha(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- inputs in his folder layout
def add_pdf(pdf):
    """Copy the PDF into his corpus under an id that includes its content hash (two files with the same name
    never share cached results)."""
    from src.app import runner
    stem = os.path.splitext(os.path.basename(pdf))[0]
    pid = runner.add_pdf(pdf, f"{runner.safe_id(stem)[:40]}_{_sha(pdf)[:8]}")
    os.makedirs(os.path.join(RUN, "papers"), exist_ok=True)
    return pid


def stage_image(path):
    """Put a picture where his agents look for figure crops (data/figures/<id>/curves/fig_p1_1.png) with a
    figures.json entry, as if his figure finder had cropped it. No PDF is made."""
    from PIL import Image
    from src.common import paths
    pid = "img_" + _sha(path)[:12]
    clear_saved(pid, FIGURE_STEM)
    d = os.path.join(paths.figures_dir(pid), "curves")
    os.makedirs(d, exist_ok=True)
    im = Image.open(path).convert("RGB")
    im.save(os.path.join(d, FIGURE_STEM + ".png"))
    box = [0, 0, im.width, im.height]
    paths.save_json(os.path.join(paths.figures_dir(pid), "figures.json"),
                    [{"file": FIGURE_STEM + ".png", "page": 1, "box_px": box, "raw_box_px": box, "dpi": 200,
                      "layout_label": "Figure", "class": "curves", "class_confidence": 1.0,
                      "class_scores": {"curves": 1.0}}])
    os.makedirs(os.path.join(RUN, "papers"), exist_ok=True)
    return pid


def clear_saved(pid, stem):
    """Forget his saved axis reading and extraction for one figure, so every click reads it fresh (a failed
    earlier try, or one made before a fix, is not reused)."""
    from src.common import paths
    for old in (os.path.join(paths.step2_dir(pid), stem + ".json"), os.path.join(paths.step3_dir(pid), stem + ".json")):
        if os.path.exists(old):
            os.remove(old)


def figure_records(pid):
    from src.common import paths
    return paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])


def patch_for(image_mode):
    """Two adjustments made from outside (his files stay as they are):
    - tier B (LaTeX source of arXiv papers) is skipped: its pixels are not on the page the GUI shows;
    - for pictures, the PDF steps are skipped: the vector tier (A) and the caption lookup, which both open the PDF."""
    from src.step3_extraction import run_step3
    original = run_step3.default_tiers

    def tiers():
        t = original().replace("B", "")
        return t.replace("A", "") if image_mode else t
    run_step3.default_tiers = tiers                  # FigureAgent imports it at call time, so it sees this

    # Fonts that print a space after the decimal point ("0. 05", common in Japanese/Chinese journals): his axis
    # reader splits OCR text at spaces, so "0. 05" became "0." and "05" (= 5) and the axis was rejected
    # ("x axis ticks not found"). Join such numbers as soon as the OCR has read them.
    import re
    from src.step2_context import ocr as ocr_mod
    gap = re.compile(r"(\d)\s*([.,])\s+(\d)")
    read = ocr_mod.OcrEngine.read

    def read_joined(self, img, rotate_cw=False):
        items = read(self, img, rotate_cw)
        for it in items:
            it.text = gap.sub(r"\1\2\3", it.text)
        return items
    ocr_mod.OcrEngine.read = read_joined
    if image_mode:
        from src.agents import context_agent
        context_agent.figure_caption = lambda pid, rec: {"number": None, "text": "", "source": None}


# --------------------------------------------------------------------------- his agents on one figure
def run_agents(pid, rec):
    """The same loop as src.agents.orchestrator.process_figure, kept here so the final extraction (with its axis
    calibration) is available, not only the record."""
    from src.agents import orchestrator as O
    from src.agents.base import Blackboard, Message
    agents = O.make_agents()
    board = Blackboard(pid, rec, None, False)
    queue = [Message("orchestrator", "figure", "extract", note="extract the data from this figure")]
    steps = 0
    while queue and steps < O.MAX_STEPS:
        msg = queue.pop(0)
        board.log.append(msg.summary())
        print(f"  [{msg.sender} -> {msg.to}] {msg.kind}: {msg.note}", file=sys.stderr)
        steps += 1
        if msg.to == "orchestrator":
            continue
        agent = agents.get(msg.to)
        if agent is not None:
            queue.extend(agent.handle(msg, board))
    if board.state.get("result_changed"):
        O._save_result(pid, board.figure, board.state["result"])
    record = board.state.get("record") or {
        "figure": board.figure, "page": rec["page"], "class": rec.get("class"), "tier": None, "caption": None,
        "conditions": [], "panels": [], "series": [], "needs_review": False,
        "review_reasons": [m["note"] for m in board.log if m["kind"] == "no_data"]}
    record["trace"] = board.log
    try:                                             # keep it in his run folder too (his review / dataset tools)
        from src.agent import tools as T
        r = T.load_record(RUN, pid)
        r["figures"] = sorted([f for f in r["figures"] if f["figure"] != record["figure"]] + [record],
                              key=lambda f: (f["page"], f["figure"]))
        T.save_record(RUN, r)
    except Exception as e:
        print(f"could not save the record in {RUN}: {e}", file=sys.stderr)
    return board.state.get("result"), record


def frame_origin(pid, rec, res):
    """PDF-point position of pixel (0, 0) of the extraction: his figure crop, or the 20% wider window the vector
    tier uses when the crop cut off tick labels (it says so in its warnings)."""
    box = [v * PT_PER_PX for v in rec["box_px"]]
    if res.get("tier") == "A_vector" and any("crop was too tight" in w for w in res.get("warnings", [])):
        import pymupdf
        from src.common import paths
        page = pymupdf.open(paths.pdf_path(pid))[rec["page"] - 1]
        clip, m = pymupdf.Rect(box), 0.2
        wide = pymupdf.Rect(clip.x0 - m * clip.width, clip.y0 - m * clip.height,
                            clip.x1 + m * clip.width, clip.y1 + m * clip.height) & page.rect
        return wide.x0, wide.y0
    return box[0], box[1]


def axis_out(axis, data_values, origin, scale, record_axis=None):
    """Axis as tick (value, pixel) pairs, from his calibration (pixel = a * f(value) + b), so the GUI converts
    pixels back to exactly his values."""
    from src.step3_extraction.series import to_pixel
    log = axis.get("scale") == "log"
    mult = axis.get("multiplier", 1.0) or 1.0
    vals = sorted({t["value"] * mult for t in axis.get("tick_labels", [])
                   if t.get("kept", True) and t.get("value") is not None})
    vals = [v for v in vals if v > 0 or not log]
    if len(vals) < 2:                                # too few ticks kept: use the range of the data
        dv = sorted({v for v in data_values if v > 0 or not log})
        vals = [dv[0], dv[-1]] if len(dv) >= 2 and dv[0] != dv[-1] else vals
    pts = []
    for v in vals:
        p = to_pixel(axis, v)
        if p is not None:
            pts.append({"value": v, "pixel": origin + p * scale})
    ra = record_axis or {}
    return {"label": ra.get("label") or axis.get("label") or "", "unit": ra.get("unit") or axis.get("unit") or "",
            "scale": "log" if log else "linear", "points": pts}


def build_output(pid, rec, res, record, image_mode):
    out = {"ok": True, "mode": "image" if image_mode else "pdf", "paper": pid, "figure": rec["file"][:-4],
           "page": rec["page"], "coords": "image_px" if image_mode else "pdf_points",
           "tier": (res or {}).get("tier"), "needs_review": record.get("needs_review"),
           "review_reasons": record.get("review_reasons", []), "panels": [], "series": []}
    if not res:
        return out
    ox, oy = (0.0, 0.0) if image_mode else frame_origin(pid, rec, res)
    scale = 1.0 if image_mode else PT_PER_PX
    rec_series = {s.get("series_id"): s for s in record.get("series", [])}
    rec_panels = record.get("panels", [])
    for pi, P in enumerate(res.get("panels", []), 1):
        ser = [s for s in res.get("series", []) if s.get("panel") == pi]
        if not (P.get("x") and P.get("y")) or not ser:
            out["panels"].append(None)
            continue
        pts = [pt for s in ser for path in s.get("paths", []) for pt in path]
        rp = rec_panels[pi - 1] if pi - 1 < len(rec_panels) else {}
        out["panels"].append({"title": P.get("title") or "",
                              "x": axis_out(P["x"], [p[0] for p in pts], ox, scale, rp.get("x")),
                              "y": axis_out(P["y"], [p[1] for p in pts], oy, scale, rp.get("y"))})
        for s in ser:
            rs = rec_series.get(s.get("id"), {})
            out["series"].append({"id": s.get("id"), "panel": pi, "kind": s.get("kind"),
                                  "name": rs.get("name") or s.get("name") or s.get("id"),
                                  "points": [pt for path in s.get("paths", []) for pt in path],
                                  "status": rs.get("status"), "confidence": rs.get("confidence"),
                                  "notes": rs.get("notes", [])})
    return out


# --------------------------------------------------------------------------- commands
def cmd_figures(a):
    from src.agent import tools as T
    pid = add_pdf(a.pdf)
    T.find_figures(RUN, pid, log=lambda s: print(s, file=sys.stderr))
    return {"ok": True, "paper": pid,
            "figures": [{"figure": r["file"][:-4], "page": r["page"], "class": r.get("class"),
                         "confidence": r.get("class_confidence"),
                         "box_pt": [v * PT_PER_PX for v in r["box_px"]]} for r in figure_records(pid)]}


def cmd_extract(a):
    image_mode = bool(a.image)
    patch_for(image_mode)
    if image_mode:
        pid, stem = stage_image(a.image), FIGURE_STEM
    else:
        from src.agent import tools as T
        pid, stem = add_pdf(a.pdf), a.figure
        T.find_figures(RUN, pid, log=lambda s: print(s, file=sys.stderr))   # no-op once the figures are known
        clear_saved(pid, stem)
    rec = next((r for r in figure_records(pid) if r["file"][:-4] == stem), None)
    if rec is None:
        raise ValueError(f"figure {stem} not found in {pid}")
    res, record = run_agents(pid, rec)
    report_axes(pid, stem)
    return build_output(pid, rec, res, record, image_mode)


def report_axes(pid, stem):
    """What his axis reader (Step 2) found, printed to the terminal (for checking a figure without curves)."""
    from src.common import paths
    s2 = paths.load_json(os.path.join(paths.step2_dir(pid), f"{stem}.json"), default=None)
    if not s2:
        print("  [axis reader] no Step 2 result saved", file=sys.stderr)
        return
    texts = [t.get("text") for t in ((s2.get("_ocr") or {}).get("main") or []) if isinstance(t, dict)]
    print(f"  [axis reader] picture {s2.get('size')}, OCR read {len(texts)} text items: {texts[:20]}", file=sys.stderr)
    for i, p in enumerate(s2.get("panels", []), 1):
        nx = len(p["x"]["tick_labels"]) if p.get("x") else 0
        ny = len(p["y"]["tick_labels"]) if p.get("y") else 0
        print(f"  [axis reader] panel {i}: x {nx} ticks, y {ny} ticks", file=sys.stderr)
    for w in s2.get("warnings", [])[:6]:
        print(f"  [axis reader] warning: {w}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code", required=True, help="the thesis Tesis/Code folder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figures")
    f.add_argument("--pdf", required=True)
    f.add_argument("--out", required=True)
    e = sub.add_parser("extract")
    src = e.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf")
    src.add_argument("--image")
    e.add_argument("--figure")
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for k in ("pdf", "image", "out"):                # paths are given relative to the GUI; we chdir below
        if getattr(a, k, None):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    if a.cmd == "extract" and a.pdf and not a.figure:
        ap.error("extract --pdf needs --figure")

    code = os.path.abspath(a.code)
    os.chdir(code)                                   # his code uses paths relative to Tesis/Code
    sys.path.insert(0, code)
    try:
        with contextlib.redirect_stdout(sys.stderr):  # his progress messages must not mix with the result
            out = cmd_figures(a) if a.cmd == "figures" else cmd_extract(a)
    except Exception as ex:
        out = {"ok": False, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, default=str)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
