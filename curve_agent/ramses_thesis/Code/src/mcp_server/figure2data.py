"""figure2data: the pipeline as an MCP server (Paper2Agent's output format, applied to figures).

Exposes each stage as a tool an agent (Claude Code, or any MCP client) can call:
  list_papers()                           papers and their figure counts
  extract_figures(pdf_path)               Step 1 on a PDF: crop + classify figures
  list_figures(paper_id)                  figures of a paper with class and page
  read_axes(paper_id, figure)             Step 2: axes, units, ticks, calibration, legend
  extract_series(paper_id, figure)        Step 3: data series via the most exact tier (+ CSV path)
  verify(paper_id, figure)                self-check result and overlay image path

Run (from Code/):   python -m src.mcp_server.figure2data
Connect to Claude Code: see TODO.md ("Optional: connect the MCP server").
Heavy models (surya, CLIP) load on first use of a tool that needs them.
"""
import os
import shutil
import sys

if __package__ in (None, ""):
    # started by file path (as MCP clients do, from any working folder): make `src` importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.common import paths


def _summary_series(res):
    out = []
    for s in res.get("series", []):
        xs = [x for p in s["paths"] for x, _ in p]
        ys = [y for p in s["paths"] for _, y in p]
        out.append({"id": s["id"], "panel": s["panel"], "name": s.get("name"), "kind": s["kind"],
                    "n_points": s["n_points"],
                    "x_range": [min(xs), max(xs)] if xs else None, "y_range": [min(ys), max(ys)] if ys else None})
    return out


def _axes(panel):
    out = {}
    for ax in ("x", "y"):
        a = panel.get(ax)
        out[ax] = None if not a else {
            "label": a.get("label"), "unit": a.get("unit"), "scale": a["scale"], "step": a.get("step"),
            "ticks": [t["value"] for t in a["tick_labels"] if t.get("kept", True)],
            "calibration_r2": a["calibration"]["r2"],
        }
    return out


def list_papers() -> dict:
    """Papers in the corpus with how many figures Step 1 extracted per class."""
    out = []
    for pid in paths.paper_ids():
        counts = {}
        for cls, _ in paths.find_figures(pid):
            counts[cls] = counts.get(cls, 0) + 1
        out.append({"paper_id": pid, "figures": counts})
    return {"papers": out}


def extract_figures(pdf_path: str) -> dict:
    """Run Step 1 (figure detection, cropping, classification) on a PDF file. The PDF is copied into
    data/pdfs/ and its file name (without .pdf) becomes the paper id."""
    from src.step1_extraction.classify_figures import classify_paper, load_clip
    from src.step1_extraction.extract_figures import extract_and_crop_figures, load_layout_models
    pid = os.path.splitext(os.path.basename(pdf_path))[0]
    dest = paths.pdf_path(pid)
    if os.path.abspath(pdf_path) != os.path.abspath(dest):
        os.makedirs(paths.PDFS, exist_ok=True)
        shutil.copyfile(pdf_path, dest)
    records = extract_and_crop_figures(pid, load_layout_models())
    classify_paper(pid, *load_clip())
    return list_figures(pid) | {"extracted": len(records)}


def list_figures(paper_id: str) -> dict:
    """Figures of one paper: file, page, class and class confidence."""
    recs = paths.load_json(os.path.join(paths.figures_dir(paper_id), "figures.json"), default=[])
    return {"paper_id": paper_id, "figures": [
        {"figure": r["file"][:-4], "page": r["page"], "class": r.get("class"),
         "class_confidence": r.get("class_confidence")} for r in recs]}


def read_axes(paper_id: str, figure: str) -> dict:
    """Step 2 for one figure: axis labels, units, tick values and spacing, calibration quality,
    legend entries, warnings. Uses the exact PDF text when Step 3 already read the vector layer."""
    s3 = paths.load_json(os.path.join(paths.step3_dir(paper_id), f"{figure}.json"))
    res = s3 or paths.load_json(os.path.join(paths.step2_dir(paper_id), f"{figure}.json"))
    if res is None:
        from PIL import Image

        from src.step2_context.analysis import analyze_figure
        from src.step2_context.ocr import OcrEngine
        fig = next((p for _, p in paths.find_figures(paper_id) if os.path.basename(p) == figure + ".png"), None)
        if fig is None:
            return {"error": f"figure {paper_id}/{figure} not found"}
        res = analyze_figure(Image.open(fig), OcrEngine(), name=f"{paper_id}/{figure}")
    return {"figure": f"{paper_id}/{figure}", "source": res.get("tier", "step2_ocr"),
            "panels": [_axes(p) | {"title": p.get("title")} for p in res["panels"]],
            "legend": [e["text"] for e in res.get("legend", {}).get("entries", [])],
            "confidence": res.get("confidence"), "warnings": res.get("warnings", [])}


def extract_series(paper_id: str, figure: str) -> dict:
    """Step 3 for one figure: data series in data units, via the most exact tier available
    (A vector layer, B LaTeX source, C raster tracing). Returns a summary; the full data is in
    the returned csv_path."""
    from src.step3_extraction.run_step3 import run_figure
    from src.step3_extraction.series import secondary_axis_warnings, write_outputs
    from src.step3_extraction.verify import overlay, verify as run_verify
    res, img, tried = run_figure(paper_id, figure, "ABC")
    if res is None:
        return {"figure": f"{paper_id}/{figure}", "error": "no tier succeeded", "tried": tried}
    res["routing"] = tried
    res["warnings"] += secondary_axis_warnings(res)
    run_verify(res, img)
    out_dir = paths.step3_dir(paper_id)
    write_outputs(out_dir, figure, res)
    overlay(res, img).save(os.path.join(out_dir, f"{figure}_replot.png"))
    return {"figure": f"{paper_id}/{figure}", "tier": res["tier"],
            "panels": [_axes(p) for p in res["panels"]], "series": _summary_series(res),
            "needs_review": res["verification"]["needs_review"], "warnings": res["warnings"],
            "csv_path": os.path.join(out_dir, f"{figure}.csv")}


def verify(paper_id: str, figure: str) -> dict:
    """Self-check of a figure's extracted series (ink support, trace jumps) and the path of the
    overlay image a human can inspect."""
    res = paths.load_json(os.path.join(paths.step3_dir(paper_id), f"{figure}.json"))
    if res is None:
        return {"error": "no Step 3 result yet: call extract_series first"}
    return {"figure": f"{paper_id}/{figure}", "tier": res["tier"], "verification": res.get("verification"),
            "overlay_png": os.path.join(paths.step3_dir(paper_id), f"{figure}_replot.png"),
            "warnings": res.get("warnings", [])}


TOOLS = [list_papers, extract_figures, list_figures, read_axes, extract_series, verify]


def build_server():
    # mcp 2.x renamed FastMCP to MCPServer; mcp 1.x still has FastMCP
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer
    server = MCPServer("figure2data", instructions=(
        "Extract calibrated data from figures in scientific PDFs. Typical flow: list_papers or "
        "extract_figures(pdf) -> list_figures -> extract_series(paper, figure) -> verify. "
        "Series from tier A_vector are exact; C_raster series are traced and may need review."))
    for fn in TOOLS:
        server.add_tool(fn)
    return server


if __name__ == "__main__":
    build_server().run()
