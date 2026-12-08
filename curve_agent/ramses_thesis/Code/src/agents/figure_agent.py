"""FigureAgent: gets data out of the figure (Step 3 tiers), and redoes it when asked."""
import os

from PIL import Image

from src.agents.base import Agent
from src.common import paths

_OCR = None


def _ocr():
    global _OCR
    if _OCR is None:
        from src.step2_context.ocr import OcrEngine
        _OCR = OcrEngine()
    return _OCR


def ensure_step2(pid, stem):
    """Step 2 output for one figure (OCR axes), created on demand for Tier C."""
    out = os.path.join(paths.step2_dir(pid), f"{stem}.json")
    if os.path.exists(out):
        return paths.load_json(out)
    from src.step2_context.analysis import analyze_figure
    fig = next((p for _, p in paths.find_figures(pid) if os.path.basename(p) == stem + ".png"), None)
    if fig is None:
        return None
    res = analyze_figure(Image.open(fig), _ocr(), name=f"{pid}/{stem}")
    paths.save_json(out, res)
    return res


class FigureAgent(Agent):
    name = "figure"

    def _finish(self, res, img):
        from src.step3_extraction.series import secondary_axis_warnings
        from src.step3_extraction.verify import verify
        res["warnings"] = list(res.get("warnings", [])) + [w for w in secondary_axis_warnings(res) if w not in res.get("warnings", [])]
        if "verification" not in res:
            verify(res, img)
        return res

    def handle(self, msg, board):
        pid, stem = board.paper_id, board.figure
        if msg.kind == "extract":
            cached = paths.load_json(os.path.join(paths.step3_dir(pid), f"{stem}.json"))
            if cached and not msg.content.get("fresh"):
                board.state["result"] = cached
                return [self.say("context", "extracted", f"used saved Step 3 result (tier {cached['tier']})",
                                 tier=cached["tier"], n_series=len(cached["series"]), round=0)]
            from src.step3_extraction.run_step3 import default_tiers, run_figure
            ensure_step2(pid, stem)
            res, img, tried = run_figure(pid, stem, msg.content.get("tiers") or default_tiers())
            if res is None:
                board.state["result"] = None
                return [self.say("orchestrator", "no_data", "no tier produced data: " + "; ".join(tried),
                                 reason="; ".join(tried))]
            res["routing"] = tried
            board.state["result"] = self._finish(res, img)
            return [self.say("context", "extracted", f"extracted with tier {res['tier']}, {len(res['series'])} series",
                             tier=res["tier"], n_series=len(res["series"]), round=0)]

        if msg.kind in ("retry_raster", "alternative"):
            from src.step3_extraction.raster import extract_raster
            if ensure_step2(pid, stem) is None:
                return [self.say("checker", "alternative_result" if msg.kind == "alternative" else "extracted_retry",
                                 "no Step 2 axes for this figure; cannot trace", result=None)]
            tol = msg.content.get("tol_scale", 1.0)
            res, img, why = extract_raster(pid, stem, tol_scale=tol)
            if res is not None:
                self._finish(res, img)
            kind = "alternative_result" if msg.kind == "alternative" else "extracted_retry"
            n = len(res["series"]) if res else 0
            return [self.say("checker", kind, f"traced the image (colour tolerance x{tol}): {n} series",
                             result=res, tol_scale=tol, n_series=n)]
        return []
