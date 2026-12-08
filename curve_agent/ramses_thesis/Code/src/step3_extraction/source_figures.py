"""Tier B: use the paper's LaTeX-source figure file for a Step 1 figure.

Matching: read the caption printed under (or over) the figure on the PDF page, take its number
("Figure 3", "Fig. 3"), pick that figure environment from data/source/<id>/figures_index.json, and
confirm with caption word overlap (falls back to the best-overlapping caption if numbers disagree).

Vector source files (.pdf) go through Tier A on the whole file. Raster source files are returned
for Tier C as a higher-resolution input. EPS files need Ghostscript, which is not used, so they are
reported and skipped.
"""
import os
import re

import pymupdf

from src.common import paths

PT_PER_PX = 72.0 / 200.0
CAPTION_RE = re.compile(r"^\s*(fig\.?|figure)\s*(\d+)", re.I)
MIN_OVERLAP = 0.5


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def page_caption(pid, rec):
    """(number, caption text) of the caption nearest to the figure on its page, or (None, '')."""
    page = pymupdf.open(paths.pdf_path(pid))[rec["page"] - 1]
    box = pymupdf.Rect([v * PT_PER_PX for v in rec["box_px"]])
    best, best_d = (None, ""), None
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text = b[:5]
        m = CAPTION_RE.match(text)
        if not m or x1 < box.x0 - 20 or x0 > box.x1 + 20:
            continue
        d = y0 - box.y1 if y0 >= box.y1 - 5 else box.y0 - y1       # below (usual) or above
        if -5 <= d <= 200 and (best_d is None or d < best_d):
            best, best_d = (int(m.group(2)), " ".join(text.split())), d
    return best


def match_environment(pid, rec):
    """The figure environment for this Step 1 figure, or (None, reason)."""
    idx = paths.load_json(os.path.join(paths.source_dir(pid), "figures_index.json"), default=None)
    if not idx:
        return None, "no LaTeX source for this paper"
    number, caption = page_caption(pid, rec)
    if number is None:
        return None, "caption not found on the page"
    cw = _words(caption)

    def overlap(env):
        # overlap coefficient: the page caption block is often only the first line of the caption,
        # so compare against the shorter of the two word sets, not their union
        ew = _words(env["caption"])
        if not cw or not ew:
            return 0.0
        return len(cw & ew) / min(len(cw), len(ew))

    # The printed figure number is the strongest evidence; captions are only a check. (Math-heavy
    # captions lose most words when LaTeX is stripped, and neighbouring figures often share wording,
    # e.g. "Evolution of β" vs "Evolution of β'_1(x)".) Take another environment only when the
    # numbered one clearly disagrees and the other clearly agrees.
    by_num = next((e for e in idx if e["number"] == number), None)
    best = max(idx, key=overlap)
    if by_num is not None and (overlap(by_num) >= MIN_OVERLAP or overlap(best) - overlap(by_num) < 0.3):
        return by_num, "matched by number" + (" and caption" if overlap(by_num) >= MIN_OVERLAP else " (caption check weak)")
    if overlap(best) >= MIN_OVERLAP:
        return best, "matched by caption text (numbering differs)"
    return None, f"caption of Figure {number} not found in the source"


def _pick_include(env, rec):
    """With several files in one figure environment, the one whose aspect ratio is closest to the
    Step 1 crop's (a crop of one sub-figure looks like that sub-figure's file)."""
    files = [i["file"] for i in env["includes"] if i["file"]]
    if len(files) <= 1:
        return files
    w = rec["box_px"][2] - rec["box_px"][0]
    h = rec["box_px"][3] - rec["box_px"][1]
    target = w / max(h, 1)

    def aspect(f):
        p = os.path.join(paths.source_dir(rec["_pid"]), f)
        try:
            if f.lower().endswith(".pdf"):
                r = pymupdf.open(p)[0].rect
                return r.width / max(r.height, 1)
            from PIL import Image
            with Image.open(p) as im:
                return im.width / max(im.height, 1)
        except Exception:
            return None
    scored = [(abs((aspect(f) or 1e9) - target), f) for f in files]
    return [f for _, f in sorted(scored)]


def source_file(pid, stem, rec):
    """(file path, kind 'vector'|'raster'|'eps', reason) for the best source file, or (None, None, reason)."""
    if rec is None:
        return None, None, "figure not in figures.json"
    env, why = match_environment(pid, rec)
    if env is None:
        return None, None, why
    rec = {**rec, "_pid": pid}
    for f in _pick_include(env, rec):
        p = os.path.join(paths.source_dir(pid), f)
        ext = os.path.splitext(f)[1].lower()
        if ext == ".pdf":
            return p, "vector", why
        if ext in (".png", ".jpg", ".jpeg"):
            return p, "raster", why
        if ext in (".eps", ".ps"):
            return p, "eps", why + "; source figure is EPS (needs Ghostscript, skipped)"
    return None, None, why + "; no usable file in the environment"


def try_source(pid, stem, rec):
    """Tier B entry point: (result, image, reason)."""
    from src.step3_extraction.vector import extract_vector
    path, kind, why = source_file(pid, stem, rec)
    if kind != "vector":
        return None, None, why if path is None else f"source figure is {kind}"
    res, img = extract_vector(path, 1, None, name=f"{pid}/{stem}")
    if res is None:
        return None, None, "source PDF figure is not vector (embedded image)"
    res["tier"] = "B_source_vector"
    res["source"]["latex_match"] = why
    return res, img, why
