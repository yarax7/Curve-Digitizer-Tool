"""Figure captions: the text that names the material, the conditions and what each panel shows.

Preference: the LaTeX caption when the paper's source matches this figure (complete, exact), else
the caption printed on the PDF page under or over the figure (the first text block that starts with
"Fig." / "Figure", plus the blocks that continue it).
"""
import os

import pymupdf

from src.common import paths
from src.step3_extraction.source_figures import CAPTION_RE, PT_PER_PX, match_environment


def page_caption_full(pid, rec, max_gap=200):
    """(number, text) of the caption nearest to the figure on its page, joined across blocks."""
    page = pymupdf.open(paths.pdf_path(pid))[rec["page"] - 1]
    box = pymupdf.Rect([v * PT_PER_PX for v in rec["box_px"]])
    blocks = sorted(page.get_text("blocks"), key=lambda b: (b[1], b[0]))
    best, best_d = None, None
    for i, b in enumerate(blocks):
        x0, y0, x1, y1, text = b[:5]
        m = CAPTION_RE.match(text)
        if not m or x1 < box.x0 - 20 or x0 > box.x1 + 20:
            continue
        d = y0 - box.y1 if y0 >= box.y1 - 5 else box.y0 - y1
        if -5 <= d <= max_gap and (best_d is None or d < best_d):
            best, best_d = i, d
    if best is None:
        return None, ""
    num = int(CAPTION_RE.match(blocks[best][4]).group(2))
    parts, last = [blocks[best][4]], blocks[best]
    for b in blocks[best + 1:]:
        # continuation: right below, overlapping horizontally, not a new caption or heading
        if 0 <= b[1] - last[3] <= 6 and b[0] < last[2] and b[2] > last[0] and not CAPTION_RE.match(b[4]):
            parts.append(b[4])
            last = b
        else:
            break
    return num, " ".join(" ".join(parts).split())


def figure_caption(pid, rec):
    """{'number', 'text', 'source'} for a Step 1 figure record (page + box)."""
    num, text = page_caption_full(pid, rec)
    out = {"number": num, "text": text, "source": "page" if text else None}
    if os.path.exists(os.path.join(paths.source_dir(pid), "figures_index.json")):
        try:
            env, why = match_environment(pid, rec)
        except Exception:
            env = None
        if env and env.get("caption"):
            out.update(text=env["caption"], source="latex", number=num or env["number"], latex_label=env.get("label"))
    return out
