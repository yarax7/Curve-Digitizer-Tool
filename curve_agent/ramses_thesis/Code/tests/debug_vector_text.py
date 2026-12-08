"""Debug helper: raw PDF text spans and short axis-aligned segments of one figure.

python -m tests.debug_vector_text 0709.0266/fig_p6_1
"""
import os
import sys

import pymupdf

from src.common import paths
from src.step3_extraction import pdfvec

SCALE = 72.0 / 200.0

fig = sys.argv[1]
pid, stem = fig.split("/")
recs = {r["file"]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"))}
r = recs[stem + ".png"]
doc = pymupdf.open(paths.pdf_path(pid))
page = doc[r["page"] - 1]
clip = pymupdf.Rect([v * SCALE for v in r["box_px"]])
raw = page.get_text("rawdict", clip=clip)
n = 0
for b in raw["blocks"]:
    if b.get("type") != 0:
        continue
    for line in b["lines"]:
        spans = [(''.join(c["c"] for c in s["chars"]), round(s["size"], 1), round(s["origin"][1], 1), s["font"])
                 for s in line["spans"]]
        print("LINE dir=", tuple(round(v, 2) for v in line["dir"]), spans)
        n += 1
        if n > 40:
            break
frame = pdfvec.Frame(clip)
draws = pdfvec.drawings(page, frame)
segs = [s for d in draws for s in d["segments"]]
short_v = [s for s in segs if abs(s[0][0] - s[1][0]) < 0.3 and abs(s[0][1] - s[1][1]) < 45]
print("\nsegments total", len(segs), " short vertical", len(short_v))
print("sample short vertical:", [(round(a[0]), round(a[1]), round(b[1])) for a, b in short_v[:12]])
kinds = {}
for d in draws:
    k = (d["type"], d["is_rect"], len(d["paths"]))
    kinds[k] = kinds.get(k, 0) + 1
print("drawing kinds (type, is_rect, n_subpaths):", sorted(kinds.items(), key=lambda t: -t[1])[:10])
items = pdfvec.text_items(page, frame)
print("\ntext items:", [(t.text, round(t.cx), round(t.cy)) for t in items][:40])
