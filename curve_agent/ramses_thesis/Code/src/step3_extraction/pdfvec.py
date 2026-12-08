"""Read a figure's vector layer from a PDF: exact text tokens and drawing paths, no OCR.

Coordinates: PDF points are converted to *figure pixels* at DPI (default 200, the same as Step 1's
page renders), with (0, 0) at the top-left of the clip. So pixel positions here line up with the
Step 1 crop PNG of the same figure.
"""
import math
import re

import pymupdf

from src.step2_context.ocr import TextItem

DPI = 200
VECTOR_MIN_POINTS = 50     # a clip with fewer path points is not a vector plot (probe on the corpus)


class Frame:
    """Maps PDF points inside `clip` to figure pixels."""

    def __init__(self, clip, dpi=DPI):
        self.clip = pymupdf.Rect(clip)
        self.s = dpi / 72.0

    def pt(self, x, y):
        return ((x - self.clip.x0) * self.s, (y - self.clip.y0) * self.s)

    def box(self, r):
        x0, y0 = self.pt(r[0], r[1])
        x1, y1 = self.pt(r[2], r[3])
        return [x0, y0, x1, y1]

    @property
    def size(self):
        return (round(self.clip.width * self.s), round(self.clip.height * self.s))


def render(page, frame):
    """The clip as an RGB PIL image in figure pixels."""
    from PIL import Image
    pix = page.get_pixmap(dpi=round(frame.s * 72), clip=frame.clip, alpha=False)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def count_path_points(page, clip):
    clip = pymupdf.Rect(clip)
    n = 0
    for d in page.get_drawings():
        for item in d["items"]:
            n += sum(1 for p in item[1:] if isinstance(p, pymupdf.Point) and clip.contains(p))
    return n


def is_vector(page, clip):
    return count_path_points(page, clip) >= VECTOR_MIN_POINTS


_EXPONENT = re.compile(r"[-+−–]?\d{1,3}")


def _is_numeric(text):
    from src.step2_context.ticks import parse_number
    return parse_number(text) is not None


def _runs(raw):
    """Character runs: maximal sequences of non-space chars with the same size and baseline, per line."""
    runs = []
    for block in raw["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            horizontal = abs(line.get("dir", (1, 0))[1]) < 0.1
            cur = None
            for span in line["spans"]:
                size = span["size"]
                for ch in span["chars"]:
                    if ch["c"].isspace():
                        if cur:
                            cur["space_after"] = True
                        cur = None
                        continue
                    base = ch["origin"][1] if horizontal else ch["origin"][0]
                    if cur is not None and (abs(size - cur["size"]) > 0.15 * cur["size"]
                                            or abs(base - cur["base"]) > 0.2 * cur["size"]):
                        cur = None
                    if cur is None:
                        cur = {"text": "", "bbox": list(ch["bbox"]), "size": size, "base": base,
                               "line": id(line), "horizontal": horizontal, "space_after": False}
                        runs.append(cur)
                    cur["text"] += ch["c"]
                    b = cur["bbox"]
                    cur["bbox"] = [min(b[0], ch["bbox"][0]), min(b[1], ch["bbox"][1]),
                                   max(b[2], ch["bbox"][2]), max(b[3], ch["bbox"][3])]
    return runs


def _attach_exponents(runs):
    """A small raised numeric run right after a base run is its exponent: "10" + "-3" -> "10^-3".
    Searched spatially, because PDF producers often store the exponent in a separate text line
    (in the corpus it was even glued to the *next* tick's "10")."""
    for r in runs:
        if not r["horizontal"] or not _EXPONENT.fullmatch(r["text"].replace("−", "-")):
            continue
        best, best_gap = None, None
        for b in runs:
            if b is r or b.get("consumed") or not b["horizontal"] or b["size"] < 1.25 * r["size"]:
                continue
            gap = r["bbox"][0] - b["bbox"][2]
            raised = r["base"] < b["base"] - 0.2 * b["size"] and r["bbox"][3] > b["bbox"][1]
            if raised and -0.3 * b["size"] <= gap <= 0.5 * b["size"] and (best_gap is None or abs(gap) < best_gap):
                best, best_gap = b, abs(gap)
        if best is not None:
            best["text"] += "^" + r["text"]
            bb = best["bbox"]
            best["bbox"] = [min(bb[0], r["bbox"][0]), min(bb[1], r["bbox"][1]),
                            max(bb[2], r["bbox"][2]), max(bb[3], r["bbox"][3])]
            r["consumed"] = True


def text_items(page, frame):
    """Exact text inside the clip as TextItems in figure pixels, no OCR.

    - Exponents are rebuilt (see _attach_exponents), so log tick labels parse exactly.
    - Runs on the same line are joined into phrases ("log current (mA)", "10 min"), except between
      two numbers, which stay separate tick labels. Sub/superscripts inside words (V_rms) are joined
      inline."""
    runs = _runs(page.get_text("rawdict", clip=frame.clip))
    _attach_exponents(runs)
    runs = [r for r in runs if not r.get("consumed")]

    phrases = []
    for r in runs:
        prev = phrases[-1] if phrases else None
        if prev is not None and prev["line"] == r["line"] and prev["horizontal"] == r["horizontal"]:
            if r["horizontal"]:
                gap = r["bbox"][0] - prev["bbox"][2]
            else:
                # vertical text may read upwards or downwards: the gap is whichever side separates them
                gap = max(r["bbox"][1] - prev["bbox"][3], prev["bbox"][1] - r["bbox"][3])
            both_numbers = _is_numeric(prev["last"]) and _is_numeric(r["text"])
            if not both_numbers and gap < 1.5 * max(prev["size"], r["size"]):
                prev["text"] += (" " if prev["space_after"] else "") + r["text"]
                pb = prev["bbox"]
                prev["bbox"] = [min(pb[0], r["bbox"][0]), min(pb[1], r["bbox"][1]),
                                max(pb[2], r["bbox"][2]), max(pb[3], r["bbox"][3])]
                prev["space_after"] = r["space_after"]
                prev["last"] = r["text"]
                continue
        phrases.append({**r, "last": r["text"]})

    items = []
    for p in phrases:
        text = p["text"].replace("−", "-").strip()
        if not text:
            continue
        box = frame.box(p["bbox"])
        # Some producers draw the same text several times at one spot (fake bold, PSfrag copies);
        # duplicate tick labels would break the "values change monotonically along an axis" rule.
        if any(o.text == text and all(abs(a - b) <= 1.5 for a, b in zip(o.box, box)) for o in items):
            continue
        items.append(TextItem(text=text, box=box, conf=1.0))
    return items


def _bezier(p0, p1, p2, p3, n=6):
    pts = []
    for k in range(1, n + 1):
        t = k / n
        u = 1 - t
        pts.append(pymupdf.Point(
            u**3 * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t**3 * p3.x,
            u**3 * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t**3 * p3.y))
    return pts


def drawings(page, frame):
    """Every drawing path in the clip, as dicts with style and subpaths in figure pixels.

    Style keys: stroke color, fill color, width, dash pattern. A path is split into subpaths where
    consecutive items are not connected. Curves are sampled so the polyline follows the curve."""
    out = []
    clip = frame.clip
    for d in page.get_drawings():
        rect = d.get("rect")
        if rect is None:
            continue
        # Pad before testing: a perfectly horizontal/vertical line has a zero-area rect, which
        # PyMuPDF treats as empty (never intersecting) — that silently dropped every axis line,
        # tick mark and gridline.
        r = pymupdf.Rect(rect)
        if not pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5).intersects(clip):
            continue
        subpaths, cur, last = [], [], None
        closed_rect = False
        segs = []           # straight segments in points, for tick-mark / gridline detection
        for item in d["items"]:
            kind = item[0]
            if kind == "l":
                a, b = item[1], item[2]
                seq = [a, b]
                segs.append((a, b))
            elif kind == "c":
                seq = [item[1]] + _bezier(item[1], item[2], item[3], item[4])
            elif kind == "re":
                r = pymupdf.Rect(item[1])
                seq = [r.tl, r.tr, r.br, r.bl, r.tl]
                segs += [(r.tl, r.tr), (r.tr, r.br), (r.br, r.bl), (r.bl, r.tl)]
                closed_rect = True
            elif kind == "qu":
                q = item[1]
                seq = [q.ul, q.ur, q.lr, q.ll, q.ul]
            else:
                continue
            if last is None or abs(seq[0].x - last.x) > 0.01 or abs(seq[0].y - last.y) > 0.01:
                if len(cur) > 1:
                    subpaths.append(cur)
                cur = [seq[0]]
            cur += seq[1:]
            last = seq[-1]
        if len(cur) > 1:
            subpaths.append(cur)
        if not subpaths:
            continue

        def rnd(c):
            return None if c is None else tuple(round(v, 3) for v in c)

        out.append({
            "stroke": rnd(d.get("color")),
            "fill": rnd(d.get("fill")),
            "width": round(d.get("width") or 0.0, 2),
            "dashes": (d.get("dashes") or "").strip(),
            "type": d.get("type"),
            "is_rect": closed_rect,
            "bbox": frame.box(pymupdf.Rect(rect)),
            "paths": [[frame.pt(p.x, p.y) for p in sp] for sp in subpaths],
            "segments": [(frame.pt(a.x, a.y), frame.pt(b.x, b.y)) for a, b in segs],
        })
    return out


def style_key(d):
    return (d["stroke"], d["fill"], d["width"], d["dashes"])


def rgb255(c):
    return None if c is None else [int(round(v * 255)) for v in c[:3]]


def path_length(pts):
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
