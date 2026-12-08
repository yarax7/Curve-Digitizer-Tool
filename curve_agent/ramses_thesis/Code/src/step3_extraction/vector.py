"""Tier A: exact data from a vector figure (in the paper PDF or a LaTeX-source figure file).

Text comes from the PDF (no OCR), axes reuse Step 2's grouping and consensus calibration, tick
positions are refined from label centers to the actual tick marks / gridlines, and every drawn
path inside a plot area is grouped by style into series and mapped to data values.
"""
import math
import re

import pymupdf

from src.step2_context.analysis import analyze_figure
from src.step3_extraction import pdfvec
from src.step3_extraction.series import (SCHEMA_VERSION, extended_plot_rect, recalibrate, sig,
                                         to_value)

TICK_MAX_LEN = 45        # px: longest segment treated as a tick mark (≈16 pt at 200 DPI)
TICK_REACH = 60          # px: farthest a tick mark may sit from its label
GRID_FRACTION = 0.4      # a line spanning this share of the plot is a gridline / frame
MARKER_MAX = 18          # px: markers are shapes no larger than this (or 3% of the plot)
# Ablation switch (src/evaluation/run_eval.py): False = calibrate on label centres, not tick marks.
REFINE_TICKS = True


class _PdfReader:
    """Stands in for the OCR engine: returns the PDF's own words."""

    def __init__(self, items):
        self.items = items

    def read(self, img, rotate_cw=False):
        return [] if rotate_cw else list(self.items)


# ---------------------------------------------------------------- tick marks

def _tick_mark_positions(axis_dict, axis, segments, plot_box):
    """For every tick label, the position of the tick mark (or gridline) it labels, or None."""
    span_other = (plot_box[3] - plot_box[1]) if axis == "x" else (plot_box[2] - plot_box[0])
    out = []
    for t in axis_dict["tick_labels"]:
        x0, y0, x1, y1 = t["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best, best_d = None, None
        for (ax_, ay_), (bx_, by_) in segments:
            length = math.dist((ax_, ay_), (bx_, by_))
            if axis == "x":
                if abs(ax_ - bx_) > 0.3 or not (x0 - 2 <= ax_ <= x1 + 2):
                    continue
                low = max(ay_, by_)                      # bottom end of the vertical segment
                short = length <= TICK_MAX_LEN and low <= y0 + 3 and y0 - low <= TICK_REACH
                grid = length >= GRID_FRACTION * span_other
                if not (short or grid):
                    continue
                d = abs(ax_ - cx)
                pos = ax_
            else:
                if abs(ay_ - by_) > 0.3 or not (y0 - 2 <= ay_ <= y1 + 2):
                    continue
                left = min(ax_, bx_)
                short = length <= TICK_MAX_LEN and left >= x1 - 3 and left - x1 <= TICK_REACH
                grid = length >= GRID_FRACTION * span_other
                if not (short or grid):
                    continue
                d = abs(ay_ - cy)
                pos = ay_
            if best_d is None or d < best_d:
                best, best_d = pos, d
        out.append(best)
    return out


def refine_ticks(panel, segments, warnings, tag):
    """Swap label-center positions for tick-mark positions where tick marks are found."""
    if not (panel["x"] and panel["y"]) or not REFINE_TICKS:
        return
    for axis in ("x", "y"):
        a = panel[axis]
        pos = _tick_mark_positions(a, axis, segments, panel["plot_box"])
        n_found = sum(p is not None for p in pos)
        if n_found < 2 or n_found < 0.6 * len(pos):
            warnings.append(f"{tag}: {axis} axis calibrated on label centers (tick marks not found)")
            for t in a["tick_labels"]:
                t["anchor"] = "label"
            continue
        new = recalibrate(a, axis, pos)
        if new is None:
            continue
        # recalibrate() only returns the anchored ticks; keep the unanchored ones listed, unused
        anchored = iter(new["tick_labels"])
        merged = []
        for t, p in zip(a["tick_labels"], pos):
            if p is None:
                merged.append({**t, "kept": False, "anchor": "label"})
            else:
                n = next(anchored)
                merged.append({**n, "anchor": "tick_mark"})
        new["tick_labels"] = merged
        panel[axis] = new


# ---------------------------------------------------------------- markers and legend

def marker_shape(d):
    """Shape signature of a small drawing, so circles, triangles, squares and stars that share a
    colour are still told apart: point count, centroid offset (up vs down triangle), aspect."""
    pts = [p for path in d["paths"] for p in path]
    b = d["bbox"]
    w, h = max(b[2] - b[0], 1e-6), max(b[3] - b[1], 1e-6)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return (len(d["paths"]), len(pts), round((cx - (b[0] + b[2]) / 2) / w, 1),
            round((cy - (b[1] + b[3]) / 2) / h, 1), round(w / h, 1))


def series_key(d, kind):
    """Grouping key for a drawing: its style, plus its shape when it is a marker."""
    return (pdfvec.style_key(d), marker_shape(d) if kind == "marker" else None)


def vector_legend(items, draws, taken_boxes):
    """Legend entries found from the vector layer: text with a small drawing (line or marker)
    directly to its left at the same height. Kept only if part of a column of ≥2 such entries or
    enclosed in a box, which rejects annotations with arrows. Returns (entries, used drawing ids)."""
    from src.step2_context.ticks import parse_number
    cands = []
    for it in items:
        if parse_number(it.text) is not None or tuple(round(v, 1) for v in it.box) in taken_boxes:
            continue
        if sum(c.isalnum() for c in it.text) < 1 or it.h > 2 * it.w:
            continue                               # vertical text is an axis label, never a legend entry
        if re.fullmatch(r"\(?[a-hA-H]\)", it.text.strip()):
            continue                               # panel label '(c)', 'd)'
        h = max(min(it.h, it.w), 4.0)              # text thickness, not length
        left, right = [], []                       # swatch before the text (most tools) or after it (gnuplot)
        for i, d in enumerate(draws):
            b = d["bbox"]
            bw, bh = b[2] - b[0], b[3] - b[1]
            cy = (b[1] + b[3]) / 2
            # one legend row: the swatch is at most about one text height tall and centred on the text
            if not (it.box[1] <= cy <= it.box[3] and bw <= 6 * h and bh <= 1.2 * h):
                continue
            if b[2] <= it.box[0] + 2 and it.box[0] - b[2] <= 3 * h:
                left.append(i)
            elif b[0] >= it.box[2] - 2 and b[0] - it.box[2] <= 3 * h:
                right.append(i)
        for sw, side in ((left, "left"), (right, "right")):
            if sw:
                cands.append((it, sw, side))

    def boxed(it):
        for d in draws:
            b = d["bbox"]
            if d["is_rect"] and b[0] < it.box[0] and b[2] > it.box[2] and b[1] < it.box[1] and b[3] > it.box[3] \
                    and (b[2] - b[0]) < 12 * (it.box[2] - it.box[0]) + 200:
                return True
        return False

    def swatch_edge(sw, side):
        # the swatch edge that faces the text
        return max(draws[i]["bbox"][2] for i in sw) if side == "left" else min(draws[i]["bbox"][0] for i in sw)

    def text_edge(it, side):
        return it.box[0] if side == "left" else it.box[2]

    entries, used, seen = [], set(), set()
    for it, sw, side in cands:
        if id(it) in seen:
            continue
        # a legend is a column: text aligned on the swatch side, swatches aligned, rows close together
        column = [o for o, osw, oside in cands if o is not it and oside == side
                  and abs(text_edge(o, side) - text_edge(it, side)) <= 1.5 * it.h
                  and abs(swatch_edge(osw, side) - swatch_edge(sw, side)) <= 0.6 * it.h
                  and abs(o.cy - it.cy) <= 2.5 * it.h]
        if not column and not boxed(it):
            continue
        seen.add(id(it))
        keys = []
        for i in sw:
            d = draws[i]
            kind = "marker" if max(d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]) <= 1.6 * it.h else "line"
            keys.append(series_key(d, kind))
            used.add(i)
        color = next((pdfvec.rgb255(draws[i]["stroke"] or draws[i]["fill"]) for i in sw), None)
        bx = [min(draws[i]["bbox"][0] for i in sw), min(draws[i]["bbox"][1] for i in sw),
              max(draws[i]["bbox"][2] for i in sw), max(draws[i]["bbox"][3] for i in sw)]
        entries.append({"text": it.text, "box": [round(v, 1) for v in it.box],
                        "swatch": {"bbox": [round(v, 1) for v in bx], "color": color}, "_keys": keys})
    # legend boxes are not data either
    for i, d in enumerate(draws):
        if d["is_rect"] or d["type"] in ("f", "fs"):
            b = d["bbox"]
            if any(b[0] <= (e["box"][0] + e["box"][2]) / 2 <= b[2] and b[1] <= (e["box"][1] + e["box"][3]) / 2 <= b[3]
                   for e in entries):
                used.add(i)
    return entries, used


def find_frame(panel, segments, R):
    """The axes frame (or axis lines) of a panel, from long horizontal/vertical segments around the
    ticks. Data outside it is clipped away in the PDF, so it must be clipped here too.
    Returns ([left, top, right, bottom], sides_found)."""
    xs = [t["px"] for t in panel["x"]["tick_labels"] if t["kept"]]
    ys = [t["px"] for t in panel["y"]["tick_labels"] if t["kept"]]
    xlo, xhi, ylo, yhi = min(xs), max(xs), min(ys), max(ys)
    xmid, ymid = (xlo + xhi) / 2, (ylo + yhi) / 2
    hs, vs = [], []
    for (ax_, ay_), (bx_, by_) in segments:
        if abs(ay_ - by_) < 0.5 and abs(bx_ - ax_) >= 0.5 * (xhi - xlo) and min(ax_, bx_) <= xmid <= max(ax_, bx_):
            hs.append(ay_)
        elif abs(ax_ - bx_) < 0.5 and abs(by_ - ay_) >= 0.5 * (yhi - ylo) and min(ay_, by_) <= ymid <= max(ay_, by_):
            vs.append(ax_)
    frame, found = list(R), 0
    below = [y for y in hs if yhi - 2 <= y <= R[3] + 2]
    above = [y for y in hs if R[1] - 2 <= y <= ylo + 2]
    left = [x for x in vs if R[0] - 2 <= x <= xlo + 2]
    right = [x for x in vs if xhi - 2 <= x <= R[2] + 2]
    if below:
        frame[3] = max(below); found += 1
    if above:
        frame[1] = min(above); found += 1
    if left:
        frame[0] = min(left); found += 1
    if right:
        frame[2] = max(right); found += 1
    return frame, found


def clip_path(path, box, tol=1.5):
    """Split a polyline where it leaves the box; return the inside pieces."""
    inside = lambda p: box[0] - tol <= p[0] <= box[2] + tol and box[1] - tol <= p[1] <= box[3] + tol
    pieces, cur = [], []
    for p in path:
        if inside(p):
            cur.append(p)
        elif cur:
            pieces.append(cur)
            cur = []
    if cur:
        pieces.append(cur)
    return pieces


def _axis_aligned(path):
    xs = [p[0] for p in path]
    ys = [p[1] for p in path]
    return (max(xs) - min(xs) < 0.5) or (max(ys) - min(ys) < 0.5)


def _classify(d, R):
    """'skip' | 'marker' | 'line' for a drawing inside plot rect R."""
    Rw, Rh = R[2] - R[0], R[3] - R[1]
    b = d["bbox"]
    w, h = b[2] - b[0], b[3] - b[1]
    fill, stroke = d["fill"], d["stroke"]
    if fill is not None and all(v > 0.98 for v in fill[:3]) and stroke is None:
        return "skip"                                        # white masks / backgrounds
    if d["is_rect"] and w * h >= 0.3 * Rw * Rh:
        return "skip"                                        # frame or plot background
    rectilinear = all(abs(a[0] - b[0]) < 0.5 or abs(a[1] - b[1]) < 0.5
                      for p in d["paths"] for a, b in zip(p, p[1:]))
    if rectilinear and w >= 0.6 * Rw and h >= 0.6 * Rh and sum(len(p) for p in d["paths"]) <= 12:
        return "skip"                                        # axes box drawn as one closed polyline
    if all(len(p) <= 2 and _axis_aligned(p) for p in d["paths"]):
        # Axes furniture: every piece is a single straight axis-aligned segment that is either
        # tick-sized or spans a large part of the plot (frame sides, gridlines, zero lines).
        # Medium-length ones (error bars) are kept.
        def furniture(p):
            length = max(abs(p[-1][0] - p[0][0]), abs(p[-1][1] - p[0][1]))
            vertical = abs(p[-1][0] - p[0][0]) < 0.5
            span = Rh if vertical else Rw
            return length <= TICK_MAX_LEN or length >= GRID_FRACTION * span
        if all(furniture(p) for p in d["paths"]):
            return "skip"
    if max(w, h) <= max(MARKER_MAX, 0.03 * min(Rw, Rh)):
        return "marker"
    if fill is not None and stroke is None and d["type"] == "f":
        return "area"                                        # shaded bands, filled regions
    return "line"


def _same_key(a, b):
    """Legend swatch vs data series. Colours and dash pattern must be identical. Stroke width is
    compared loosely: plotting programs often draw legend swatches thicker than the data (0.47 vs
    0.39 pt in the corpus), so markers ignore width and lines allow ±35%. Marker shapes must agree
    within rounding noise."""
    (sa, fa, wa, da), (sb, fb, wb, db) = a[0], b[0]
    if sa != sb or fa != fb or da != db:
        return False
    if a[1] is None or b[1] is None:
        if not (a[1] is None and b[1] is None):
            return False
        return abs(wa - wb) <= 0.35 * max(wa, wb, 1e-6)
    return a[1][0] == b[1][0] and a[1][1] == b[1][1] and all(abs(x - y) <= 0.15 for x, y in zip(a[1][2:], b[1][2:]))


def _legend_name(keys, legend_keys, box=None):
    """Name of the legend entry drawn like this series. When entries in different places match
    (one legend per panel, same styles: 'GA (no FEC)' in panel a, 'GA (FEC)' in panel c), an entry
    inside the series' own panel wins; otherwise the first match, as before."""
    hits = [(name, ebox) for k in keys for lk, name, ebox in legend_keys if _same_key(k, lk)]
    if not hits:
        return None
    if box is not None and len({n for n, _ in hits}) > 1:
        def inside(eb):
            cx, cy = (eb[0] + eb[2]) / 2, (eb[1] + eb[3]) / 2
            return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
        own = [n for n, eb in hits if inside(eb)]
        if own and not inside(hits[0][1]) and hits[0][0] not in own:
            return own[0]
    return hits[0][0]


def split_marker_paths(draws):
    """Some tools (gnuplot) draw all markers of a series as ONE path with many small subpaths.
    Split such drawings into one drawing per marker so they are classified as markers, not as a
    line. Subpaths sharing a centre (an 'x' drawn as two strokes) stay together."""
    out = []
    for d in draws:
        subs = d["paths"]
        if len(subs) >= 3:
            boxes = [(min(p[0] for p in s), min(p[1] for p in s), max(p[0] for p in s), max(p[1] for p in s)) for s in subs]
            if all(max(b[2] - b[0], b[3] - b[1]) <= MARKER_MAX for b in boxes):
                groups = {}
                for s, b in zip(subs, boxes):
                    c = (round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2))
                    groups.setdefault(c, []).append((s, b))
                for members in groups.values():
                    bb = (min(m[1][0] for m in members), min(m[1][1] for m in members),
                          max(m[1][2] for m in members), max(m[1][3] for m in members))
                    out.append({**d, "paths": [m[0] for m in members], "bbox": list(bb), "segments": [],
                                "split_from_multi": True})
                continue
        out.append(d)
    return out


def extract_series(result, draws, size, legend_used=(), segments=()):
    legend_keys = [(k, e["text"], e["box"]) for e in result["legend"]["entries"] for k in e.get("_keys", [])]
    groups = {}
    full = [p for p in result["panels"] if p["x"] and p["y"]]
    for pi, panel in enumerate(result["panels"]):
        if not (panel["x"] and panel["y"]):
            continue
        R = extended_plot_rect(panel, size, full)
        Rw, Rh = R[2] - R[0], R[3] - R[1]
        if Rw <= 0 or Rh <= 0:
            continue
        # clip to the axes frame where it is drawn (the PDF clips data there too)
        F, sides = find_frame(panel, segments, R)
        panel["data_box"] = [round(v, 1) for v in F]
        panel["frame_sides_found"] = sides

        # markers drawn as several shapes (half-filled circle = outline + filled half) are one marker:
        # merge a marker drawing into the previous one only if drawn right after it and nested in it.
        # Markers of different series that merely overlap are not consecutive, so stay apart.
        markers, lines = {}, []
        prev = None                          # (draw index, centre key)
        for i, d in enumerate(draws):
            if i in legend_used:
                continue
            pts = [p for path in d["paths"] for p in path]
            inside = sum(1 for x, y in pts if R[0] - 2 <= x <= R[2] + 2 and R[1] - 2 <= y <= R[3] + 2)
            if inside < 0.6 * len(pts):
                continue
            kind = _classify(d, R)
            if kind == "skip":
                continue
            if kind == "marker":
                b = d["bbox"]
                mc = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                if not (F[0] - 2 <= mc[0] <= F[2] + 2 and F[1] - 2 <= mc[1] <= F[3] + 2):
                    continue                                 # outside the frame: legend, annotation
                if prev is not None and prev[0] == i - 1:
                    pb = draws[prev[0]]["bbox"]
                    msize = max(pb[2] - pb[0], pb[3] - pb[1], 1.0)
                    nested = (b[0] >= pb[0] - 1 and b[2] <= pb[2] + 1 and b[1] >= pb[1] - 1 and b[3] <= pb[3] + 1) or \
                             (pb[0] >= b[0] - 1 and pb[2] <= b[2] + 1 and pb[1] >= b[1] - 1 and pb[3] <= b[3] + 1)
                    close = math.dist(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                      ((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2)) <= 0.35 * msize
                    if nested and close:
                        markers[prev[1]].append(i)
                        prev = (i, prev[1])
                        continue
                c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, i)
                markers[c] = [i]
                prev = (i, c)
            else:
                lines.append((i, kind))

        for c, ids in markers.items():
            keys = tuple(sorted({series_key(draws[i], "marker") for i in ids}, key=repr))
            g = groups.setdefault((pi, keys, "marker"), {"px_paths": [], "draw": draws[ids[0]]})
            b = [min(draws[i]["bbox"][0] for i in ids), min(draws[i]["bbox"][1] for i in ids),
                 max(draws[i]["bbox"][2] for i in ids), max(draws[i]["bbox"][3] for i in ids)]
            g["px_paths"].append([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)])
        for i, kind in lines:
            d = draws[i]
            pieces = [piece for p in d["paths"] if len(p) >= 2 for piece in clip_path(p, F) if len(piece) >= 2]
            if not pieces:
                continue
            g = groups.setdefault((pi, (series_key(d, "line"),), kind), {"px_paths": [], "draw": d})
            g["px_paths"] += pieces

    series, dropped = [], 0
    for (pi, keys, kind), g in groups.items():
        panel = result["panels"][pi]
        R = panel["data_box"]
        diag = math.dist(R[:2], R[2:])
        name = _legend_name(keys, legend_keys, R)
        if kind in ("line", "area"):
            total = sum(pdfvec.path_length(p) for p in g["px_paths"])
            if total < 0.03 * diag and name is None:
                dropped += 1                                 # short strokes: arrows, bits of text
                continue
            kind_out = kind
        else:
            if len(g["px_paths"]) <= 2 and name is None:
                dropped += 1                                 # 1–2 odd shapes: usually glyphs drawn as paths
                continue
            kind_out = "markers"
        paths = []
        for p in g["px_paths"]:
            data = []
            for px, py in p:
                x = to_value(panel["x"], px)
                y = to_value(panel["y"], py)
                pt = [sig(x), sig(y)]
                if not data or data[-1] != pt:
                    data.append(pt)
            paths.append(data)
        stroke, fill, width, dashes = keys[0][0]
        series.append({
            "id": f"p{pi + 1}_s{len(series) + 1}",
            "panel": pi + 1,
            "name": name,
            "kind": kind_out,
            "style": {"color": pdfvec.rgb255(stroke or fill), "fill": pdfvec.rgb255(fill),
                      "width": width, "dashes": dashes,
                      "shape": list(keys[0][1]) if keys[0][1] else None, "composite": len(keys) > 1},
            "n_points": sum(len(p) for p in paths),
            "paths": paths,
            "px_paths": [[[round(x, 2), round(y, 2)] for x, y in p] for p in g["px_paths"]],
        })
    # invisible groups: every colour is white (the page background)
    def white(c):
        return c is not None and all(v >= 250 for v in c)
    visible = [s for s in series if not (white(s["style"]["color"]) and (s["style"]["fill"] is None or white(s["style"]["fill"])))]
    dropped += len(series) - len(visible)

    for s in visible:
        s["name_source"] = "legend" if s["name"] else None
    # lines+points plots: an unnamed series takes the name of the only named series of the same
    # colour in its panel (the line joining markers of one data set)
    for s in visible:
        if s["name"] or s["style"]["color"] is None:
            continue
        same = {t["name"] for t in visible if t["name"] and t["name_source"] == "legend"
                and t["panel"] == s["panel"] and t["style"]["color"] == s["style"]["color"]}
        if len(same) == 1:
            s["name"], s["name_source"] = same.pop(), "colour_match"

    # the same legend name in the same panel is one series (marker shapes can round differently)
    merged, by_name = [], {}
    for s in visible:
        k = (s["panel"], s["name"], s["kind"]) if s["name"] else None
        if k and k in by_name:
            t = by_name[k]
            t["paths"] += s["paths"]
            t["px_paths"] += s["px_paths"]
            t["n_points"] += s["n_points"]
            continue
        if k:
            by_name[k] = s
        merged.append(s)
    for n, s in enumerate(merged, 1):
        s["id"] = f"p{s['panel']}_s{n}"

    if dropped:
        result["warnings"].append(f"{dropped} tiny or invisible unnamed path group(s) ignored (arrows, glyphs drawn as paths, white masks)")
    return merged


# ---------------------------------------------------------------- entry point

def extract_vector(pdf_path, page_no, clip=None, name=""):
    """page_no is 1-based. clip: PDF-point rect, or None for the whole page (source figure files).
    Returns (result dict, rendered PIL image), or (None, None) if the region is not vector."""
    doc = pymupdf.open(pdf_path)
    page = doc[page_no - 1]
    clip = pymupdf.Rect(clip) if clip is not None else page.rect
    if not pdfvec.is_vector(page, clip):
        return None, None

    result, img = _extract_clip(page, clip, name, pdf_path, page_no)
    complete = [p for p in result["panels"] if p["x"] and p["y"]]
    if not complete and clip != page.rect:
        # Step 1's crop can cut off tick labels. The PDF has the whole page, so look again with a
        # wider window and keep only the panels that sit on the original crop.
        m = 0.2
        wide = pymupdf.Rect(clip.x0 - m * clip.width, clip.y0 - m * clip.height,
                            clip.x1 + m * clip.width, clip.y1 + m * clip.height) & page.rect
        retry, rimg = _extract_clip(page, wide, name, pdf_path, page_no, focus=clip)
        if any(p["x"] and p["y"] for p in retry["panels"]):
            retry["warnings"].append("Step 1 crop was too tight: re-read with a 20% wider window")
            return retry, rimg
    return result, img


def _extract_clip(page, clip, name, pdf_path, page_no, focus=None):
    frame = pdfvec.Frame(clip)
    img = pdfvec.render(page, frame)
    items = pdfvec.text_items(page, frame)
    result = analyze_figure(img, _PdfReader(items), name=name)
    draws = pdfvec.drawings(page, frame)
    segments = [s for d in draws for s in d["segments"]]
    draws = split_marker_paths(draws)

    for i, panel in enumerate(result["panels"], 1):
        refine_ticks(panel, segments, result["warnings"], f"panel {i}")

    if focus is not None:
        fb = frame.box(focus)

        def on_focus(p):
            b = p["plot_box"]
            ix = max(0, min(b[2], fb[2]) - max(b[0], fb[0]))
            iy = max(0, min(b[3], fb[3]) - max(b[1], fb[1]))
            area = max((b[2] - b[0]) * (b[3] - b[1]), 1)
            return ix * iy >= 0.5 * area
        result["panels"] = [p for p in result["panels"] if on_focus(p)]

    # the legend from the vector layer replaces Step 2's pixel-based guess
    taken = {tuple(l["box"]) for l in result["_labels"]}
    entries, legend_used = vector_legend(items, draws, taken)
    result["legend"] = {"present": bool(entries), "entries": entries, "method": "vector"}
    result["warnings"] = [w for w in result["warnings"] if "legend has a single entry" not in w]

    series = extract_series(result, draws, img.size, legend_used, segments)
    for e in entries:
        e.pop("_keys", None)
    if not series:
        result["warnings"].append("no data series found in the vector layer")
    named = sum(1 for s in series if s["name"])
    if result["legend"]["entries"] and named < len(result["legend"]["entries"]):
        result["warnings"].append(f"{len(result['legend']['entries']) - named} legend entr(ies) not matched to a series")

    result.update({
        "schema": SCHEMA_VERSION,
        "tier": "A_vector",
        "source": {"pdf": pdf_path, "page": page_no, "clip_pt": [round(v, 2) for v in clip]},
        "series": series,
    })
    result.pop("_ocr", None)   # text came from the PDF, nothing to cache
    return result, img
