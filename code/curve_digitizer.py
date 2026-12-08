#!/usr/bin/env python3
"""
curve_digitizer.py
------------------
Turn a curve figure into calibrated data, in this layout (one sheet per figure):

    min-x                 value   x   y
    min-y                 value   x   y
    max-x                 value   x   y
    max-y                 value   x   y
    physical_unit_x       unit
    physical_unit_y       unit
    pixel_unit_x          (max-x.value - min-x.value) / (max-x.x - min-x.x)
    pixel_unit_y          (max-y.value - min-y.value) / (max-y.y - min-y.y)
    group1_data points            index   x   y
    group1_data points_conversion index   min-x.value + (x - min-x.x)*pixel_unit_x
                                          min-y.value + (y - min-y.y)*pixel_unit_y

Pixel coordinates have their origin (0,0) at the TOP-LEFT corner of the page or image.
PDF pages are rendered at RENDER_DPI = 144, so a PDF that wraps a 144-ppi image uses
the image's own pixels. y grows downward, so pixel_unit_y is normally negative.
For a log axis the same formulas are applied to log10(value) (marked scale = log10).

Two ways to fill it:
  * auto_digitize()  - vector figures in a PDF (axes from tick labels, curves/markers
                       from the drawing). Used by the GUI's "Auto-digitize" button.
  * by hand          - click the four calibration points and the data points in the GUI
                       (curve_digitizer_gui.py); works for scanned/raster figures too.
"""
import csv, math, re, unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pdfplumber
from PIL import Image

try:
    import extract_zeng2010 as core      # caption-based figure reader (optional; generic reader works without it)
except ImportError:
    core = None

RENDER_DPI = 144
K = RENDER_DPI / 72.0                  # PDF points -> rendered pixels
AXIS_KEYS = ["min-x", "min-y", "max-x", "max-y"]
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif")


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class Calibration:
    points: dict = field(default_factory=dict)       # key -> [value, x_px, y_px]
    unit_x: str = ""
    unit_y: str = ""
    log_x: bool = False
    log_y: bool = False
    title_x: str = ""                                  # axis titles as read (shown in the GUI; not saved)
    title_y: str = ""

    def missing(self):
        return [k for k in AXIS_KEYS if k not in self.points or self.points[k][0] is None]

    @staticmethod
    def _t(v, log):
        if log:
            if v <= 0:
                raise ValueError("values on a log axis must be greater than 0")
            return math.log10(v)
        return v

    def pixel_unit_x(self):
        a, b = self.points["min-x"], self.points["max-x"]
        if abs(b[1] - a[1]) < 1e-9:
            raise ValueError("min-x and max-x are at the same x pixel")
        return (self._t(b[0], self.log_x) - self._t(a[0], self.log_x)) / (b[1] - a[1])

    def pixel_unit_y(self):
        a, b = self.points["min-y"], self.points["max-y"]
        if abs(b[2] - a[2]) < 1e-9:
            raise ValueError("min-y and max-y are at the same y pixel")
        return (self._t(b[0], self.log_y) - self._t(a[0], self.log_y)) / (b[2] - a[2])

    def convert(self, px, py):
        a, c = self.points["min-x"], self.points["min-y"]
        tx = self._t(a[0], self.log_x) + (px - a[1]) * self.pixel_unit_x()
        ty = self._t(c[0], self.log_y) + (py - c[2]) * self.pixel_unit_y()
        return (10 ** tx if self.log_x else tx), (10 ** ty if self.log_y else ty)


@dataclass
class Group:
    name: str
    points: list = field(default_factory=list)        # [(x_px, y_px), ...]
    src: list = field(default_factory=list)           # per point: (group no., point no.) in the auto result, or None
    origin: object = None                             # number of the auto-result group this group came from


@dataclass
class Digitization:
    source: str
    page: int                                         # 1-based page (1 for images)
    label: str
    calib: Calibration
    groups: list
    notes: str = ""
    auto: object = None                               # the untouched auto-digitized result, if this was edited from one
    crop: object = None                               # (x0, y0, x1, y1): the figure's box on the page (px at RENDER_DPI);
                                                      # pixel positions are then relative to the box's top-left corner
    figure: str = ""                                  # name of that figure (p4_fig8)


# --------------------------------------------------------------------------- #
# Page images
# --------------------------------------------------------------------------- #
def page_count(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(str(path)) as pdf:
            return len(pdf.pages)
    return 1


def load_page_image(path, page_index=0):
    """Rendered page (PDF, at RENDER_DPI) or the image itself, as an RGB PIL image."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(str(path)) as pdf:
            return pdf.pages[page_index].to_image(resolution=RENDER_DPI).original.convert("RGB")
    return Image.open(path).convert("RGB")


# --------------------------------------------------------------------------- #
# Automatic digitizing of vector figures
# --------------------------------------------------------------------------- #
FIG_RE = r"Fig(?:ure)?\.?\s*(\d+)"


def _figure_on_page(page, fig_no=None):
    """Yield (fig_no, core.Figure) for captions on this page that sit under a plot frame."""
    if core is None:
        return
    seen = set()
    for m in page.search(FIG_RE, regex=True):
        n = int(re.search(r"\d+", m["text"]).group())
        if (fig_no is not None and n != fig_no) or n in seen:
            continue
        cands = [r for r in page.rects if r["width"] > 100 and r["height"] > 60
                 and m["top"] - 120 <= r["bottom"] <= m["top"] + 2 and r["x0"] < m["x0"] + 260 and r["x1"] > m["x0"] - 20]
        if not cands:
            continue
        b = max(cands, key=lambda r: r["bottom"])
        f = core.Figure.__new__(core.Figure)
        f.page, f.fig_no = page, n
        f.box = dict(x0=b["x0"], x1=b["x1"], top=b["top"], bottom=b["bottom"])
        try:
            f._calibrate()
        except Exception:
            continue
        seen.add(n)
        yield n, f


# --------------------------------------------------------------------------- #
# Generic reader: any PDF whose figure is vector art with a text layer.
# No "Fig. N" caption or frame rectangle needed - axes come from the numeric tick
# labels, the plot frame from the axis lines, data from markers / polylines.
# --------------------------------------------------------------------------- #
_MINUS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-"})
MAX_MARKER = 14.0                       # pt: bigger closed shapes are not treated as data markers


def _to_num(text):
    t = re.sub(r"^\(cid:0\)", "-", text).translate(_MINUS).strip().rstrip("%")      # LaTeX minus shows up as (cid:0)
    if not t or not any(ch.isdigit() for ch in t):
        return None
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    if not re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", t):
        return None
    return float(t)


def _tick_labels(page):
    """Numeric words on the page, with '10' + superscript merged into 10**n (log-axis labels)."""
    raw = [w for w in page.extract_words(x_tolerance=1.5, extra_attrs=["size"]) if w.get("upright", True)]
    words = []
    for w in raw:                                       # a lone minus sign right before a number belongs to it
        if w["text"] in ("-", "\u2212", "\u2013", "(cid:0)"):
            continue
        w = dict(w)
        for m in raw:
            if (m["text"] in ("-", "\u2212", "\u2013", "(cid:0)") and -1 <= w["x0"] - m["x1"] <= 3
                    and abs(m["top"] - w["top"]) < 4 and _to_num(w["text"]) is not None):
                w["text"], w["x0"] = "-" + w["text"], m["x0"]
                break
        words.append(w)
    used, out = set(), []
    for i, w in enumerate(words):
        if w["text"] != "10":
            continue
        for j, s in enumerate(words):
            if j == i or j in used:
                continue
            e = _to_num(s["text"])
            if (e is not None and float(e).is_integer() and s["size"] < 0.85 * w["size"]
                    and -1 <= s["x0"] - w["x1"] <= 3 and w["top"] - 4 <= s["top"] <= w["top"] + 2
                    and s["bottom"] < w["bottom"] - 1):
                out.append(dict(v=10.0 ** e, x0=w["x0"], x1=s["x1"], top=w["top"], bottom=w["bottom"]))
                used.update((i, j))
                break
    for i, w in enumerate(words):
        v = None if i in used else _to_num(w["text"])
        if v is not None:
            out.append(dict(v=v, x0=w["x0"], x1=w["x1"], top=w["top"], bottom=w["bottom"]))
    for o in out:
        o["cx"], o["cy"] = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
    return out


def _axis_kind(pos, val):
    """'lin' / 'log' if label values follow label positions (within a few points), else None."""
    pos, val = np.asarray(pos, float), np.asarray(val, float)
    span = float(np.ptp(pos))
    if len(pos) < 3 or span < 20 or np.ptp(val) <= 0 or len(set(np.round(val, 12))) < len(val):
        return None
    tol = max(2.5, 0.015 * span)

    def err(v):
        a, b = np.polyfit(pos, v, 1)
        return np.inf if abs(a) < 1e-15 else float(np.max(np.abs(a * pos + b - v)) / abs(a))
    if err(val) <= tol:
        return "lin"
    if np.all(val > 0) and err(np.log10(val)) <= tol:
        return "log"
    return None


def _cluster(items, key, tol):
    items = sorted(items, key=lambda l: l[key])
    groups, cur = [], []
    for l in items:
        if cur and l[key] - cur[-1][key] > tol:
            groups.append(cur); cur = []
        cur.append(l)
    if cur:
        groups.append(cur)
    return [g for g in groups if len(g) >= 3]


def _fit_windows(group, key):
    """Longest runs of consecutive labels (>=3) that form a valid axis, non-overlapping."""
    group = sorted(group, key=lambda l: l[key])
    n, taken, found = len(group), set(), []
    for size in range(n, 2, -1):
        for i in range(0, n - size + 1):
            idx = range(i, i + size)
            if any(k in taken for k in idx):
                continue
            sub = group[i:i + size]
            kind = _axis_kind([l[key] for l in sub], [l["v"] for l in sub])
            if kind:
                found.append(dict(labels=sub, kind=kind)); taken.update(idx)
    return found


def _axis_segments(page):
    """Axis-aligned segments (lines and rectangle edges): h = (y, x_lo, x_hi), v = (x, y_lo, y_hi)."""
    h, v = [], []

    def add(x0, y0, x1, y1):
        if abs(y1 - y0) < 0.6 and abs(x1 - x0) > 0.6:
            h.append(((y0 + y1) / 2, min(x0, x1), max(x0, x1)))
        elif abs(x1 - x0) < 0.6 and abs(y1 - y0) > 0.6:
            v.append(((x0 + x1) / 2, min(y0, y1), max(y0, y1)))
    for l in page.lines:
        (x0, y0), (x1, y1) = l["pts"][0], l["pts"][-1]
        add(x0, y0, x1, y1)
    for c in page.curves:
        pv = _verts(c)
        if 2 <= len(pv) <= 12:
            for a, b2 in zip(pv, pv[1:]):
                add(a[0], a[1], b2[0], b2[1])
    for r in page.rects:
        x0, x1, t, b = r["x0"], r["x1"], r["top"], r["bottom"]
        add(x0, t, x1, t); add(x0, b, x1, b); add(x0, t, x0, b); add(x1, t, x1, b)
    return h, v


def _major_ticks(segs, lo, hi, dim):
    """Positions of major ticks among segments touching an axis: interior grid lines if drawn, else the longest
    class of short tick marks (minor ticks, e.g. on log axes, are shorter)."""
    grid = [c for c, a, b in segs if b - a >= 0.5 * dim and lo + 1.5 < c < hi - 1.5]
    if len(grid) >= 2:
        return grid
    short = [(c, b - a) for c, a, b in segs if b - a <= 15]
    if not short:
        return []
    m = max(l for _, l in short)
    return [c for c, l in short if l >= 0.85 * m]


def _snap(pos, ticks, tol=0.8, search=8.0):
    """Move label centres onto the tick marks drawn at the axis. A label's text box is often a few points off its
    tick (centre of the font box vs centre of the digits), so a single common offset is estimated first."""
    pos = np.asarray(pos, float)
    t = np.asarray(sorted(set(round(v, 2) for v in ticks)), float)
    if len(t) < 2:
        return [float(p) for p in pos]
    best = (-1, 0.0)
    for d in np.arange(-search, search + 1e-9, 0.25):
        score = int(sum(np.min(np.abs(t - (p + d))) <= tol for p in pos))
        if score > best[0] or (score == best[0] and abs(d) < abs(best[1])):
            best = (score, d)
    if best[0] < max(2, 0.6 * len(pos)):
        return [float(p) for p in pos]
    out = []
    for p in pos:
        j = int(np.argmin(np.abs(t - (p + best[1]))))
        out.append(float(t[j]) if abs(t[j] - (p + best[1])) <= tol else float(p + best[1]))
    return out


def _fit_positions(pos, vals, kind, ticks, snapped_tol=0.01, tol=1.6):
    """Labels whose centre could not be snapped onto a drawn tick (a label printed off-centre, e.g. '0.00' at the
    corner) get the position the snapped labels predict for their value, snapped to a tick / frame edge if one is
    that close. Needs at least two snapped labels; otherwise the positions are returned as they are."""
    pos = [float(p) for p in pos]
    t = np.asarray(sorted(set(round(v, 2) for v in ticks)), float)
    if len(t) < 2 or len(pos) < 3:
        return pos
    f = (lambda v: math.log10(v)) if kind == "log" else (lambda v: v)
    on = [i for i, p in enumerate(pos) if np.min(np.abs(t - p)) <= snapped_tol]
    if len(on) < 2 or len(on) == len(pos):
        return pos
    a, b = np.polyfit([f(vals[i]) for i in on], [pos[i] for i in on], 1)
    gap = float(np.median(np.abs(np.diff(sorted(pos)))))
    for i in range(len(pos)):
        if i in on:
            continue
        q = a * f(vals[i]) + b
        if abs(q - pos[i]) > 0.3 * gap:                                  # prediction far off: keep what was read
            continue
        j = int(np.argmin(np.abs(t - q)))
        pos[i] = float(t[j]) if abs(t[j] - q) <= max(tol, 0.02 * gap) else float(q)
    return pos


def _generic_plots(page):
    """Plots on a page: [{'bbox': (x0, top, x1, bottom), 'xticks': [(pos, val)], 'yticks': ..., 'log_x', 'log_y',
    'xlabels', 'ylabels'}], ordered top-to-bottom then left-to-right. Coordinates are PDF points, y down."""
    labels = _tick_labels(page)
    if len(labels) < 6:
        return []
    rows = [a for g in _cluster(labels, "cy", 2.0) for a in _fit_windows(g, "cx")]
    cols = [a for g in _cluster(labels, "x1", 3.0) for a in _fit_windows(g, "cy")]
    cand = []
    for ri, R in enumerate(rows):
        r_top, r_first = min(l["top"] for l in R["labels"]), min(l["cx"] for l in R["labels"])
        for ci, C in enumerate(cols):
            c_right, c_low, c_high = max(l["x1"] for l in C["labels"]), max(l["cy"] for l in C["labels"]), min(l["cy"] for l in C["labels"])
            dv, dh = r_top - c_low, r_first - c_right
            if -3 <= dv <= 150 and -3 <= dh <= 60 and c_high < r_top - 20:
                cand.append((dv + dh, ri, ci))
    cand.sort()
    hs, vs = _axis_segments(page)
    plots, used_r, used_c = [], set(), set()
    for _, ri, ci in cand:
        if ri in used_r or ci in used_c:
            continue
        used_r.add(ri); used_c.add(ci)
        R, C = rows[ri], cols[ci]
        rl, cl = R["labels"], C["labels"]
        r_top, r_first, r_last = min(l["top"] for l in rl), min(l["cx"] for l in rl), max(l["cx"] for l in rl)
        c_right, c_low, c_high = max(l["x1"] for l in cl), max(l["cy"] for l in cl), min(l["cy"] for l in cl)
        left = [s for s in vs if c_right - 1 <= s[0] <= r_first + 3 and s[1] <= c_high + 3 and s[2] >= c_low - 3]
        bottom = [s for s in hs if c_low - 4 <= s[0] <= r_top + 1 and s[1] <= r_first + 3 and s[2] >= r_last - 3]
        if left and bottom:
            L = max(left, key=lambda s: (round(s[2] - s[1]), -s[0]))
            B = max(bottom, key=lambda s: (round(s[2] - s[1]), s[0]))
            bbox = (L[0], L[1], B[2], B[0])
        else:                                                    # no axis lines drawn: estimate from the labels
            sx = (r_last - r_first) / max(len(rl) - 1, 1)
            sy = (c_low - c_high) / max(len(cl) - 1, 1)
            bbox = (c_right + 3, c_high - sy / 2, r_last + sx / 2, r_top - 3)
        if bbox[2] - bbox[0] < 40 or bbox[3] - bbox[1] < 30:
            continue
        has_ticks = any(q[1] <= bbox[3] + 8 and q[2] >= bbox[3] - 8 for q in vs) or any(q[1] <= bbox[0] + 8 and q[2] >= bbox[0] - 8 for q in hs)
        if not (left and bottom) and not has_ticks:                 # numbers without any axis drawing: a table, not a plot
            continue

        tx = _major_ticks([q for q in vs if q[1] <= bbox[3] + 8 and q[2] >= bbox[3] - 8], bbox[0], bbox[2], bbox[3] - bbox[1])
        ty = _major_ticks([q for q in hs if q[1] <= bbox[0] + 8 and q[2] >= bbox[0] - 8], bbox[1], bbox[3], bbox[2] - bbox[0])
        sx, sy2 = _snap([l["cx"] for l in rl], tx), _snap([l["cy"] for l in cl], ty)
        plots.append(dict(bbox=bbox, xticks=[(p, l["v"]) for p, l in zip(sx, rl)], yticks=[(p, l["v"]) for p, l in zip(sy2, cl)],
                          log_x=R["kind"] == "log", log_y=C["kind"] == "log", xlabels=rl, ylabels=cl))
    plots.sort(key=lambda p: (round(p["bbox"][1] / 40), p["bbox"][0]))
    return plots


def _col(c):
    if c is None:
        return None
    if isinstance(c, (int, float)):
        c = (c,)
    try:
        return tuple(round(float(v), 2) for v in c)
    except TypeError:
        return None


def _verts(o):
    """Path vertices (Bezier end points only, control points ignored)."""
    out = []
    for op in o.get("path") or []:
        if op[0] in ("m", "l"):
            out.append(tuple(op[1]))
        elif op[0] in ("c", "v", "y"):
            out.append(tuple(op[-1]))
    return out or [tuple(p) for p in (o.get("pts") or [])]


def _text_right(words, xr, cy):
    """Words right next to a legend symbol ending at xr on the line at height cy."""
    cand = [w for w in words if 1.0 <= w["x0"] - xr <= 25 and w["top"] - 2 <= cy <= w["bottom"] + 2]
    if not cand:
        return None
    first = min(cand, key=lambda w: w["x0"])
    fy = (first["top"] + first["bottom"]) / 2
    row = sorted((w for w in words if abs((w["top"] + w["bottom"]) / 2 - fy) < 3 and w["x0"] >= first["x0"]),
                 key=lambda w: w["x0"])
    out, prev = [], None
    for w in row:
        if prev is not None and w["x0"] - prev["x1"] > 6:
            break
        out.append(w["text"]); prev = w
    return " ".join(out)


def _plot_groups(page, plot):
    """Data inside the plot frame -> ([Group in pixel units], notes)."""
    x0, t, x1, b = plot["bbox"]
    W, H, pad = x1 - x0, b - t, 1.5
    inbox = lambda p: x0 - pad <= p[0] <= x1 + pad and t - pad <= p[1] <= b + pad
    words = [w for w in page.extract_words(x_tolerance=1.5)
             if inbox(((w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2))]
    mk_list, samples, lines, names = [], [], {}, {}
    for kind, seq in (("line", page.lines), ("curve", page.curves), ("rect", page.rects)):
        for o in seq:
            if not (o["x1"] > x0 and o["x0"] < x1 and o["bottom"] > t and o["top"] < b):
                continue
            w, h = o["x1"] - o["x0"], o["bottom"] - o["top"]
            cx, cy = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
            if kind == "rect":
                if min(w, h) < 0.8 or max(w, h) > MAX_MARKER:
                    continue
                v = [(cx, cy)] * 4
            else:
                v = _verts(o)
            if kind != "line" and w <= MAX_MARKER and h <= MAX_MARKER:                       # marker
                if not inbox((cx, cy)):
                    continue
                key = ("m", round(w), round(h), len(v), bool(o.get("fill")),
                       _col(o.get("non_stroking_color") if o.get("fill") else o.get("stroking_color")))
                mk_list.append((key, cx, cy, o["x1"]))
                continue
            if kind == "rect" or (kind == "curve" and o.get("fill")):
                continue                                                                     # backgrounds, legend frames, filled areas
            key = ("l", _col(o.get("stroking_color")), str(o.get("dash")))
            if kind == "line":                                                               # tick / grid / axis line
                dx, dy = abs(v[-1][0] - v[0][0]), abs(v[-1][1] - v[0][1])
                if (dy < 0.6 and (dx <= 10 or dx >= 0.6 * W)) or (dx < 0.6 and (dy <= 10 or dy >= 0.6 * H)):
                    continue
            if h < 2 and 4 <= w <= 60:                                                       # flat and short: maybe a legend sample
                samples.append((key, o["x0"], o["x1"], cy, v, o))
                continue
            lines.setdefault(key, []).append((v, o))

    # legend: for each piece of text, the nearest symbol (marker or short line) just to its left names that series
    claimed_marks, claimed_samples = set(), set()
    for w in words:
        if any(o is not w and 0 < w["x0"] - o["x1"] <= 6 and abs((o["top"] + o["bottom"]) / 2 - (w["top"] + w["bottom"]) / 2) < 3
               for o in words):
            continue                                                                        # not the first word of its text
        wy0, wy1 = w["top"] - 2, w["bottom"] + 2
        best = None
        for mi, (key, cx, cy, x1m) in enumerate(mk_list):
            gap = w["x0"] - x1m
            if mi not in claimed_marks and 0 <= gap <= 25 and wy0 <= cy <= wy1 and (best is None or gap < best[0]):
                best = (gap, "m", mi)
        for si, (key, xa, xb, y, v, o) in enumerate(samples):
            gap = w["x0"] - xb
            if si not in claimed_samples and 0 <= gap <= 25 and wy0 <= y <= wy1 and (best is None or gap < best[0]):
                best = (gap, "s", si)
        if best is None:
            continue
        txt = _text_right(words, w["x0"] - 1.0, (w["top"] + w["bottom"]) / 2)
        if best[1] == "m":
            claimed_marks.add(best[2]); names.setdefault(mk_list[best[2]][0], txt)
        else:
            claimed_samples.add(best[2]); names.setdefault(samples[best[2]][0], txt)
            _, xa, xb, y, _, _ = samples[best[2]]
            for mi, (key, cx, cy, x1m) in enumerate(mk_list):                               # marker drawn on the sample
                if xa - 1 <= cx <= xb + 1 and abs(cy - y) < 2.0:
                    claimed_marks.add(mi); names.setdefault(key, txt)
    markers = {}
    for mi, (key, cx, cy, x1m) in enumerate(mk_list):
        if mi not in claimed_marks:
            markers.setdefault(key, []).append((cx, cy))
    for si, (key, xa, xb, y, v, o) in enumerate(samples):
        if si not in claimed_samples:
            lines.setdefault(key, []).append((v, o))

    for lk in [k for k in names if k[0] == "m" and k not in markers]:                       # legend colour != data colour
        same = [dk for dk in markers if dk[:5] == lk[:5] and dk not in names]                # (some PDFs lose marker colours)
        if len(same) == 1:
            names[same[0]] = names[lk]
    groups, n = [], 0
    mk_all = [p for pts in markers.values() for p in pts]
    marker_mode = len(mk_all) >= 3
    if marker_mode:
        for key, pts in markers.items():
            n += 1
            groups.append((key, [(x, y) for x, y in pts]))
    for key, objs in lines.items():
        segs = [v for v, _ in objs]
        if len(segs) >= 3 and all(len(v) == 2 for v in segs):                                # many 2-point pieces
            segs.sort(key=lambda v: min(v[0][0], v[1][0]))
            joined = sum(np.hypot(a[1][0] - c[0][0], a[1][1] - c[0][1]) < 0.5 for a, c in zip(segs, segs[1:]))
            if joined >= 0.7 * (len(segs) - 1):                                              # connected: a polyline
                pts = [segs[0][0]] + [v[1] for v in segs]
            else:                                                                            # dashes: centre of each
                pts = [((v[0][0] + v[1][0]) / 2, (v[0][1] + v[1][1]) / 2) for v in segs]
        elif len(objs) == 1:
            pts = list(objs[0][0])
        else:
            pts = []
            for v, o in sorted(objs, key=lambda vo: min(p[0] for p in vo[0])):
                pts += [p for p in v if not pts or p != pts[-1]]
        pts = [p for p in pts if inbox(p)]
        if len(pts) < 3:
            continue
        if marker_mode and sum(any(abs(p[0] - m[0]) < 1.5 and abs(p[1] - m[1]) < 1.5 for m in mk_all) for p in pts) >= 0.5 * len(pts):
            continue                                                                         # the line just joins the markers
        groups.append((key, pts))
    out = []
    for i, (key, pts) in enumerate(groups, 1):
        out.append(Group(names.get(key) or f"group{i}", [(round(x * K, 2), round(y * K, 2)) for x, y in pts]))
    notes = ("Data points = " + ("marker centres" if marker_mode else "vertices of the plotted lines")
             + ". Read generically from the PDF drawing (axes from tick labels); check the overlay.")
    return out, notes


def _plot_titles(page, plot):
    bx0, bt, bx1, bb = plot["bbox"]
    xl, yl = plot["xlabels"], plot["ylabels"]
    row_bottom = max(l["bottom"] for l in xl)
    xw = [w for w in page.extract_words(x_tolerance=1.5)
          if w["top"] >= row_bottom - 1 and w["top"] < row_bottom + 30 and bx0 - 5 < (w["x0"] + w["x1"]) / 2 < bx1 + 5
          and w.get("upright", True)]
    xw.sort(key=lambda w: (round(w["top"]), w["x0"]))
    xt = " ".join(w["text"] for w in xw)
    lx = min(l["x0"] for l in yl)
    ych = [c for c in page.chars if not c.get("upright", True) and lx - 45 < c["x0"] and c["x1"] <= lx + 1
           and bt - 15 < c["top"] < bb + 15]
    yt = "".join(c["text"] for c in sorted(ych, key=lambda c: -c["top"]))
    return xt, yt


def _digitize_generic(page, plot, source, page_index, label):
    bx0, bt, bx1, bb = plot["bbox"]
    xt, yt = sorted(plot["xticks"], key=lambda t: t[1]), sorted(plot["yticks"], key=lambda t: t[1])
    cal = Calibration(log_x=plot["log_x"], log_y=plot["log_y"])
    cal.points["min-x"] = [xt[0][1], xt[0][0] * K, bb * K]
    cal.points["max-x"] = [xt[-1][1], xt[-1][0] * K, bb * K]
    cal.points["min-y"] = [yt[0][1], bx0 * K, yt[0][0] * K]
    cal.points["max-y"] = [yt[-1][1], bx0 * K, yt[-1][0] * K]
    xtitle, ytitle = _plot_titles(page, plot)
    cal.unit_x, cal.unit_y = _unit(xtitle), _unit(ytitle)
    cal.title_x, cal.title_y = xtitle or "", ytitle or ""
    groups, notes = _plot_groups(page, plot)
    return Digitization(source=source, page=page_index + 1, label=label, calib=cal, groups=groups, notes=notes)


def figure_label(n):
    """Display label of a figure id: captioned figures are ints (Fig. 3), generic plots are strings (Plot 1)."""
    return f"Fig. {n}" if isinstance(n, int) else str(n)


def find_vector_figures(pdf_path, errors=None):
    """Figures that can be digitized automatically: [(figure id, page_index), ...].
    Captioned figures (int id) come first on each page, then other plots found by their axis labels ("Plot k").
    Problems met on the way are appended to `errors` (a list) instead of being hidden."""
    errors = errors if errors is not None else []
    out = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages):
            boxes = []
            try:
                if page.rects:
                    for n, f in _figure_on_page(page):
                        out.append((n, i)); boxes.append(f.box)
            except Exception as e:
                errors.append(f"page {i + 1}: caption search failed ({type(e).__name__}: {e})")
            try:
                k = 0
                for p in _generic_plots(page):
                    x0, t, x1, b = p["bbox"]
                    cx, cy = (x0 + x1) / 2, (t + b) / 2
                    if any(bx["x0"] <= cx <= bx["x1"] and bx["top"] <= cy <= bx["bottom"] for bx in boxes):
                        continue                                     # already listed under its caption
                    k += 1
                    out.append((f"Plot {k}", i))
            except Exception as e:
                errors.append(f"page {i + 1}: axis search failed ({type(e).__name__}: {e})")
    return out


_KNOWN_UNITS = re.compile(r"(?:[kMG]?Pa|kN|MN|mm|cm|µm|um|km|kg|mg|min|ms|°C|°F|kHz|MHz|Hz|kV|mV|mA|kJ|MJ|kW|MW|"
                          r"%|[kMG]?Pa\^?-?1|kN/m\^?[23²³]|g/cm\^?[3³]|mm/min|m/s\^?2?|1/s)")


def _unit(text):
    """Unit at the end of an axis title: 'Stress (kPa)', 'Stress [kPa]', 'Stress, kPa', 'Stress / kPa'; also what OCR
    makes of them ('Stress (kPa' with the bracket lost, 'Stress kPa' with the comma lost: known units only)."""
    text = unicodedata.normalize("NFKC", re.sub(r"\(cid:\d+\)", "", text)).strip()
    text = re.sub(r"^[\s|!:;'\"`_~.,]+|[\s|!:;'\"`_~.]+$", "", text)        # OCR junk from axis lines / ticks: 'kPa |'
    text = re.sub(r"(\S{2,})\s+[lIi1|]$", r"\1", text)                   # a lone stroke read as a letter: 'kPa l'
    for pat in (r"\(([^()]+)\)$", r"\[([^\[\]]+)\]$", r"(?:,|\s/)\s*([A-Za-z%°/³²µ^0-9·\-]+)$", r"\(([^()]{1,12})$"):
        m = re.search(pat, text)
        if m:
            return m.group(1).strip()
    last = text.split()[-1] if len(text.split()) >= 2 else ""
    return last if _KNOWN_UNITS.fullmatch(last) else ""


def _axis_titles(f):
    bx, pg = f.box, f.page
    xw = [w["text"] for w in pg.extract_words(x_tolerance=1.5)
          if bx["bottom"] + 10 < w["top"] < bx["bottom"] + 32 and bx["x0"] - 5 < w["x0"] < bx["x1"]
          and not core.NUM_RE.match(w["text"])]
    ych = [c for c in pg.chars if not c.get("upright", True) and bx["x0"] - 45 < c["x0"] < bx["x0"] - 3
           and bx["top"] - 10 < c["top"] < bx["bottom"] + 10]
    ytxt = "".join(c["text"] for c in sorted(ych, key=lambda c: -c["top"]))
    return " ".join(xw), ytxt


def _legend_names(f, n):
    """Text inside a small legend box under the plot, split into n names (if it divides evenly)."""
    bx, pg = f.box, f.page
    boxes = [r for r in pg.rects if 5 < r["height"] < 25 and r["width"] > 40
             and bx["bottom"] < r["top"] < bx["bottom"] + 60 and r["x0"] >= bx["x0"] - 40 and r["x1"] <= bx["x1"] + 40]
    for r in boxes:
        words = [w["text"] for w in pg.extract_words(x_tolerance=1.5)
                 if r["x0"] <= w["x0"] and w["x1"] <= r["x1"] and r["top"] - 2 <= w["top"] and w["bottom"] <= r["bottom"] + 2]
        if words and len(words) % n == 0:
            k = len(words) // n
            return [" ".join(words[i * k:(i + 1) * k]) for i in range(n)]
    return [f"group{i + 1}" for i in range(n)]


def _follows(p, marker_sets, tol=1.5):
    """True if every point of line p lies on the polyline through one marker group."""
    for mp in marker_sets:
        if len(mp) < 2:
            continue
        a, b = mp[:-1], mp[1:]
        ok = True
        for q in p:
            ab = b - a
            t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            if np.min(np.hypot(*(a + ab * t[:, None] - q).T)) > tol:
                ok = False
                break
        if ok:
            return True
    return False


def _auto_caption(pdf_path, page_index, fig_no):
    """Original reader: figure found through its 'Fig. N' caption + plot-frame rectangle."""
    with pdfplumber.open(str(pdf_path)) as pdf:
        hits = list(_figure_on_page(pdf.pages[page_index], fig_no))
        if not hits:
            raise ValueError(f"Fig. {fig_no} on page {page_index + 1} is not a vector figure that can be read automatically")
        f = hits[0][1]
        bx = f.box
        cal = Calibration(log_x=f.x.log, log_y=f.y.log)
        xt = sorted(f.x.ticks, key=lambda t: t[1])              # (position, value) sorted by value
        yt = sorted(f.y.ticks, key=lambda t: t[1])
        cal.points["min-x"] = [xt[0][1], xt[0][0] * K, bx["bottom"] * K]
        cal.points["max-x"] = [xt[-1][1], xt[-1][0] * K, bx["bottom"] * K]
        cal.points["min-y"] = [yt[0][1], bx["x0"] * K, yt[0][0] * K]
        cal.points["max-y"] = [yt[-1][1], bx["x0"] * K, yt[-1][0] * K]
        xtitle, ytitle = _axis_titles(f)
        cal.unit_x, cal.unit_y = _unit(xtitle), _unit(ytitle)
        cal.title_x, cal.title_y = xtitle or "", ytitle or ""

        groups, notes = [], ""
        mk = f.markers()
        inplot = [m for m in mk if m["in_plot"]]
        if len(inplot) >= 3:                                     # scatter / marker data
            legend = f.legend_for_markers(mk)
            for m in inplot:
                name = legend.get(m["shape"], m["shape"])
                g = next((g for g in groups if g.name == name), None) or Group(name)
                if g not in groups:
                    groups.append(g)
                g.points.append((round(m["x"] * K, 2), round(m["y"] * K, 2)))
            notes = "Data points = marker centres."
            notes += " Only marker series are read automatically; add other curves by clicking."
        else:                                                    # line data
            f.stroke_series(pad=-1.0)
            f.series_px = [p for p in f.series_px if len(p) >= 5]     # drop stray fragments
            names = _legend_names(f, len(f.series_px))
            for name, p in zip(names, f.series_px):
                groups.append(Group(name, [(round(x * K, 2), round(y * K, 2)) for x, y in p]))
            notes = "Data points = vertices of the plotted lines (dashes: centre of each dash)."
        return Digitization(source=Path(pdf_path).name, page=page_index + 1, label=f"Fig. {fig_no}",
                            calib=cal, groups=groups, notes=notes)


def auto_digitize(pdf_path, page_index, fig_no):
    """Digitize one figure from `find_vector_figures` ((id, page) pair): the caption reader first (int ids),
    then the generic axis-label reader (always for "Plot k" ids, and as a fallback for captioned figures)."""
    problems = []
    if isinstance(fig_no, int) and core is not None:
        try:
            d = _auto_caption(pdf_path, page_index, fig_no)
            if any(g.points for g in d.groups):
                return d
            problems.append("the caption reader found no data points")
        except Exception as e:
            problems.append(f"caption reader: {e}")
    with pdfplumber.open(str(pdf_path)) as pdf:
        page = pdf.pages[page_index]
        plots = _generic_plots(page)
        if not plots:
            raise ValueError(f"No plot with numeric axis labels found on page {page_index + 1}"
                             + (" (" + "; ".join(problems) + ")" if problems else "")
                             + ". The figure is probably a scanned/raster image: digitize it by clicking.")
        if isinstance(fig_no, str):
            m = re.search(r"\d+", fig_no)
            k = int(m.group()) - 1 if m else 0
            plot = plots[min(max(k, 0), len(plots) - 1)]
        else:                                                    # captioned figure: the plot just above its caption
            cap = next((m for m in page.search(FIG_RE, regex=True) if int(re.search(r"\d+", m["text"]).group()) == fig_no), None)
            above = [p for p in plots if cap is None or p["bbox"][3] <= cap["top"] + 40]
            plot = max(above or plots, key=lambda p: p["bbox"][3])
        d = _digitize_generic(page, plot, Path(pdf_path).name, page_index, figure_label(fig_no))
    if not any(g.points for g in d.groups):
        d.notes = "No data found automatically: add points by clicking. " + d.notes
    return d


# --------------------------------------------------------------------------- #
# Raster reader: PNG/JPG/scans, or a PDF page whose figure is only a picture.
# Computer vision finds the plot frame, gridlines and data (markers, else traced
# curves). Axis numbers are read by OCR when an engine is installed; otherwise the
# GUI asks for the four edge values.
# --------------------------------------------------------------------------- #
def _longest_run(v):
    d = np.diff(np.r_[0, v.astype(np.int8), 0]); idx = np.flatnonzero(d)
    s, e = idx[::2], idx[1::2]
    if not len(s):
        return 0, 0, 0
    k = int(np.argmax(e - s))
    return int(e[k] - s[k]), int(s[k]), int(e[k] - 1)


def _line_clusters(mask, axis, min_len):
    """Long straight lines: [(position, start, end)]; axis=1 -> horizontal lines, axis=0 -> vertical lines."""
    m = mask if axis == 1 else mask.T
    m = m | np.roll(m, 1, 1) | np.roll(m, -1, 1)                       # bridge 1-px gaps
    rows = [(y,) + _longest_run(m[y]) for y in range(m.shape[0])]
    rows = [r for r in rows if r[1] >= min_len]
    out, cur = [], []
    for r in rows:
        if cur and r[0] - cur[-1][0] > 2:
            out.append(cur); cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    res = []
    for c in out:
        best = max(c, key=lambda r: r[1])
        res.append((float(np.mean([r[0] for r in c])), best[2], best[3]))
    return res


def _find_frame(gray):
    """Plot frame (x0, y0, x1, y1) in pixel-index units: the largest rectangle of long lines (caption rules and
    page borders do not pair up), else an L-shaped pair of axes. Tries darker thresholds first."""
    H, W = gray.shape
    for thr in (150, 175, 195, 215):
        d = gray < thr
        hl = _line_clusters(d, 1, max(60, 0.25 * W)); vl = _line_clusters(d, 0, max(40, 0.25 * H))
        best = None
        for i, (ya, a0, b0) in enumerate(hl):
            for (yb, a1, b1) in hl[i + 1:]:
                if yb - ya < 40 or abs(a0 - a1) > 8 or abs(b0 - b1) > 8:
                    continue
                for j, (xa, c0, e0) in enumerate(vl):
                    for (xb, c1, e1) in vl[j + 1:]:
                        if xb - xa < 60 or abs(c0 - c1) > 8 or abs(e0 - e1) > 8:
                            continue
                        if abs(c0 - ya) > 10 or abs(e0 - yb) > 10 or abs(a0 - xa) > 10 or abs(b0 - xb) > 10:
                            continue
                        area = (yb - ya) * (xb - xa)
                        if best is None or area > best[0]:
                            best = (area, (xa, ya, xb, yb))
        if best:
            return best[1]
        for (x, ya, yb) in sorted(vl, key=lambda v: -(v[2] - v[1])):             # open axes: left + bottom only
            for (y, xa, xb) in sorted(hl, key=lambda h: -(h[2] - h[1])):
                if abs(yb - y) <= 8 and abs(xa - x) <= 8 and xb - xa > 60 and yb - ya > 40:
                    return (x, float(ya), float(xb), y)
    return None


def _box_sum(a, k):
    c = np.pad(a.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _opening(mask, k):
    """Binary opening with a k x k square (keeps blobs at least k wide: markers survive, thin lines vanish)."""
    er = _box_sum(mask, k) == k * k
    return _box_sum(np.pad(er, k - 1), k) > 0


def _dilate(mask, r):
    k = 2 * r + 1
    return _box_sum(np.pad(mask, r), k) > 0


def _label(mask):
    from collections import deque
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32); comps = []
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]:
            continue
        q = deque([(y, x)]); lab[y, x] = len(comps) + 1; pts = []
        while q:
            cy, cx = q.popleft(); pts.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = len(comps) + 1; q.append((ny, nx))
        comps.append(np.array(pts))
    return comps


def _label_image(mask):
    """Connected-component label image (8-connectivity)."""
    try:
        from scipy import ndimage
        return ndimage.label(mask, structure=np.ones((3, 3)))[0]
    except ImportError:
        lab = np.zeros(mask.shape, np.int32)
        for n, c in enumerate(_label(mask), 1):
            lab[c[:, 0], c[:, 1]] = n
        return lab


def _clusters_1d(flags):
    """Centres of runs of True in a 1-D boolean array."""
    idx = np.flatnonzero(np.diff(np.r_[0, flags.astype(np.int8), 0]))
    return [float((a + b - 1) / 2) for a, b in zip(idx[::2], idx[1::2])]


def _grid_lines(gray, frame):
    """Light-grey gridlines inside the frame: (x positions, y positions) in pixel-index units."""
    x0, y0, x1, y1 = (int(round(v)) for v in frame)
    inner = gray[y0 + 3:y1 - 2, x0 + 3:x1 - 2]
    light = (inner > 150) & (inner < 242)
    xs = [c + x0 + 3 for c in _clusters_1d(light.mean(0) > 0.5)]
    ys = [c + y0 + 3 for c in _clusters_1d(light.mean(1) > 0.5)]
    return xs, ys


def _tick_marks(gray, frame):
    """Tick marks on the left and bottom axes: (x positions, y positions) of short dark lines that stick out of the
    frame (or, if none stick out, into it). Pixel-index units."""
    x0, y0, x1, y1 = (int(round(v)) for v in frame)
    H, W = gray.shape
    dark = gray < 150

    def marks(band, along):
        return [c for c in _clusters_1d(band.all(along))] if band.size else []
    ys = marks(dark[y0 + 2:y1 - 1, max(0, x0 - 4):max(0, x0 - 1)], 1)          # outside, left of the frame
    if len(ys) < 3:
        ys = marks(dark[y0 + 2:y1 - 1, x0 + 2:x0 + 5], 1)                        # inside
    xs = marks(dark[min(H, y1 + 2):min(H, y1 + 5), x0 + 2:x1 - 1], 0)            # outside, below the frame
    if len(xs) < 3:
        xs = marks(dark[y1 - 4:y1 - 1, x0 + 2:x1 - 1], 0)
    return [c + x0 + 2 for c in xs], [c + y0 + 2 for c in ys]


def _scale_evidence(edges, grid, ticks):
    """What the drawing says about an axis, independent of its numbers: 'log' (spacing shrinks within decades),
    'lin' (evenly spaced ticks or gridlines), or None (not enough to tell)."""
    for marks in (ticks, grid):
        p = np.array(sorted(set(int(round(m)) for m in marks)))
        if len(p) < 5:
            continue
        s = np.diff(p).astype(float)
        s = s[s > 1]
        if len(s) < 4:
            continue
        even = float(np.mean(np.abs(s - np.median(s)) <= max(1.5, 0.1 * np.median(s))))
        if even >= 0.75:
            return "lin"
        shrink = int(np.sum(s[1:] < 0.92 * s[:-1])) + int(np.sum(s[:-1] < 0.92 * s[1:]))  # runs of shrinking gaps
        if even < 0.5 and len(p) >= 6 and shrink >= 3:
            return "log"
    return None


def _looks_log(edges, grid):
    """Gridline spacing that shrinks within each decade (non-uniform) means a log axis."""
    p = np.array(sorted(set([edges[0], edges[1]] + list(grid))))
    if len(p) < 5:
        return False
    s = np.diff(p)
    return float(np.std(s) / np.mean(s)) > 0.3


def _rdp(pts, eps):
    """Ramer-Douglas-Peucker polyline simplification."""
    pts = np.asarray(pts, float)
    keep = np.zeros(len(pts), bool); keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = pts[a], pts[b]; d = q - p; n = np.hypot(*d)
        seg = pts[a + 1:b]
        dist = np.hypot(*(seg - p).T) if n < 1e-9 else np.abs(d[0] * (seg[:, 1] - p[1]) - d[1] * (seg[:, 0] - p[0])) / n
        i = int(np.argmax(dist))
        if dist[i] > eps:
            keep[a + 1 + i] = True; stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return pts[keep]


def _color_class(rgb):
    r, g, b = (float(v) for v in rgb)
    if max(r, g, b) - min(r, g, b) < 50:
        return "k"
    import colorsys
    h, _, _ = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    return f"h{int(h * 12) % 12}"


def _markers(ink, rgb, frame):
    """Data markers inside the frame (frame line included, so points sitting on an axis are found):
    [{cx, cy, w, h, area, asym, fill, color}] in pixel-index units. Detected per colour so overlapping markers of
    different series stay separate."""
    H, W = ink.shape
    x0, y0, x1, y1 = (int(round(v)) for v in frame)
    sl = (slice(max(0, y0 - 1), min(H, y1 + 2)), slice(max(0, x0 - 1), min(W, x1 + 2)))
    sub = np.zeros_like(ink)
    sub[sl] = ink[sl]
    cmap = _color_map(rgb)
    k = 3 if max(H, W) <= 1200 else 5 if max(H, W) <= 2400 else 7
    limit = 0.12 * min(x1 - x0, y1 - y0)
    out = []
    for c in np.unique(cmap[sub]):
        for comp in _label(_opening(sub & (cmap == c), k)):
            ys, xs = comp[:, 0], comp[:, 1]
            w, h = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
            on_frame = xs.min() <= x0 + 1.5 or xs.max() >= x1 - 1.5 or ys.min() <= y0 + 1.5 or ys.max() >= y1 - 1.5
            if max(w, h) > limit or max(w, h) / max(min(w, h), 1) > (4.0 if on_frame else 2.2):
                continue
            t, b = ys < ys.min() + h / 3, ys > ys.max() - h / 3
            out.append(dict(cx=(xs.min() + xs.max()) / 2, cy=(ys.min() + ys.max()) / 2, w=w, h=h, area=len(comp),
                            asym=float((b.sum() - t.sum()) / len(comp)), fill=len(comp) / (w * h), color=f"c{int(c)}"))
    if out:
        med = float(np.median([m["area"] for m in out]))
        out = [m for m in out if m["area"] >= 0.3 * med]
        tw, th = float(np.median([m["w"] for m in out])), float(np.median([m["h"] for m in out]))
        for m in out:                                                  # a marker clipped by the frame: its centre is on the frame line
            hw, hh = m["w"] / 2, m["h"] / 2
            m["clipped"] = bool((m["w"] < 0.9 * tw or m["h"] < 0.9 * th) and (
                m["cx"] - hw <= x0 + 1.5 or m["cx"] + hw >= x1 - 1.5 or m["cy"] - hh <= y0 + 1.5 or m["cy"] + hh >= y1 - 1.5))
            if m["w"] < 0.9 * tw:
                if m["cx"] - hw <= x0 + 1.5:
                    m["cx"] = float(x0)
                elif m["cx"] + hw >= x1 - 1.5:
                    m["cx"] = float(x1)
            if m["h"] < 0.9 * th:
                if m["cy"] - hh <= y0 + 1.5:
                    m["cy"] = float(y0)
                elif m["cy"] + hh >= y1 - 1.5:
                    m["cy"] = float(y1)
    return out


def _marker_groups(markers, ink, frame=None):
    """Group markers into series: markers joined by drawn lines form one ordered chain; the rest (a scatter without
    lines) are grouped by colour and shape. Returns a list of lists of markers."""
    n = len(markers)
    if n == 0:
        return []
    P = np.array([[m["cx"], m["cy"]] for m in markers])
    H, W = ink.shape

    def link(r_dil):
        """Edges between markers joined by a drawn line: cut the markers out of the (gap-bridged) ink, then every
        leftover line segment that ends at exactly two markers links those two."""
        rad = [max(m["w"], m["h"]) / 2 + 2 + r_dil for m in markers]       # marker body + dilation fringe
        seg = _dilate(ink, r_dil)
        if frame is not None:                                          # the frame lines are not data lines
            fx0, fy0, fx1, fy1 = (int(round(v)) for v in frame); b = 1 + r_dil
            seg[:, max(0, fx0 - b):fx0 + b + 1] = False; seg[:, max(0, fx1 - b):fx1 + b + 1] = False
            seg[max(0, fy0 - b):fy0 + b + 1, :] = False; seg[max(0, fy1 - b):fy1 + b + 1, :] = False
        for (cx, cy), r in zip(P, rad):
            ya, yb, xa, xb = max(0, int(cy - r) - 1), min(H, int(cy + r) + 2), max(0, int(cx - r) - 1), min(W, int(cx + r) + 2)
            yy, xx = np.mgrid[ya:yb, xa:xb]
            seg[ya:yb, xa:xb][(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = False
        lab = _label_image(seg)
        touch = {}
        for i, ((cx, cy), r) in enumerate(zip(P, rad)):
            R = r + 3; ya, yb, xa, xb = max(0, int(cy - R)), min(H, int(cy + R) + 1), max(0, int(cx - R)), min(W, int(cx + R) + 1)
            yy, xx = np.mgrid[ya:yb, xa:xb]
            dd = (yy - cy) ** 2 + (xx - cx) ** 2
            for l in np.unique(lab[ya:yb, xa:xb][(dd > r * r) & (dd <= R * R)]):
                if l:
                    touch.setdefault(int(l), set()).add(i)
        def compat(i, j):                                              # could one line join these two markers?
            a, b = markers[i], markers[j]
            return a["color"] == b["color"] and (a.get("clipped") or b.get("clipped") or (
                max(a["area"], b["area"]) <= 1.6 * min(a["area"], b["area"])
                and abs(a["w"] - b["w"]) <= 2.5 and abs(a["h"] - b["h"]) <= 2.5))
        found = set()
        for v in touch.values():                                       # a crossing merges lines: split by marker shape first
            v = sorted(v); left = set(v)
            while left:
                comp, stack = set(), [min(left)]
                while stack:
                    u = stack.pop()
                    if u in comp:
                        continue
                    comp.add(u); stack += [w for w in v if w not in comp and compat(u, w)]
                left -= comp
                if len(comp) == 2:
                    found.add(tuple(sorted(comp)))
        return found

    edges = link(2)                                                   # tight links are authoritative
    deg = {i: sum(i in e for e in edges) for i in range(n)}
    for r_dil in (4, 6):                                              # wider bridging (dashed lines): only fill free line ends
        if len({k for e in edges for k in e}) >= 0.9 * n:
            break
        for e in sorted(link(r_dil) - edges):
            if deg[e[0]] < 2 and deg[e[1]] < 2:
                edges.add(e); deg[e[0]] += 1; deg[e[1]] += 1
    adj = {i: set() for i in range(n)}
    for i, j in edges:
        adj[i].add(j); adj[j].add(i)
    seen, groups, singles = set(), [], []
    for s in range(n):
        if s in seen:
            continue
        comp, stack = [], [s]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u); comp.append(u); stack += list(adj[u])
        if len(comp) == 1:
            singles.append(comp[0]); continue
        ends = [u for u in comp if len(adj[u]) == 1]
        if (len(ends) == 2 and all(len(adj[u]) <= 2 for u in comp)) or all(len(adj[u]) == 2 for u in comp):
            cur = min(ends or comp, key=lambda u: P[u][0]); order, prev = [], None
            while cur is not None:                                    # walk the chain
                order.append(cur)
                nxt = [v for v in adj[cur] if v != prev and v not in order]
                prev, cur = cur, (nxt[0] if nxt else None)
        else:
            order = sorted(comp, key=lambda u: P[u][0])
        groups.append([markers[u] for u in order])
    def key(m):                                                       # colour + coarse shape; triangles only when clearly pointy
        fc = "sq" if m["fill"] > 0.9 else "round" if m["fill"] > 0.72 else "pointy"
        return (m["color"], fc, (0 if abs(m["asym"]) < 0.12 else (1 if m["asym"] > 0 else -1)) if fc == "pointy" else 0)
    by = {}
    for u in singles:
        by.setdefault(key(markers[u]), []).append(markers[u])
    for k in [k for k, v in by.items() if len(v) < 3]:                 # stray shapes (overlapped / clipped markers) join the main group
        same = [k2 for k2 in by if k2 != k and k2[0] == k[0] and len(by[k2]) >= 3]
        if same:
            by[max(same, key=lambda k2: len(by[k2]))] += by.pop(k)
    groups += [sorted(g, key=lambda m: m["cx"]) for g in by.values()]
    groups.sort(key=lambda g: (min(m["cx"] for m in g), min(m["cy"] for m in g)))
    return groups


def _color_map(rgb):
    """Per-pixel colour class: -1 for grey/black, else hue bucket 0..11 (vectorised)."""
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    mx, mn = rgb.max(2).astype(float), rgb.min(2).astype(float)
    d = mx - mn
    h = np.zeros(mx.shape); nz = d > 0
    rc = nz & (mx == r); gc = nz & (mx == g) & ~rc; bc = nz & ~rc & ~gc
    h[rc] = ((g - b)[rc] / d[rc]) % 6; h[gc] = (b - r)[gc] / d[gc] + 2; h[bc] = (r - g)[bc] / d[bc] + 4
    cls = (h / 6 * 12 + 0.5).astype(int) % 12                          # bins centred on red, yellow, green ... (no wrap split)
    cls[d < 50] = -1
    return cls


def _trace_curves(ink, rgb, frame):
    """Curves without markers: follow ink runs column by column, per colour; returns [[(x, y), ...]] simplified."""
    x0, y0, x1, y1 = (int(round(v)) for v in frame)
    W, H = x1 - x0, y1 - y0
    xa, ya, xb, yb = x0, y0, x1 + 1, y1 + 1                              # frame included: curves run into the axes
    cmap = _color_map(rgb)
    out = []
    tol, gap_max, min_len = max(3.0, 0.012 * H), max(12, int(0.02 * W)), 0.1 * W
    for c in np.unique(cmap[ya:yb, xa:xb][ink[ya:yb, xa:xb]]):
        m = ink & (cmap == c)
        tracks = []
        for x in range(xa, xb):
            idx = np.flatnonzero(np.diff(np.r_[0, m[ya:yb, x].astype(np.int8), 0]))
            runs = [((a + b - 1) / 2 + ya) for a, b in zip(idx[::2], idx[1::2]) if b - a <= 0.25 * H]
            free = [t for t in tracks if x - t["x"] <= gap_max]
            for cy in sorted(runs):
                best = min(free, key=lambda t: abs(t["y"] - cy), default=None)
                if best is not None and abs(best["y"] - cy) <= tol + 0.6 * (x - best["x"]):
                    best["pts"].append((x, cy)); best["x"], best["y"] = x, cy; free.remove(best)
                else:
                    tracks.append(dict(pts=[(x, cy)], x=x, y=cy))
        for t in tracks:
            p = np.array(t["pts"])
            if p[-1, 0] - p[0, 0] < min_len:
                continue
            if np.all(np.abs(p[:, 1] - y0) <= 2) or np.all(np.abs(p[:, 1] - y1) <= 2):
                continue                                                      # just a frame line
            out.append(_rdp(p, 1.0))
    out.sort(key=lambda p: (p[0][0], p[0][1]))
    return out


# ---- optional OCR -----------------------------------------------------------
_RAPID = _EASY = None                                             # OCR engines, created on first use


def _rapid_engine():
    """RapidOCR engine (package rapidocr-onnxruntime, or its successor rapidocr), created once. ImportError if neither."""
    global _RAPID
    if _RAPID is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            from rapidocr import RapidOCR                         # rapidocr >= 2 (same models, new package name)
        _RAPID = RapidOCR()                                       # model loading is slow: once per session
    return _RAPID


def _rapid_run(arr, det=True):
    """Run RapidOCR on an RGB array -> [(box or None, text, score)]. det=False: recognition only, the whole array is
    read as one line of text (no text detection, which misses lone small glyphs such as a '0' tick label)."""
    eng = _rapid_engine()
    out = eng(arr) if det else eng(arr, use_det=False, use_cls=False, use_rec=True)
    if hasattr(out, "txts"):                                      # rapidocr >= 2: result object
        txts = list(out.txts or [])
        boxes = list(out.boxes) if getattr(out, "boxes", None) is not None else [None] * len(txts)
        scores = list(out.scores) if getattr(out, "scores", None) is not None else [1.0] * len(txts)
        return list(zip(boxes, txts, scores))
    res = out[0] if isinstance(out, tuple) else out               # rapidocr-onnxruntime: (result, elapsed)
    items = []
    for r in res or []:
        if len(r) >= 3:
            items.append((r[0], r[1], float(r[2])))
        elif len(r) == 2:                                         # recognition only: [text, score]
            items.append((None, r[0], float(r[1])))
    return items


def _clean_text(t):
    """OCR text with full-width forms made ASCII ('（kPa）' -> '(kPa)', '０．６４' -> '0.64', '，' -> ',')."""
    return unicodedata.normalize("NFKC", str(t)).strip()


def _ocr_line(img, thr=0, keep_spaces=False):
    """Read a crop holding ONE label with RapidOCR recognition only (no detection) -> text, or None if RapidOCR is
    not installed or the reading is unsure. Spaces are removed ('0. 64' is one number)."""
    try:
        _rapid_engine()
    except ImportError:
        return None
    pad = 6
    g = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (255, 255, 255))
    g.paste(img.convert("RGB"), (pad, pad))
    if thr:
        g = g.convert("L").point(lambda v: 0 if v < thr else 255).convert("RGB")
    if g.height < 32:                                             # the recogniser works at 48 px line height
        k = 48 / g.height
        g = g.resize((max(1, round(g.width * k)), 48), Image.LANCZOS)
    try:
        got = _rapid_run(np.array(g), det=False)
    except Exception:
        return None
    got = [(t, sc) for _, t, sc in got if str(t).strip()]
    if not got or max(sc for _, sc in got) < 0.5:
        return None
    text = " ".join(_clean_text(t) for t, _ in got)
    return text if keep_spaces else text.replace(" ", "")


def _ocr_words(img, digits=False, thr=0):
    """Words found in a PIL image by whichever OCR engine is installed: [{text, x0, x1, top, bottom}].
    Engines tried: rapidocr-onnxruntime, easyocr, pytesseract (needs the tesseract program).
    Raises RuntimeError if none is available."""
    lines = []                                                    # (text, x0, x1, top, bottom)
    # neural engines (RapidOCR, EasyOCR) miss small text and glyphs touching the edge of a tight crop:
    # give them a white margin, enlarge small crops, and binarise when asked (drops light gridlines)
    pad = 16
    sc = int(max(1, min(4, round(500 / max(1, min(img.width, img.height))))))
    sc = max(1, min(sc, int((4e6 / max(1, img.width * img.height)) ** 0.5)))
    g = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (255, 255, 255))
    g.paste(img.convert("RGB"), (pad, pad))
    if thr:
        g = g.convert("L").point(lambda v: 0 if v < thr else 255).convert("RGB")
    arr = np.array(g.resize((g.width * sc, g.height * sc), Image.LANCZOS) if sc > 1 else g)

    def back(box):
        xs, ys = [p[0] / sc - pad for p in box], [p[1] / sc - pad for p in box]
        return min(xs), max(xs), min(ys), max(ys)
    try:
        for box, text, _s in _rapid_run(arr):
            if box is not None:
                lines.append((text, *back(box)))
    except ImportError:
        try:
            import easyocr
            global _EASY
            if _EASY is None:
                _EASY = easyocr.Reader(["en"], gpu=False, verbose=False)
            for box, text, _s in _EASY.readtext(arr):
                lines.append((text, *back(box)))
        except ImportError:
            try:
                import pytesseract
                sc = 3
                pad = 12                                                                            # tesseract drops glyphs touching the edge
                g = Image.new("L", (img.width + 2 * pad, img.height + 2 * pad), 255)
                g.paste(img.convert("L"), (pad, pad))
                if thr:
                    g = g.point(lambda v: 0 if v < thr else 255)                                    # drops light gridlines
                big = g.resize((g.width * sc, g.height * sc), Image.LANCZOS)                        # tesseract likes bigger text
                cfg = "--psm 6 -c tessedit_char_whitelist=0123456789.-+eE−" if digits else "--psm 11"
                dat = pytesseract.image_to_data(big, config=cfg, output_type=pytesseract.Output.DICT)
                for t, l, tp, w, h, cf in zip(dat["text"], dat["left"], dat["top"], dat["width"], dat["height"], dat["conf"]):
                    if t.strip() and float(cf) >= 0:
                        lines.append((t, l / sc - pad, (l + w) / sc - pad, tp / sc - pad, (tp + h) / sc - pad))
            except ImportError:
                raise RuntimeError("no OCR engine installed (pip install rapidocr-onnxruntime)") from None
    out = []
    for text, x0, x1, top, bot in lines:                          # split multi-word lines proportionally
        text = _clean_text(text)
        toks = text.split()
        if len(toks) <= 1:
            out.append(dict(text=text.strip(), x0=x0, x1=x1, top=top, bottom=bot)); continue
        n, pos = len(text), 0
        for tk in toks:
            i = text.index(tk, pos); pos = i + len(tk)
            out.append(dict(text=tk, x0=x0 + (x1 - x0) * i / n, x1=x0 + (x1 - x0) * pos / n, top=top, bottom=bot))
    return out


def _ocr_num(t):
    t = t.strip()
    m = re.fullmatch(r"10\^([-\u2212]?\d{1,2})", t)
    if m:
        return 10.0 ** int(m.group(1).replace("\u2212", "-"))
    if re.fullmatch(r"[-\u2212\u2013+]?[\dOolI.,]+", t):
        t = t.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"}))
        if re.fullmatch(r"[-\u2212\u2013+]?\d+,\d{1,2}", t):
            t = t.replace(",", ".")
    return _to_num(t)


def _ink_clusters(flags, gap):
    """Runs of True separated by at least `gap` False values: [(start, end)] (end exclusive)."""
    idx = np.flatnonzero(flags)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > gap)
    starts = np.r_[idx[0], idx[cuts + 1]]; ends = np.r_[idx[cuts] + 1, idx[-1] + 1]
    return list(zip(starts.tolist(), ends.tolist()))


def _ocr_strips(img, frame):
    """OCR where the axis numbers are: a strip below and a strip left of the frame, trimmed (by ink projection) to the
    tick-label block so axis titles and tick marks stay out; numeric characters only. Each strip is read twice (plain /
    binarised); the caller keeps whichever pass gives the longer consistent axis.
    Returns {"x": [word lists], "y": [word lists], "x_bottom": y below the labels, "y_left": x left of the labels}."""
    x0, y0, x1, y1 = (int(round(v)) for v in frame)
    W, H = img.size
    gray = np.array(img.convert("L"))
    gap = 6                                                              # skip the tick marks hugging the frame
    xs0, xs1 = max(0, x0 - 11), min(W, x1 + 40)                         # not further left: the y-axis labels live there
    ya, yb = min(H - 1, y1 + gap), min(H, y1 + max(60, int(0.25 * (y1 - y0))))
    yl0, yl1, yt, yw = max(0, x0 - max(90, int(0.25 * (x1 - x0)))), max(1, x0 - gap), max(0, y0 - 12), min(H, y1 + 12)
    def ticks(block, along):
        """True if this ink block is only tick marks: thin lines (at most 3 px across), no glyphs."""
        runs = _ink_clusters(block.any(along), 1)
        return bool(runs) and max(b - a for a, b in runs) <= 3

    ytop, ybot = ya, yb                                                   # x labels: first sizeable ink band below the frame
    for a, b in _ink_clusters((gray[ya:yb, xs0:xs1] < 150).any(1), 1):     # gap 1: the axis title is a separate band
        if b - a >= 5 and not ticks(gray[ya + a:ya + b, xs0:xs1] < 150, 0):
            ytop, ybot = ya + max(0, a - 2), ya + b + 2; break
    if ytop != ya:                                                        # the first x label is centred on the axis: widen
        xs0 = max(0, x0 - max(40, int(0.08 * (x1 - x0))))                 # to the left inside the label band only, or a
                                                                          # wide label ('0.00') is clipped and misplaced
    xleft, xright = yl0, yl1                                              # y labels: ink block nearest the frame
    yink = gray[yt:yw, yl0:yl1] < 150
    yink[yink.mean(1) > 0.6] = False                                      # a border / axis line across the strip would
                                                                          # merge the labels and the title into one block
    cl = [c for c in _ink_clusters(yink.any(0), 1)
          if not ticks(yink[:, c[0]:c[1]], 1)]
    if cl:
        # The label block grows leftwards from the strip nearest the frame, but only with strips whose ink sits in the
        # same rows as the labels already in it (pieces of '0. 64', '100'). A rotated axis title is one long run over
        # the blank rows between labels, so it stays out even when it is only 1-3 px away.
        blk0, blk1 = cl[-1]
        rows = yink[:, blk0:blk1].any(1)
        for c0, c1 in reversed(cl[:-1]):
            r = yink[:, c0:c1].any(1)
            if blk0 - c1 > 12 or not r.any() or (r & rows).sum() / r.sum() < 0.7:
                break
            blk0, rows = c0, rows | r
        xleft = yl0 + max(0, blk0 - 2)
        xright = min(yl1, yl0 + blk1 + 2)
    boxes = {"x": (xs0, ytop, xs1, ybot), "y": (xleft, yt, xright, yw)}
    res = {"x_bottom": ybot, "y_left": xleft, "x_found": ytop != ya, "y_found": bool(cl)}

    def shift(ws, ox, oy):
        return [dict(w, x0=w["x0"] + ox, x1=w["x1"] + ox, top=w["top"] + oy, bottom=w["bottom"] + oy) for w in ws]

    def pieces(box, ax):
        """One crop per tick label (ink separated by clear gaps), so labels are never read as one long number."""
        bx0, by0, bx1, by1 = box
        ink = gray[by0:by1, bx0:bx1] < 150
        th = by1 - by0 if ax == "x" else max([b - a for a, b in _ink_clusters(ink.any(1), 1)] or [10])
        runs = _ink_clusters(ink.any(0), max(3, int(0.45 * th))) if ax == "x" else _ink_clusters(ink.any(1), max(2, int(0.2 * th)))
        out = []
        for a, b in runs:
            sub = ink[:, a:b] if ax == "x" else ink[a:b, :]
            if not sub.any():
                continue
            if ax == "x":
                c = (bx0 + a - 2, by0, bx0 + b + 2, by1)
            else:
                cols = np.flatnonzero(sub.any(0))
                left = bx0 + cols[0]
                ra, rb = by0 + a, by0 + b                    # a long label ('100') can reach left of the label block
                k, blank = left - 1, 0                       # (into the columns the axis title also uses): follow its
                while k >= 0 and left - k <= 2 * th + 4:     # ink leftwards while that ink stays within the label's
                    if (gray[ra:rb, k] < 150).any():         # own rows; title ink runs on above / below them
                        if (gray[max(0, ra - 6):ra, k] < 150).any() or (gray[rb:min(H, rb + 6), k] < 150).any():
                            break
                        left, blank = k, 0
                    else:
                        blank += 1
                        if blank > 3:
                            break
                    k -= 1
                c = (left - 2, by0 + a - 2, bx0 + cols[-1] + 3, by0 + b + 2)
            out.append(tuple(int(v) for v in (max(0, c[0]), max(0, c[1]), min(W, c[2]), min(H, c[3]))))
        return out

    for ax, box in boxes.items():
        res[ax] = []
        if box[2] - box[0] > 5 and box[3] - box[1] > 5:
            parts = pieces(box, ax)
            for thr in (0, 150):
                ws = []
                for c in parts:
                    got = _ocr_words(img.crop(c), digits=True, thr=thr)
                    if got:                                               # a crop holds one label: join its fragments
                        got = sorted(got, key=lambda w: w["x0"])
                        ws.append(dict(text="".join(w["text"] for w in got), x0=c[0] + min(w["x0"] for w in got),
                                       x1=c[0] + max(w["x1"] for w in got), top=c[1] + min(w["top"] for w in got),
                                       bottom=c[1] + max(w["bottom"] for w in got)))
                if ws:
                    res[ax].append(ws)
                rec = []                                              # RapidOCR, recognition only, one crop per label
                for c in parts:
                    t = _ocr_line(img.crop(c), thr=thr)
                    if t and any(ch.isdigit() for ch in t):
                        rec.append(dict(text=t, x0=c[0] + 2, x1=c[2] - 2, top=c[1] + 2, bottom=c[3] - 2))
                if rec:
                    res[ax].append(rec)
                res[ax].append(shift(_ocr_words(img.crop(box), digits=True, thr=thr), box[0], box[1]))
    return res


def _ocr_title(img, box, rotate=False):
    """Text of an axis title in the given pixel box (rotated strips are turned upright first)."""
    box = tuple(int(v) for v in box)
    if box[2] - box[0] < 5 or box[3] - box[1] < 5:
        return ""
    crop = img.crop(box)
    if rotate:
        crop = crop.rotate(-90, expand=True)
    ws = [w for w in _ocr_words(crop) if _ocr_num(w["text"]) is None]
    lines = []
    for w in sorted(ws, key=lambda w: (w["top"] + w["bottom"]) / 2):          # text lines by vertical centre, words left to right
        cy, h = (w["top"] + w["bottom"]) / 2, w["bottom"] - w["top"]
        if lines and abs(cy - lines[-1][0]) < 0.6 * max(h, 8):
            lines[-1][1].append(w)
        else:
            lines.append([cy, [w]])
    return " ".join(w["text"] for _, l in lines for w in sorted(l, key=lambda w: w["x0"]))


def _title_boxes(gray, frame, axis, edge, found, n=3):
    """Candidate boxes for an axis title, nearest the axis first: tight boxes around the ink bands (text lines) beyond
    the tick labels. x: rows below the labels; y: columns left of the labels. `edge` is the label block's outer edge
    (x_bottom / y_left); if the labels were not found (`found` False) the band search starts at the frame, and the
    first band is then usually the tick labels themselves, which the reader drops because it is only numbers."""
    x0, y0, x1, y1 = (int(round(v)) for v in frame)
    H, W = gray.shape
    if axis == "x":
        c0, c1 = max(0, x0 - int(0.15 * (x1 - x0))), min(W, x1 + int(0.15 * (x1 - x0)))
        r0 = (int(edge) + 1) if found else min(H - 1, y1 + 4)
        r1 = min(H, r0 + max(120, int(0.45 * (y1 - y0))))
        ink = gray[r0:r1, c0:c1] < 150
        ink[:, ink.mean(0) > 0.6] = False                                  # frame / border columns
        ink[ink.mean(1) > 0.6] = False                                     # rules across the strip (caption lines)
        out = []
        for a, b in _ink_clusters(ink.any(1), 2):
            if b - a < 5 or b - a > 70:
                continue
            cols = np.flatnonzero(ink[a:b].any(0))
            if len(cols) and cols[-1] - cols[0] >= 2 * (b - a):            # a line of text is wide, not tall
                out.append((c0 + max(0, cols[0] - 6), r0 + max(0, a - 4), c0 + min(c1 - c0, cols[-1] + 7), r0 + min(r1 - r0, b + 4)))
            if len(out) >= n:
                break
        return out
    r0, r1 = max(0, y0 - int(0.15 * (y1 - y0))), min(H, y1 + int(0.15 * (y1 - y0)))
    c1 = int(edge) - 1 if found else max(1, x0 - 4)
    if c1 < 5:
        return []
    ink = gray[r0:r1, 0:c1] < 150
    ink[ink.mean(1) > 0.6] = False
    ink[:, ink.mean(0) > 0.6] = False
    out = []
    for a, b in reversed(_ink_clusters(ink.any(0), 2)):                     # nearest the labels first
        if b - a < 5 or b - a > 70:
            continue
        rows = np.flatnonzero(ink[:, a:b].any(1))
        if len(rows) and rows[-1] - rows[0] >= 2 * (b - a):
            out.append((max(0, a - 4), r0 + max(0, rows[0] - 6), min(c1, b + 4), r0 + min(r1 - r0, rows[-1] + 7)))
        if len(out) >= n:
            break
    return out


def _read_title(img, frame, axis, edge, found):
    """Axis title text, read from tight crops around the title's own ink with every available reading (text detection,
    RapidOCR single-line recognition, and for y both turning directions); the first reading that holds a unit wins,
    else the reading with the most letters. Tick-label rows (only numbers) are skipped."""
    gray = np.array(img.convert("L")).astype(float)
    best, best_score = "", 0
    for box in _title_boxes(gray, frame, axis, edge, found):
        crop = img.crop(box)
        views = [crop] if axis == "x" else [crop.rotate(-90, expand=True), crop.rotate(90, expand=True)]
        for k, v in enumerate(views):
            texts = []
            try:
                texts.append(_ocr_title(v, (0, 0, v.width, v.height)))
            except Exception:
                pass
            t = _ocr_line(v, keep_spaces=True)
            if t:
                texts.append(t)
            for t in texts:
                t = _clean_text(t)
                letters = sum(ch.isalpha() for ch in t)
                if letters < 2:                                          # tick numbers, not a title
                    continue
                if _unit(t) and k == 0:
                    return t
                score = letters - (5 if k else 0)                        # text the other way up: only if nothing else
                if _unit(t) and score > 0:
                    score += 100
                if score > best_score:
                    best, best_score = t, score
    return best


def _merge_ocr_fragments(words):
    """'0.' + '52' (or '-' + '5') printed with a gap are one number: join fragments on the same text line."""
    lines = []
    for w in sorted(words, key=lambda w: (w["top"] + w["bottom"]) / 2):
        cy, h = (w["top"] + w["bottom"]) / 2, w["bottom"] - w["top"]
        if lines and abs(cy - lines[-1][0]) < 0.7 * max(h, 8):
            lines[-1][1].append(w)
        else:
            lines.append([cy, [w]])
    out = []
    for _, ws in lines:
        merged = []
        for w in sorted(ws, key=lambda w: w["x0"]):
            p = merged[-1] if merged else None
            h = w["bottom"] - w["top"]
            if (p is not None and p["text"] == "10" and re.fullmatch(r"[-\u2212]?\d{1,2}", w["text"])      # 10 with a superscript
                    and 0 <= w["x0"] - p["x1"] <= 0.8 * (p["bottom"] - p["top"]) and h < 0.9 * (p["bottom"] - p["top"])):
                merged[-1] = dict(text="10^" + w["text"].replace("\u2212", "-"), x0=p["x0"], x1=w["x1"],
                                  top=min(p["top"], w["top"]), bottom=max(p["bottom"], w["bottom"]))
            elif (p is not None and 0 <= w["x0"] - p["x1"] <= 1.5 * h and re.search(r"\d[.,]$|^[-\u2212\u2013]$", p["text"])
                    and re.match(r"^\d", w["text"])):
                merged[-1] = dict(text=p["text"] + w["text"], x0=p["x0"], x1=w["x1"],
                                  top=min(p["top"], w["top"]), bottom=max(p["bottom"], w["bottom"]))
            else:
                merged.append(dict(w))
        out += merged
    return out


def _axis_from_words(words, frame, which, log_hint=False):
    """Best consistent run of tick labels for one axis from OCR words -> {labels, kind} or None. With `log_hint` (the
    gridlines look logarithmic) labels such as '101', '102' are also tried as 10^1, 10^2 (superscripts read as digits)."""
    x0, y0, x1, y1 = frame
    ws = _merge_ocr_fragments(words)

    def build(exp):
        out = []
        for w in ws:
            m = re.fullmatch(r"10([-\u2212]?\d{1,2})", w["text"]) if exp else None
            v = 10.0 ** int(m.group(1).replace("\u2212", "-")) if m else _ocr_num(w["text"])
            if v is not None:
                out.append(dict(v=v, x0=w["x0"], x1=w["x1"], top=w["top"], bottom=w["bottom"],
                                cx=(w["x0"] + w["x1"]) / 2, cy=(w["top"] + w["bottom"]) / 2))
        return out

    def best(labs):
        th = float(np.median([l["bottom"] - l["top"] for l in labs])) if labs else 10
        if which == "x":
            pick = [l for l in labs if y1 - 2 <= l["top"] <= y1 + max(60, 0.25 * (y1 - y0)) and x0 - 15 <= l["cx"] <= x1 + 15]
            fits = [a for g in _cluster(pick, "cy", max(2.0, 0.5 * th)) for a in _fit_windows(g, "cx")]
        else:
            pick = [l for l in labs if x0 - max(90, 0.25 * (x1 - x0)) <= l["x1"] <= x0 + 3 and y0 - 15 <= l["cy"] <= y1 + 15]
            fits = [a for g in _cluster(pick, "x1", max(3.0, 0.6 * th)) for a in _fit_windows(g, "cy")]
        return max(fits, key=lambda a: len(a["labels"])) if fits else None

    plain = best(build(False))
    if sum(w["text"].strip() == "10" for w in ws) >= 2 or _powers(ws):  # powers of ten: only the strict reader below
        plain = None
    elif log_hint:
        e = best(build(True))
        if e and e["kind"] == "log" and (plain is None or plain["kind"] != "log" or len(e["labels"]) >= len(plain["labels"])):
            plain = e
    rob = _robust_axis(ws, frame, which, log_hint)                # tolerates misread labels (see there)
    num = [w for w in ws if any(ch.isdigit() for ch in w["text"])
           and (x0 - 15 <= (w["x0"] + w["x1"]) / 2 <= x1 + 15 if which == "x" else y0 - 15 <= (w["top"] + w["bottom"]) / 2 <= y1 + 15)]

    def trusted(r):
        if r is None:
            return False
        n = len(r["labels"])
        if (n < 3 and r["kind"] == "lin") or n < 0.5 * len(num):  # too little agreement
            return False
        if r.get("repaired", 0) * 2 > n and not r.get("powers"):   # mostly guessed (powers of ten have stricter checks)
            return False
        return _nice_ticks([l["v"] for l in r["labels"]], r["kind"])  # values a plotting program would print
    ok = [r for r in (plain, rob) if trusted(r)]
    if not ok:
        return None                                                # leave it blank rather than guess
    res = max(ok, key=lambda r: (len(r["labels"]), -r.get("repaired", 0)))
    res["agree"] = len(res["labels"]) / max(1, len(num))
    return res


def _nice_ticks(vals, kind):
    """Tick labels a plotting program would print: on a lin axis, multiples of a round step (1, 2, 2.5 or 5 x 10^n);
    on a log axis, k x 10^n with k = 1..9."""
    v = sorted(vals)
    if kind == "log":
        for x in v:
            if x <= 0:
                return False
            e = math.floor(math.log10(x) + 1e-9)
            k = x / 10.0 ** e
            if abs(k - round(k)) > 1e-6 * max(1, k) or not 1 <= round(k) <= 9:
                return False
        e = [math.log10(x) for x in v]                                 # labelled decades: every 1st, 2nd or 3rd
        return all(d <= 3 + 1e-9 for d in np.diff(e))
    d = [b - a for a, b in zip(v, v[1:]) if b - a > 0]
    if not d:
        return False
    step = min(d)
    e = math.floor(math.log10(step) + 1e-9)
    m = step / 10.0 ** e
    if not any(abs(m - c) < 1e-6 * c for c in (1, 2, 2.5, 5, 10)):
        return False
    return all(abs(x / step - round(x / step)) < 1e-6 * max(1, abs(x / step)) for x in v)


def _decimal_scale(R, passes, which):
    """All decimal points missed in one pass ('4.0 3.5 3.0' read as '40 35 30'): if labels that do show a decimal
    point in some pass fit the axis divided by 10 or 100 better, return that factor (else 1)."""
    if R["kind"] != "lin":
        return 1.0
    key = "cx" if which == "x" else "cy"
    p = np.array([l[key] for l in R["labels"]]); v = np.array([l["v"] for l in R["labels"]])
    a, b = np.polyfit(p, v, 1)
    tol = abs(a) * 4
    dec = [(((w["x0"] + w["x1"]) / 2) if which == "x" else ((w["top"] + w["bottom"]) / 2), _ocr_num(w["text"]))
           for ws in passes for w in ws if "." in w["text"]]
    dec = [(q, x) for q, x in dec if x is not None]
    best_k, best_n = 1.0, sum(abs(a * q + b - x) <= tol for q, x in dec)
    for k in (0.1, 0.01, 10.0):
        n = sum(abs(k * (a * q + b) - x) <= k * tol for q, x in dec)
        if n > best_n:
            best_k, best_n = k, n
    return best_k


def _powers(words):
    """Most numeric labels look like '10' + exponent (or 'k x 10' + exponent): a powers-of-ten log axis."""
    num = [w["text"].strip() for w in words if any(ch.isdigit() for ch in w["text"])]
    lit = [t for t in num if re.fullmatch(r"10*", t)]
    if len(lit) >= 2 and len(lit) >= 0.6 * len(num) and len(set(lit)) == len(lit):
        return False                                                   # 10, 100, 1000 written out: plain numbers
    tens = sum(bool(re.fullmatch(r"[1-9]?[x×]?10\S+", t)) for t in num)
    bare = sum(t in ("10", "1") for t in num)                          # '10' whose exponent was lost, or 10^0 as '1'
    return tens >= 2 and tens + bare >= 0.6 * len(num)


def _label_readings(text, powers):
    """Likely values of an OCR'd tick label, as [(value, cost)]: cost 0 = read as printed, 1 = one plausible repair
    (missed decimal point, one stray character, a superscript minus read as 7 or 1). `powers`: the labels look like
    powers of ten ('10' + a superscript the OCR read as plain digits)."""
    t = text.strip().replace("−", "-").replace("–", "-")
    out = {}

    def add(v, c):
        if v is not None and math.isfinite(v) and (v not in out or c < out[v]):
            out[v] = c
    if not powers:
        add(_ocr_num(t), 0)
    elif t in ("10", "1"):
        add(float(t), 1)                                              # 10^1, 10^0 written out
        if t == "10":
            add(1.0, 1)                                               # 10^0 with its superscript 0 lost
    m = re.fullmatch(r"10\^?([-+]?)(\d{1,2})", t)
    if m and (powers or "^" in t):
        e = int(m.group(2))
        add(10.0 ** (-e if m.group(1) == "-" else e), 0)
        add(10.0 ** (e if m.group(1) == "-" else -e), 1)             # sign lost or invented
    m = re.fullmatch(r"10[71](\d{1,2})", t)
    if m and powers:
        add(10.0 ** -int(m.group(1)), 1)                              # superscript minus read as 7 or 1
    m = re.fullmatch(r"([1-9])[x×]?10\^?([-+71]?)(\d)", t)      # minor log label, e.g. 4x10^-2 read as '41072'
    if m and powers:
        k, s, e = int(m.group(1)), m.group(2), int(m.group(3))
        add(k * 10.0 ** (-e if s in "-71" and s else e), 0 if s in "-+" else 1)
        if s in "71":
            add(k * 10.0 ** e, 2)
    r = 1
    d = t.lstrip("-")
    if not powers and re.fullmatch(r"\d{2,4}", d):
        for i in range(1, len(d)):                                    # decimal point not seen
            add(float(("-" if t.startswith("-") else "") + d[:i] + "." + d[i:]), r)
    if len(t) >= 3 and not powers:
        add(_ocr_num(t[1:]), r); add(_ocr_num(t[:-1]), r)            # one stray character at either end
    return [(v, c) for v, c in out.items() if abs(v) < 1e30 and not (powers and v <= 0)]


def _robust_axis(words, frame, which, log_hint=False):
    """Tick labels -> {labels, kind} when some labels are misread: every pair of (label, reading) defines a lin or
    log scale; the scale that the most other labels agree with (fewest repairs on ties) wins. Values must increase to
    the right (x) or upwards (y). Two agreeing labels are accepted only when no three agree."""
    x0, y0, x1, y1 = frame
    labs = []
    for w in words:
        cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
        if which == "x":
            ok = y1 - 2 <= w["top"] <= y1 + max(60, 0.25 * (y1 - y0)) and x0 - 15 <= cx <= x1 + 15
        else:
            ok = x0 - max(90, 0.25 * (x1 - x0)) <= w["x1"] <= x0 + 3 and y0 - 15 <= cy <= y1 + 15
        if ok and any(ch.isdigit() for ch in w["text"]):
            labs.append(dict(w, cx=cx, cy=cy, p=cx if which == "x" else cy))
    if len(labs) < 2:
        return None
    key = "cy" if which == "x" else "x1"                             # labels of one axis share a row / right edge
    th = float(np.median([l["bottom"] - l["top"] for l in labs]))
    labs.sort(key=lambda l: l[key])
    best_group = max(([l for l in labs if abs(l[key] - m[key]) <= max(3.0, 0.6 * th)] for m in labs), key=len)
    labs = sorted(best_group, key=lambda l: l["p"])
    powers = _powers(labs)
    for l in labs:
        l["reads"] = _label_readings(l["text"], powers)
    labs = [l for l in labs if l["reads"]]
    if len(labs) < 2:
        return None
    span = labs[-1]["p"] - labs[0]["p"]
    tol = max(3.0, 0.3 * th, 0.012 * span)
    sign = 1 if which == "x" else -1                                  # pixel y grows downward
    best = None
    kinds = ("log",) if powers else (("lin", "log") if not log_hint else ("log", "lin"))
    for kind in kinds:
        f = (lambda v: math.log10(v)) if kind == "log" else (lambda v: v)
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                dp = labs[j]["p"] - labs[i]["p"]
                if dp < max(8.0, 1.2 * th) and which == "x" or abs(dp) < 4:
                    continue
                for vi, ci in labs[i]["reads"]:
                    if kind == "log" and vi <= 0:
                        continue
                    for vj, cj in labs[j]["reads"]:
                        if kind == "log" and vj <= 0 or vj == vi:
                            continue
                        a = (f(vj) - f(vi)) / dp
                        if a * sign <= 0:
                            continue
                        picked, cost = [], 0
                        for k, l in enumerate(labs):
                            if k in (i, j):
                                picked.append((l, vi if k == i else vj)); cost += ci if k == i else cj; continue
                            fit = [(c, v) for v, c in l["reads"] if (kind == "lin" or v > 0)
                                   and abs(f(v) - f(vi) - a * (l["p"] - labs[i]["p"])) / abs(a) <= tol]
                            if fit:
                                c, v = min(fit); picked.append((l, v)); cost += c
                        vals = [v for _, v in picked]
                        if len(set(vals)) < len(vals):
                            continue
                        score = (len(picked), -cost)
                        if best is None or score > best[0]:
                            best = (score, kind, picked)
    if best is None or best[0][0] < 2 or (best[0][0] == 2 and best[0][1] < -2):
        return None
    _, kind, picked = best
    picked.sort(key=lambda lv: lv[0]["p"])
    if len(picked) == 2 and kind == "log":                           # nothing to cross-check two labels against:
        e = [math.log10(v) for _, v in picked]                         # accept only neighbouring decades
        if abs(abs(e[0] - e[1]) - 1) > 1e-9 or any(l["text"].strip() in ("10", "1") for l, _ in picked):
            return None                                                # a bare '10' may have lost its exponent
    out = [dict(v=v, x0=l["x0"], x1=l["x1"], top=l["top"], bottom=l["bottom"], cx=l["cx"], cy=l["cy"]) for l, v in picked]
    return dict(labels=out, kind=kind, repaired=-best[0][1], powers=powers)


def _ocr_calibration(img, frame, gx, gy, words=None):
    """Axis values, kinds and units from OCR'd tick labels around the frame ->
    dict(xticks, yticks, kind_x, kind_y, unit_x, unit_y) with only the parts that could be read.
    `words`: pre-made OCR words (one list) instead of running an engine."""
    x0, y0, x1, y1 = frame
    passes = _ocr_strips(img, frame) if words is None else {"x": [words], "y": [words]}
    res = {}
    tx, ty = _tick_marks(np.array(img.convert("L")).astype(float), frame)
    ev_x, ev_y = _scale_evidence((x0, x1), gx, tx), _scale_evidence((y0, y1), gy, ty)
    hint_x, hint_y = ev_x == "log", ev_y == "log"

    def agree(cands, ev, which):
        """Drop readings whose scale contradicts the drawn ticks/gridlines (a misread axis is worse than a blank one)."""
        ok = [a for a in cands if ev is None or a["kind"] == ev]
        if len(ok) < len(cands):
            res.setdefault("rejected", []).append(which)
        return ok
    cand = agree([a for a in (_axis_from_words(w, frame, "x", hint_x) for w in passes["x"]) if a], ev_x, "x")
    if cand:
        R = max(cand, key=lambda a: len(a["labels"]))
        k = _decimal_scale(R, passes["x"], "x")
        R["labels"] = [dict(l, v=round(l["v"] * k, 12)) for l in R["labels"]]
        snap_x = list(gx) + list(tx) + [x0, x1]                          # gridlines, tick marks, frame edges
        pos = _snap([l["cx"] for l in R["labels"]], snap_x, tol=1.6, search=6.0)
        pos = _fit_positions(pos, [l["v"] for l in R["labels"]], R["kind"], snap_x)
        res["xticks"], res["kind_x"] = [(p, l["v"]) for p, l in zip(pos, R["labels"])], R["kind"]
    cand = agree([a for a in (_axis_from_words(w, frame, "y", hint_y) for w in passes["y"]) if a], ev_y, "y")
    if cand:
        C = max(cand, key=lambda a: len(a["labels"]))
        k = _decimal_scale(C, passes["y"], "y")
        C["labels"] = [dict(l, v=round(l["v"] * k, 12)) for l in C["labels"]]
        snap_y = list(gy) + list(ty) + [y0, y1]
        pos = _snap([l["cy"] for l in C["labels"]], snap_y, tol=1.6, search=6.0)
        pos = _fit_positions(pos, [l["v"] for l in C["labels"]], C["kind"], snap_y)
        res["yticks"], res["kind_y"] = [(p, l["v"]) for p, l in zip(pos, C["labels"])], C["kind"]
    if words is None:                                              # axis titles: read even if the numbers were not
        for key, edge, found in (("x", passes["x_bottom"], passes.get("x_found", True)),
                                 ("y", passes["y_left"], passes.get("y_found", True))):
            try:
                title = _read_title(img, frame, key, edge, found)
            except Exception:
                title = ""
            res["title_" + key], res["unit_" + key] = title, _unit(title)
    return res


def ocr_available():
    """True if some OCR engine can be imported (for the GUI hint)."""
    for m in ("rapidocr_onnxruntime", "rapidocr", "easyocr"):
        try:
            __import__(m); return True
        except ImportError:
            pass
    try:
        import pytesseract, shutil
        return shutil.which("tesseract") is not None
    except ImportError:
        return False


def auto_digitize_raster(img, label="Figure", source="", page=1, ocr=True):
    """Digitize a raster plot picture (PIL image). Finds the frame, calibration crosses and data; calibration values come
    from OCR when available, else are left None for the caller to ask for (the pixel positions are always set)."""
    rgb = np.array(img.convert("RGB")).astype(int)
    gray = rgb.mean(2)
    frame = _find_frame(gray)
    if frame is None:
        raise ValueError("Could not find the plot frame (axes) in this picture. Digitize it by clicking.")
    x0, y0, x1, y1 = frame
    gx, gy = _grid_lines(gray, frame)
    sat = rgb.max(2) - rgb.min(2)
    ink = (gray < 110) | ((sat > 70) & (gray < 215))
    notes, vals = [], {}
    cal = Calibration()
    log_x, log_y = _looks_log((x0, x1), gx), _looks_log((y0, y1), gy)
    ocr_res = {}
    if ocr:
        try:
            ocr_res = _ocr_calibration(img, frame, gx, gy)
        except RuntimeError as e:
            notes.append(f"OCR not used ({e}).")
        except Exception as e:
            notes.append(f"OCR failed ({type(e).__name__}: {e}).")
    if "kind_x" in ocr_res:
        log_x = ocr_res["kind_x"] == "log"
    if "kind_y" in ocr_res:
        log_y = ocr_res["kind_y"] == "log"
    h = 0.5                                                              # pixel index -> continuous coordinate
    xt = sorted(ocr_res.get("xticks") or [(x0, None), (x1, None)], key=lambda t: (t[1] is None, t[1] if t[1] is not None else t[0]))
    yt = sorted(ocr_res.get("yticks") or [(y1, None), (y0, None)], key=lambda t: (t[1] is None, t[1] if t[1] is not None else -t[0]))
    cal.points["min-x"] = [xt[0][1], xt[0][0] + h, y1 + h]
    cal.points["max-x"] = [xt[-1][1], xt[-1][0] + h, y1 + h]
    cal.points["min-y"] = [yt[0][1], x0 + h, yt[0][0] + h]
    cal.points["max-y"] = [yt[-1][1], x0 + h, yt[-1][0] + h]
    cal.log_x, cal.log_y = bool(log_x), bool(log_y)
    cal.unit_x, cal.unit_y = ocr_res.get("unit_x", ""), ocr_res.get("unit_y", "")
    cal.title_x, cal.title_y = ocr_res.get("title_x", ""), ocr_res.get("title_y", "")
    got_x, got_y = "xticks" in ocr_res, "yticks" in ocr_res
    for ax in ocr_res.get("rejected", []):
        if ax not in ("x" if got_x else "", "y" if got_y else ""):
            notes.append(f"The {ax}-axis numbers read did not match the tick spacing, so they were left blank.")
    notes.append("Axis values read by OCR: " + ("x " if got_x else "") + ("y" if got_y else "") + " - check them."
                 if (got_x or got_y) else "Axis values not read: the calibration crosses sit on the frame edges; enter the values there.")

    mk = _markers(ink, rgb, frame)
    groups = []

    def from_markers():
        for i, g in enumerate(_marker_groups(mk, ink, frame), 1):
            groups.append(Group(f"group{i}", [(round(m["cx"] + h, 2), round(m["cy"] + h, 2)) for m in g]))
        notes.append("Data points = marker centres, in line order where markers are joined by a line.")

    def from_traces():
        for i, pts in enumerate(_trace_curves(ink, rgb, frame), 1):
            groups.append(Group(f"group{i}", [(round(float(x) + h, 2), round(float(y) + h, 2)) for x, y in pts]))
        notes.append("No markers found: data points = vertices of the traced curves.")
    if len(mk) >= 4:                                                  # a few stray blobs (curve ends, crossings) are not markers
        from_markers()
    else:
        from_traces()
        if not groups and mk:
            from_markers()
    if not any(g.points for g in groups):
        notes.insert(0, "No data found automatically: add points by clicking.")
    return Digitization(source=source, page=page, label=label, calib=cal, groups=groups, notes=" ".join(notes))


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
MOVE_TOL = 0.01                                                    # px: a point further than this from its auto
                                                                   # position counts as moved


def _annotation(d):
    """Compare d with the auto result it was edited from (d.auto). Returns None if there is none, else
    {"calib": {key: "auto"/"edited"}, "groups": [[(x, y, status, auto_id), ...] per group in d.groups],
     "extra": [(name, rows), ...] for auto groups deleted as a whole}. status: auto / moved / added / deleted;
    auto_id: "group.point" in the auto result (None for added points). Deleted points follow the kept ones."""
    a = d.auto
    if a is None:
        return None
    cal = {}
    for k in AXIS_KEYS:
        p, q = d.calib.points.get(k), a.calib.points.get(k)
        same = (p and q and (p[0] == q[0] or (p[0] is not None and q[0] is not None and abs(p[0] - q[0]) <= 1e-12 * max(1, abs(q[0]))))
                and abs(p[1] - q[1]) <= MOVE_TOL and abs(p[2] - q[2]) <= MOVE_TOL)
        cal[k] = "auto" if same else "edited"
    cal["physical_unit_x"] = "auto" if d.calib.unit_x == a.calib.unit_x else "edited"
    cal["physical_unit_y"] = "auto" if d.calib.unit_y == a.calib.unit_y else "edited"
    cal["scale_x"] = "auto" if d.calib.log_x == a.calib.log_x else "edited"
    cal["scale_y"] = "auto" if d.calib.log_y == a.calib.log_y else "edited"
    kept = set()
    out = []
    for g in d.groups:
        src = list(g.src[:len(g.points)]) + [None] * max(0, len(g.points) - len(g.src))
        rows = []
        for (x, y), sid in zip(g.points, src):
            if sid is None or not (1 <= sid[0] <= len(a.groups)) or not (1 <= sid[1] <= len(a.groups[sid[0] - 1].points)):
                rows.append((x, y, "added", None)); continue
            ax_, ay_ = a.groups[sid[0] - 1].points[sid[1] - 1]
            moved = abs(x - ax_) > MOVE_TOL or abs(y - ay_) > MOVE_TOL
            rows.append((x, y, "moved" if moved else "auto", f"{sid[0]}.{sid[1]}"))
            kept.add(tuple(sid))
        out.append(rows)
    extra = []
    for gi, ag in enumerate(a.groups, 1):                          # auto points no longer anywhere: deleted
        gone = [(x, y, "deleted", f"{gi}.{pi}") for pi, (x, y) in enumerate(ag.points, 1) if (gi, pi) not in kept]
        if not gone:
            continue
        home = next((k for k, g in enumerate(d.groups) if g.origin == gi), None)
        if home is None:
            extra.append((ag.name, gone))
        else:
            out[home].extend(gone)
    return {"calib": cal, "groups": out, "extra": extra}


def _auto_group(pts):
    """Auto-result group number a block of annotated points came from (most of its auto ids), or None."""
    ids = [str(aid).split(".")[0] for *_, aid in pts if aid]
    return int(max(set(ids), key=ids.count)) if ids else None


def _rows(d, formulas, ann=None):
    """Rows of the results table. With formulas=True cells hold Excel formulas. With `ann` (from _annotation) every
    calibration and point row gets a status (column E) and points their auto-result point (column F)."""
    c = d.calib
    st = (lambda k: ann["calib"].get(k, "")) if ann else (lambda k: None)
    rows = [["item", "value", "x (px)", "y (px)"] + (["status"] if ann else [])]
    for k in AXIS_KEYS:                                            # rows 2..5
        v, x, y = c.points.get(k, [None, 0.0, 0.0])
        rows.append([k, v, round(x, 3), round(y, 3)] + ([st(k)] if ann else []))
    rows.append(["physical_unit_x", c.unit_x] + (["", "", st("physical_unit_x")] if ann else []))   # row 6
    rows.append(["physical_unit_y", c.unit_y] + (["", "", st("physical_unit_y")] if ann else []))   # row 7
    lx = "LOG10(B4)-LOG10(B2)" if c.log_x else "B4-B2"
    ly = "LOG10(B5)-LOG10(B3)" if c.log_y else "B5-B3"
    def safe(f):
        try:
            return f()
        except Exception:                                          # incomplete calibration (an auto result whose
            return ""                                              # axis values OCR could not read)
    rows.append(["pixel_unit_x", f"=({lx})/(C4-C2)" if formulas else safe(c.pixel_unit_x)])   # row 8
    rows.append(["pixel_unit_y", f"=({ly})/(D5-D3)" if formulas else safe(c.pixel_unit_y)])   # row 9
    rows.append(["scale_x", "log10" if c.log_x else "linear"] + (["", "", st("scale_x")] if ann else []))    # row 10
    rows.append(["scale_y", "log10" if c.log_y else "linear"] + (["", "", st("scale_y")] if ann else []))    # row 11
    if ann:
        blocks = [(g.name, pts) for g, pts in zip(d.groups, ann["groups"])] + list(ann["extra"])
    else:
        blocks = [(g.name, [(x, y, None, None) for x, y in g.points]) for g in d.groups]
    for gi, (name, pts) in enumerate(blocks, 1):
        rows.append([])
        ag = _auto_group(pts) if ann else None
        hdr = ("auto point" + (f" (auto group {ag})" if ag else " (no auto group: added)")) if ann else None
        rows.append([f"group{gi}_data points", name, "x (px)", "y (px)"] + (["status", hdr] if ann else []))
        first = len(rows) + 1
        for i, (x, y, s_, aid) in enumerate(pts, 1):
            rows.append([f"group{gi}_data points", i, round(x, 3), round(y, 3)] + ([s_, aid or ""] if ann else []))
        rows.append([f"group{gi}_data points_conversion", name,
                     f"x ({c.unit_x})" if c.unit_x else "x", f"y ({c.unit_y})" if c.unit_y else "y"]
                    + (["status"] if ann else []))
        for i, (x, y, s_, aid) in enumerate(pts):
            r = first + i
            if formulas:
                fx = (f"=10^(LOG10($B$2)+(C{r}-$C$2)*$B$8)" if c.log_x else f"=$B$2+(C{r}-$C$2)*$B$8")
                fy = (f"=10^(LOG10($B$3)+(D{r}-$D$3)*$B$9)" if c.log_y else f"=$B$3+(D{r}-$D$3)*$B$9")
            else:
                fx, fy = safe(lambda: c.convert(x, y)) or ("", "")
            rows.append([f"group{gi}_data points_conversion", i + 1, fx, fy] + ([s_] if ann else []))
    return rows


def _check(d):
    miss = d.calib.missing()
    if miss:
        raise ValueError("Calibration incomplete: set " + ", ".join(miss))
    if not any(g.points for g in d.groups):
        raise ValueError("No data points to save")
    d.calib.pixel_unit_x(); d.calib.pixel_unit_y()


def _crop_text(d):
    return ", ".join(str(int(round(v))) for v in d.crop) if getattr(d, "crop", None) else ""


META = lambda d, version="": [("source", d.source), ("page", d.page), ("figure", d.label)] + \
    ([("version", version)] if version else []) + \
    ([("figure crop", _crop_text(d)), ("figure name", getattr(d, "figure", "") or "")] if getattr(d, "crop", None) else []) + [
                  ("pixel origin", ("top-left corner of the figure crop = (0,0)" if getattr(d, "crop", None) else
                                    "top-left corner = (0,0)") + "; y increases downward"),
                  ("render resolution", f"{RENDER_DPI} dpi for PDF pages; native pixels for images"),
                  ("conversion", "value = min.value + (pixel - min.pixel) * pixel_unit  (log10 axes: applied to log10(value))"),
                  ("notes", d.notes)]


def _fill_sheet(ws, d, ann, version=""):
    from openpyxl.styles import Font
    for row in _rows(d, formulas=True, ann=ann):
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for r in ws.iter_rows(min_row=12):
        if r[0].value and r[2].value in ("x (px)",) or (r[0].value and str(r[0].value).endswith("_conversion") and isinstance(r[1].value, str)):
            for cell in r:
                cell.font = Font(bold=True)
    for i, (k, v) in enumerate(META(d, version), 1):
        ws.cell(row=i, column=8, value=k).font = Font(bold=True)
        ws.cell(row=i, column=9, value=v)
    for col, w in zip("ABCDEFGHI", (34, 16, 14, 14, 10, 11, 3, 18, 70)):
        ws.column_dimensions[col].width = w


def export_xlsx(d, path):
    """One sheet; if d was edited from an auto result (d.auto), two: 'annotated' (status per row) and 'auto'."""
    from openpyxl import Workbook
    _check(d)
    wb = Workbook()
    ws = wb.active
    ann = _annotation(d)
    if ann is None:
        ws.title = re.sub(r"[\[\]:*?/\\]", "", d.label or "figure")[:31] or "figure"
        _fill_sheet(ws, d, None)
    else:
        ws.title = "annotated"
        _fill_sheet(ws, d, ann, "annotated (status: auto / moved / added / deleted; edited calibration = edited)")
        _fill_sheet(wb.create_sheet("auto"), d.auto, None, "auto-digitized result, as found")
    wb.save(path)


def auto_csv_path(path):
    """Where export_csv puts the auto-digitized version next to the annotated one."""
    p = Path(path)
    return p.with_name(p.stem + "_auto" + p.suffix)


def _write_csv(d, path, ann, version=""):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        for row in _rows(d, formulas=False, ann=ann):
            w.writerow(row)
        w.writerow([])
        for k, v in META(d, version):
            w.writerow([k, v])


def export_csv(d, path):
    """One file; if d was edited from an auto result, also <name>_auto.csv with the auto-digitized version."""
    _check(d)
    ann = _annotation(d)
    if ann is None:
        _write_csv(d, path, None)
    else:
        _write_csv(d, path, ann, "annotated (status: auto / moved / added / deleted); auto version in " + auto_csv_path(path).name)
        _write_csv(d.auto, auto_csv_path(path), None, "auto-digitized result, as found")


def export_json(d, path, paper=None):
    """JSON in the storage_example.json layout (calibration, pixel_units, conversion_formulas, groupN_data_points), plus
    `scale` (linear / log10 per axis), `group_names` and `metadata`. If d was edited from an auto result, every
    calibration entry and point also has a `status` (points: auto / moved / added / deleted, with `auto_point`), and
    the untouched auto result is stored under `auto_digitized` in the same layout."""
    import json
    _check(d)
    ann = _annotation(d)
    out = _json_dict(d, paper, ann)
    if ann is not None:
        out["auto_digitized"] = _json_dict(d.auto, paper, None)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


def _json_dict(d, paper, ann):
    c = d.calib
    def safe(f):
        try:
            return f()
        except Exception:
            return None
    jk = lambda k: k.replace("-", "_")
    pt = lambda k: ({"value": c.points[k][0], "pixel": {"x": c.points[k][1], "y": c.points[k][2]}} if k in c.points
                    else {"value": None, "pixel": {"x": None, "y": None}})
    if ann:
        pt0 = pt
        pt = lambda k: {**pt0(k), "status": ann["calib"][k]}
    log_x, log_y = c.log_x, c.log_y
    fx = ("10 ** (log10(min_x.value) + (point.x - min_x.pixel.x) * pixel_unit_x)" if log_x
          else "(point.x - min_x.pixel.x) * pixel_unit_x + min_x.value")
    fy = ("10 ** (log10(min_y.value) + (point.y - min_y.pixel.y) * pixel_unit_y)" if log_y
          else "(point.y - min_y.pixel.y) * pixel_unit_y + min_y.value")
    ux = "(log10(max_x.value) - log10(min_x.value)) / (max_x.pixel.x - min_x.pixel.x)" if log_x else "(max_x.value - min_x.value) / (max_x.pixel.x - min_x.pixel.x)"
    uy = "(log10(max_y.value) - log10(min_y.value)) / (max_y.pixel.y - min_y.pixel.y)" if log_y else "(max_y.value - min_y.value) / (max_y.pixel.y - min_y.pixel.y)"
    out = {
        "paper": paper if paper is not None else Path(d.source).stem,
        "figure": d.label,
        "calibration": {**{jk(k): pt(k) for k in ("min-x", "max-x", "min-y", "max-y")},
                        "units": {"physics_x": c.unit_x, "physics_y": c.unit_y}},
        "scale": {"x": "log10" if log_x else "linear", "y": "log10" if log_y else "linear"},
        "pixel_units": {"pixel_unit_x": safe(c.pixel_unit_x), "pixel_unit_y": safe(c.pixel_unit_y)},
        "pixel_unit_formulas": {"pixel_unit_x": ux, "pixel_unit_y": uy},
        "conversion_formulas": {"converted_x": fx, "converted_y": fy},
    }
    if ann:
        out["calibration"]["units_status"] = {"physics_x": ann["calib"]["physical_unit_x"], "physics_y": ann["calib"]["physical_unit_y"]}
        out["scale_status"] = {"x": ann["calib"]["scale_x"], "y": ann["calib"]["scale_y"]}
        blocks = [(g.name, pts) for g, pts in zip(d.groups, ann["groups"])] + list(ann["extra"])
    else:
        blocks = [(g.name, [(x, y, None, None) for x, y in g.points]) for g in d.groups]
    names = {}
    for gi, (name, pts) in enumerate(blocks, 1):
        rows = []
        for pi, (px, py, st, aid) in enumerate(pts, 1):
            cx, cy = safe(lambda: c.convert(px, py)) or (None, None)
            r = {"point_id": pi, "pixel": {"x": px, "y": py}, "converted": {"x": cx, "y": cy}}
            if ann:
                r["status"], r["auto_point"] = st, aid
            rows.append(r)
        out[f"group{gi}_data_points"] = rows
        names[f"group{gi}"] = name
        if ann:
            out.setdefault("group_auto_origin", {})[f"group{gi}"] = _auto_group(pts)
    out["group_names"] = names
    out["metadata"] = {"source": d.source, "page": d.page,
                       "pixel_origin": "top-left corner = (0,0); y increases downward",
                       "render_dpi": f"{RENDER_DPI} dpi for PDF pages; native pixels for images", "notes": d.notes}
    if getattr(d, "crop", None):
        out["metadata"]["figure_crop"] = [int(round(v)) for v in d.crop]
        out["metadata"]["figure_name"] = getattr(d, "figure", "") or ""
        out["metadata"]["pixel_origin"] = "top-left corner of the figure crop = (0,0); y increases downward"
    if ann:
        out["metadata"]["version"] = "annotated (status: auto / moved / added / deleted); original under auto_digitized"
    return out


def _load_json(path, panel=1):
    import json
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    if _is_figure_spec(j):
        return _figure_spec_to_dig(j, panel)
    d = _json_to_dig(j)
    if isinstance(j.get("auto_digitized"), dict):
        d.auto = _json_to_dig(j["auto_digitized"], need_calib=False)
    return d


# ---- figure-description JSON ("schema": 2: panels with labelled axis ticks, series in data units) ---------------
def _is_figure_spec(j):
    """A figure description (axes as pixel <-> value tick pairs, series in data values) rather than saved results."""
    return isinstance(j, dict) and isinstance(j.get("panels"), list) and isinstance(j.get("series"), list) \
        and "calibration" not in j


def json_panels(path):
    """Panel names of a figure-description JSON ([] for other files), so the GUI can ask which panel to load."""
    import json
    try:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
    except Exception:
        return []
    if not _is_figure_spec(j):
        return []
    return [p.get("title") or f"Panel {k}" for k, p in enumerate(j["panels"], 1)]


def _spec_axis(ax, name):
    """One axis of a panel -> (log, pixel_of(value), [(value, pixel)], fit error in px). pixel_of is the least-squares
    line through the labelled ticks (in log10(value) on a log axis)."""
    log = str(ax.get("scale") or "linear").lower().startswith("log")
    pts = []
    for p in ax.get("points") or []:
        try:
            v, q = float(p["value"]), float(p["pixel"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(v) and math.isfinite(q) and (v > 0 or not log):
            pts.append((v, q))
    f = math.log10 if log else float
    if len(pts) < 2 or len({f(v) for v, _ in pts}) < 2:
        raise ValueError(f"the {name} axis needs at least two labelled ticks with different values")
    t, q = np.array([f(v) for v, _ in pts]), np.array([p for _, p in pts])
    a, b = np.polyfit(t, q, 1)
    err = float(np.max(np.abs(a * t + b - q)))
    return log, (lambda v: float(a * f(v) + b)), pts, err


def _spec_point(p):
    if isinstance(p, dict):
        p = (p.get("x"), p.get("y"))
    try:
        x, y = float(p[0]), float(p[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _figure_spec_to_dig(j, panel=1):
    """Figure description -> Digitization in image pixels (top-left origin, as the JSON gives them). Each series of
    the panel becomes one group named after its legend entry, in legend order; data values are placed on the image
    through the axis ticks, so the image itself is not needed."""
    panels = j["panels"]
    if not 1 <= panel <= len(panels):
        raise ValueError(f"panel {panel} does not exist (the file has {len(panels)})")
    P = panels[panel - 1]
    log_x, px_of, xpts, ex = _spec_axis(P.get("x") or {}, "x")
    log_y, py_of, ypts, ey = _spec_axis(P.get("y") or {}, "y")

    cal = Calibration(log_x=log_x, log_y=log_y)
    vx0, vx1 = min(v for v, _ in xpts), max(v for v, _ in xpts)
    vy0, vy1 = min(v for v, _ in ypts), max(v for v, _ in ypts)
    x_axis_y = py_of(vy0)                                  # crosses for x sit on the bottom of the y range, and
    y_axis_x = px_of(vx0)                                  # crosses for y on the left of the x range
    cal.points["min-x"] = [vx0, round(px_of(vx0), 3), round(x_axis_y, 3)]
    cal.points["max-x"] = [vx1, round(px_of(vx1), 3), round(x_axis_y, 3)]
    cal.points["min-y"] = [vy0, round(y_axis_x, 3), round(py_of(vy0), 3)]
    cal.points["max-y"] = [vy1, round(y_axis_x, 3), round(py_of(vy1), 3)]
    for key, ax in (("x", P.get("x") or {}), ("y", P.get("y") or {})):
        title = str(ax.get("label") or "")
        unit = str(ax.get("unit") or "") or _unit(title)
        setattr(cal, "unit_" + key, unit); setattr(cal, "title_" + key, title)

    # series of this panel ("panel" is 1-based; a series without one belongs to every panel of a 1-panel figure)
    series = [s for s in j["series"] if isinstance(s, dict)
              and (s.get("panel") == panel or (s.get("panel") is None and len(panels) == 1))]
    legend = [str(e) for e in ((j.get("legend") or {}).get("entries") or [])]
    order = {name: k for k, name in enumerate(legend)}
    series.sort(key=lambda s: order.get(str(s.get("name")), len(order)))  # legend order; unlisted series after it

    groups, skipped = [], 0
    for k, s in enumerate(series, 1):
        pts = []
        for p in s.get("points") or []:
            xy = _spec_point(p)
            if xy is None or (log_x and xy[0] <= 0) or (log_y and xy[1] <= 0):
                skipped += 1; continue
            pts.append((round(px_of(xy[0]), 3), round(py_of(xy[1]), 3)))
        groups.append(Group(str(s.get("name") or f"group{k}"), pts))

    notes = [f"Imported from a figure description (schema {j.get('schema', '?')}); pixel positions computed from "
             "the axis ticks, not read from the image."]
    if legend:
        missing = [n for n in legend if n not in {g.name for g in groups}]
        if missing:
            notes.append("Legend entries with no series: " + ", ".join(missing) + ".")
    if max(ex, ey) > 1.0:
        notes.append(f"The labelled ticks are up to {max(ex, ey):.1f} px off a straight {('log' if log_x or log_y else 'linear')} "
                     "scale: check the calibration.")
    if skipped:
        notes.append(f"{skipped} point(s) without a usable value were left out.")
    fig = str(j.get("figure") or "")
    label = P.get("title") or (Path(fig).name if fig else "figure")
    if len(panels) > 1 and not P.get("title"):
        label = f"{label} panel {panel}"
    src = str(j.get("image") or j.get("source_image") or Path(fig).name or "")
    return Digitization(source=src, page=1, label=str(label), calib=cal, groups=groups, notes=" ".join(notes))


def _src_id(v):
    """'2.5' -> (2, 5); anything else -> None."""
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(v or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _set_origin(g):
    ids = [t[0] for t in g.src if t]
    g.origin = max(set(ids), key=ids.count) if ids else None
    return g


def _json_to_dig(j, need_calib=True):
    cal = Calibration()
    for k in AXIS_KEYS:
        p = (j.get("calibration") or {}).get(k.replace("-", "_")) or {}
        px = p.get("pixel") or {}
        if px.get("x") is not None and px.get("y") is not None:          # value may be blank (auto result, unread)
            cal.points[k] = [None if p.get("value") is None else float(p["value"]), float(px["x"]), float(px["y"])]
    u = (j.get("calibration") or {}).get("units") or {}
    cal.unit_x, cal.unit_y = u.get("physics_x") or "", u.get("physics_y") or ""
    sc = j.get("scale") or {}
    cal.log_x, cal.log_y = str(sc.get("x", "")).startswith("log"), str(sc.get("y", "")).startswith("log")
    if need_calib and cal.missing():
        raise ValueError("file has no " + ", ".join(cal.missing()) + " calibration")
    names, groups = j.get("group_names") or {}, []
    for key in sorted((k for k in j if re.fullmatch(r"group\d+_data_points", k)), key=lambda k: int(re.search(r"\d+", k).group())):
        gk = key.replace("_data_points", "")
        live = [p for p in j[key] if (p.get("pixel") or {}).get("x") is not None and p.get("status") != "deleted"]
        g = Group(names.get(gk) or gk, [(float(p["pixel"]["x"]), float(p["pixel"]["y"])) for p in live],
                  [_src_id(p.get("auto_point")) for p in live])
        if live or any(p.get("status") != "deleted" for p in j[key]):
            groups.append(_set_origin(g))
    m = j.get("metadata") or {}
    crop = m.get("figure_crop")
    return Digitization(source=str(m.get("source") or j.get("paper") or ""), page=int(m.get("page") or 1),
                        label=str(j.get("figure") or ""), calib=cal, groups=groups, notes=str(m.get("notes") or ""),
                        crop=tuple(int(v) for v in crop) if crop and len(crop) == 4 else None,
                        figure=str(m.get("figure_name") or ""))


# --------------------------------------------------------------------------- #
# Re-open saved results (so calibration values / pixels can be edited and saved again)
# --------------------------------------------------------------------------- #
def load_results(path, panel=1):
    """Read a saved .xlsx / .csv / .json back. Files saved after editing an auto result come back with the edited
    version (deleted points left out, each point's auto-result origin kept) and the auto result in d.auto.
    A figure-description JSON (schema 2: axis ticks + series in data values) is also read: `panel` picks its panel."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return _load_json(path, panel)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(path)
        ws = wb["annotated"] if "annotated" in wb.sheetnames else wb.active
        d = _table_to_dig([list(r) for r in ws.iter_rows(values_only=True)])
        if "auto" in wb.sheetnames and ws.title != "auto":
            d.auto = _table_to_dig([list(r) for r in wb["auto"].iter_rows(values_only=True)], need_calib=False)
        return d
    with open(path, newline="", encoding="utf-8-sig") as f:
        d = _table_to_dig([r for r in csv.reader(f)])
    ap = auto_csv_path(path)
    if not path.stem.endswith("_auto") and ap.is_file():
        with open(ap, newline="", encoding="utf-8-sig") as f:
            d.auto = _table_to_dig([r for r in csv.reader(f)], need_calib=False)
    return d


def _table_to_dig(rows, need_calib=True):
    meta = {}
    for r in rows:                                                 # metadata: columns H/I (F/G in older files), or
        for kc in (7, 5):                                          # "key, value" lines at the end of a .csv
            if len(r) > kc + 1 and r[kc] in ("source", "page", "figure", "notes", "figure crop", "figure name"):
                meta[str(r[kc])] = r[kc + 1]
        if len(r) == 2 and r[0] in ("source", "page", "figure", "notes", "figure crop", "figure name"):
            meta[r[0]] = r[1]
    def num(v):
        return None if v in (None, "") else float(str(v).replace(",", ""))
    cal, groups = Calibration(), {}
    for r in rows:
        r = (list(r) + [None] * 6)[:6]
        key = str(r[0] or "").strip()
        if key in AXIS_KEYS:
            try:
                x, y = num(r[2]), num(r[3])
                if x is not None and y is not None:
                    cal.points[key] = [num(r[1]), x, y]
            except ValueError:
                pass
        elif key == "physical_unit_x":
            cal.unit_x = str(r[1] or "")
        elif key == "physical_unit_y":
            cal.unit_y = str(r[1] or "")
        elif key == "scale_x":
            cal.log_x = str(r[1]).startswith("log")
        elif key == "scale_y":
            cal.log_y = str(r[1]).startswith("log")
        else:
            m = re.fullmatch(r"group(\d+)_data points", key)
            if m:
                gi = int(m.group(1))
                try:
                    x, y = num(r[2]), num(r[3])
                    if x is None or y is None:
                        raise ValueError
                except (TypeError, ValueError):                 # header row: "groupN_data points | name | x | y"
                    groups.setdefault(gi, Group(str(r[1] or f"group{gi}"))).name = str(r[1] or f"group{gi}")
                    continue
                g = groups.setdefault(gi, Group(f"group{gi}"))
                if str(r[4] or "").strip() == "deleted":         # kept in the file for the record only
                    g.origin = g.origin or -1
                    continue
                g.points.append((x, y)); g.src.append(_src_id(r[5]))
    missing = cal.missing()
    if need_calib and missing:
        raise ValueError("file has no " + ", ".join(missing) + " row(s)")
    keep = [g for k, g in sorted(groups.items()) if g.points or g.origin != -1]   # groups with only deleted points: gone
    crop = [int(float(v)) for v in re.findall(r"-?\d+(?:\.\d+)?", str(meta.get("figure crop") or ""))]
    return Digitization(source=str(meta.get("source") or ""), page=int(float(meta.get("page") or 1)),
                        label=str(meta.get("figure") or ""), calib=cal,
                        groups=[_set_origin(g) for g in keep], notes=str(meta.get("notes") or ""),
                        crop=tuple(crop) if len(crop) == 4 else None, figure=str(meta.get("figure name") or ""))
