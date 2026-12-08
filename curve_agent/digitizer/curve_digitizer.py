#!/usr/bin/env python3
"""
curve_digitizer.py
------------------
Data model, page images and file formats of the curve digitizer, in this layout (one sheet per figure):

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
PDF pages are rendered at RENDER_DPI = 144. y grows downward, so pixel_unit_y is normally negative.
For a log axis the same formulas are applied to log10(value) (marked scale = log10).

Two ways to fill it:
  * Auto-digitize   the thesis pipeline (agent_bridge.py -> gui_worker.py -> Tesis/Code):
                    vector PDFs exactly, pictures with his trained curve model / colour tracing.
  * by hand         click the four calibration points and the data points in the GUI
                    (curve_digitizer_gui.py).

The automatic readers that used to live here (PDF vector reader, image analysis, OCR) are replaced by the
thesis pipeline; the original file is kept as curve_digitizer_original.py.
"""
import csv, math, re, unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pdfplumber
from PIL import Image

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

# Page images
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
# Units in axis titles (also used when reading figure-description JSON files)
# --------------------------------------------------------------------------- #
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
