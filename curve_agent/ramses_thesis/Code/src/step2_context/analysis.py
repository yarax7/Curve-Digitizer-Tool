"""Step 2 core: read axes, units, tick spacing and legend from one figure crop.

Output schema (see docs/step2_context.md):
  {"figure", "size", "panels": [{"title", "x": AXIS|None, "y": AXIS|None}], "legend", "confidence", "warnings"}
  AXIS = {"label", "label_name", "unit", "tick_labels", "step", "step_uniform", "missing_ticks",
          "scale", "calibration"}
The raw OCR is stored under "_ocr" so the geometry can be re-run without re-reading the image.
"""
import re
import statistics

import numpy as np
from PIL import Image, ImageDraw

from src.step2_context.legend import find_legend
from src.step2_context.ocr import TextItem
from src.step2_context.ticks import (calibrate, find_axis_candidates, parse_number, power_of_ten_values,
                                     split_merged_lines)

MIN_STRIP_PX = 14      # narrowest left strip worth a rotated OCR pass for the y label
CENTER_TOL = 0.25      # an x label is "centered" if within this fraction of plot width from the center
LABEL_REACH = 8.0      # an axis label sits within this many tick-label heights of its tick labels


def split_unit(label):
    """(name, unit) from labels such as 'Stress (MPa)', 'Strain [%]', 'Load / kN', 'Stress, MPa',
    'Potential [V] vs. Na/Na+' (a bracketed unit wins over text after it)."""
    from src.context.units import parse_unit
    name, unit = _split_unit_rules(label)
    if unit is None or parse_unit(unit) is None:
        return bracket_unit(label) or (name, unit)
    return name, unit


def bracket_unit(label):
    """(name, unit) when a bracketed part of the label is a known unit and a name remains beside it
    ('Potential [V] vs. Na+'); None otherwise (a bare '(d)' is a panel label, not days)."""
    from src.context.units import parse_unit
    for m in re.finditer(r"[(\[]\s*([^()\[\]]{1,15}?)\s*[)\]]", label or ""):
        rest = re.sub(r"\s+", " ", label[:m.start()] + " " + label[m.end():]).strip(" ,")
        if len(re.findall(r"[A-Za-zα-ωΑ-Ω]", rest)) >= 2 and parse_unit(m.group(1)) is not None:
            return rest, m.group(1).strip()
    return None


def _split_unit_rules(label):
    text = label.strip()
    m = re.fullmatch(r"(.*?)\s*[\(\[]\s*([^\)\]]+?)\s*[\)\]]\s*", text)
    if m and m.group(1):
        return m.group(1).strip(), m.group(2).strip()
    m = re.fullmatch(r"(.*?)\s*/\s*([^/]{1,14})", text)
    if m and m.group(1):
        return m.group(1).strip(), m.group(2).strip()
    m = re.fullmatch(r"(.*?),\s*([^,]{1,10})", text)
    if m and m.group(1):
        return m.group(1).strip(), m.group(2).strip()
    return text, None


_MULT = [re.compile(r"^\s*(?:[x×]\s*)?1?\s*[eE]\s*([-+−]?\d{1,3})\s*$"),
         re.compile(r"^\s*[x×]?\s*10\s*\^\s*([-+−]?\d{1,3})\s*$"),
         re.compile(r"^\s*[x×]\s*10\s*([-+−]?\d{1,3})\s*$")]


def multiplier_exponent(text):
    """Exponent of an axis multiplier such as '1e22', '1e-3', '×10^3', 'x10-3'; None otherwise."""
    for rx in _MULT:
        m = rx.match(text or "")
        if m:
            return int(m.group(1).replace("−", "-"))
    return None


def _axis_dict(run, axis):
    cal = calibrate(run, axis)
    if cal is None:
        return None
    kept = cal.pop("kept")
    ticks = []
    for (it, v), k in zip(run, kept):
        ticks.append({"text": it.text, "value": v, "px": round(it.cx if axis == "x" else it.cy, 1),
                      "box": [round(b, 1) for b in it.box], "kept": k, "ocr_conf": round(it.conf, 3)})
    return {"label": None, "label_name": None, "unit": None, "tick_labels": ticks,
            "step": cal.pop("step"), "step_uniform": cal.pop("step_uniform"),
            "missing_ticks": cal.pop("missing_ticks"),
            "scale": cal.pop("scale"), "calibration": cal}


def _run_stats(run):
    return {
        "left": min(it.box[0] for it, _ in run), "right": max(it.box[2] for it, _ in run),
        "top": min(it.box[1] for it, _ in run), "bottom": max(it.box[3] for it, _ in run),
        "cy": statistics.mean(it.cy for it, _ in run), "cx": statistics.mean(it.cx for it, _ in run),
        "first_cx": min(it.cx for it, _ in run), "last_cx": max(it.cx for it, _ in run),
        "first_cy": min(it.cy for it, _ in run), "last_cy": max(it.cy for it, _ in run),
        "h": statistics.median(it.h for it, _ in run),
    }


def _pair_panels(x_runs, y_runs):
    """Pair each y-tick column with an x-tick row below it whose ticks start just right of that column.
    Ranking by vertical distance first and horizontal gap second keeps side-by-side panels, which
    all share one x row height, from stealing each other's x axis. Unpaired runs become half panels."""
    panels, used = [], set()
    stats_y = [(yr, _run_stats(yr)) for yr in y_runs]
    for yr, ys in sorted(stats_y, key=lambda t: (round(t[1]["first_cy"] / 20), t[1]["right"])):
        best, best_key = None, None
        for k, xr in enumerate(x_runs):
            if k in used:
                continue
            xs = _run_stats(xr)
            if xs["cy"] < ys["last_cy"] - ys["h"] or xs["last_cx"] <= ys["right"]:
                continue
            gap = xs["first_cx"] - ys["right"]
            if gap < -3 * ys["h"]:
                continue
            key = (int((xs["cy"] - ys["last_cy"]) / (3 * ys["h"])), gap)
            if best_key is None or key < best_key:
                best, best_key = k, key
        if best is not None:
            used.add(best)
        panels.append({"xrun": x_runs[best] if best is not None else None, "yrun": yr})
    for k, xr in enumerate(x_runs):
        if k not in used:
            panels.append({"xrun": xr, "yrun": None})
    return panels


def _panel_geometry(p, W, H):
    xs = _run_stats(p["xrun"]) if p["xrun"] else None
    ys = _run_stats(p["yrun"]) if p["yrun"] else None
    if xs:
        # only just past the outer tick labels: a wider margin reaches into the next panel's y label
        left, right = xs["first_cx"] - 0.6 * xs["h"], xs["last_cx"] + 0.6 * xs["h"]
    else:
        left, right = ys["right"], W
    if ys:
        sp = (ys["last_cy"] - ys["first_cy"]) / max(len(p["yrun"]) - 1, 1)
        top, bottom = ys["first_cy"] - sp / 2, ys["last_cy"] + sp / 2
    else:
        top, bottom = 0, xs["cy"]
    if ys:
        left = min(left, ys["right"])
    return {"left": left, "right": right, "top": top, "bottom": bottom,
            "xrow_cy": xs["cy"] if xs else bottom, "xrow_h": xs["h"] if xs else 10,
            "ycol_left": ys["left"] if ys else left, "ytick_h": ys["h"] if ys else 10}


def _in_plot(it, g):
    return g["left"] <= it.cx <= g["right"] and g["top"] <= it.cy <= g["bottom"]


def _to_dicts(items):
    return [{"text": it.text, "box": [round(b, 1) for b in it.box], "conf": round(it.conf, 3)} for it in items]


def _from_dicts(ds):
    return [TextItem(text=d["text"], box=d["box"], conf=d.get("conf", 1.0)) for d in ds]


def analyze_figure(img: Image.Image, ocr, name="", cache=None):
    """ocr: an object with .read(img, rotate_cw=False). cache: a previous result's "_ocr" dict (or a
    legacy dict with "_all_text") to reuse instead of re-reading the image."""
    img = img.convert("RGB")
    W, H = img.size
    arr = np.asarray(img)
    warnings = []

    if cache and cache.get("main") is not None:
        items = _from_dicts(cache["main"])
    else:
        items = ocr.read(img)
    raw_items = items                      # cached as read; splitting below is part of the analysis
    items = split_merged_lines(items)
    p10 = power_of_ten_values(items)
    nums = [(it, p10.get(id(it), parse_number(it.text))) for it in items]
    numeric = [(it, v) for it, v in nums if v is not None]
    text_items = [it for it, v in nums if v is None]

    x_runs, y_runs = find_axis_candidates(numeric)
    pairs = _pair_panels(x_runs, y_runs)
    geoms = [_panel_geometry(p, W, H) for p in pairs]
    order = sorted(range(len(pairs)), key=lambda k: (round(geoms[k]["top"] / 20), geoms[k]["left"]))
    pairs, geoms = [pairs[k] for k in order], [geoms[k] for k in order]

    # Rotated pass: y labels usually read bottom-to-top, so OCR the strip left of the y tick labels rotated
    # One strip per panel: from the nearest panel on its left (or the image edge) to its own y tick labels
    strips = []
    for p, g in zip(pairs, geoms):
        if not p["yrun"]:
            continue
        x1 = int(g["ycol_left"])
        span = g["bottom"] - g["top"]
        lefts = [gg["right"] for gg in geoms if gg is not g and gg["right"] <= x1
                 and gg["top"] < g["bottom"] and gg["bottom"] > g["top"]]
        x0 = int(max(lefts, default=0))
        y0, y1 = int(max(0, g["top"] - 0.2 * span)), int(min(H, g["bottom"] + 0.2 * span))
        if x1 - x0 >= MIN_STRIP_PX and y1 - y0 >= MIN_STRIP_PX:
            strips.append([x0, y0, x1, y1])

    rot_items = []
    cached_strips = (cache or {}).get("rot_strips")
    if strips:
        if cached_strips is not None and len(cached_strips) == len(strips) and all(
                abs(a - b) <= 3 for s, c in zip(strips, cached_strips) for a, b in zip(s, c)):
            rot_items = _from_dicts(cache.get("rot", []))
        else:
            for x0, y0, x1, y1 in strips:
                for it in ocr.read(img.crop((x0, y0, x1, y1)), rotate_cw=True):
                    it.box = [it.box[0] + x0, it.box[1] + y0, it.box[2] + x0, it.box[3] + y0]
                    rot_items.append(it)
        text_items += [it for it in rot_items if parse_number(it.text) is None]

    # Legend first: text with a swatch to its left is a legend entry, never a title or axis label
    legend_entries = find_legend(arr, text_items)
    legend_boxes = {tuple(e["box"]) for e in legend_entries}
    remaining = [it for it in text_items if tuple(round(v, 1) for v in it.box) not in legend_boxes]

    panels_out = []
    for p, g in zip(pairs, geoms):
        panel = {"title": None, "panel_label": None, "x": None, "y": None, "annotations": [],
                 # tick-bounded plot area [left, top, right, bottom] in figure pixels (Step 3 uses it)
                 "plot_box": [round(g["left"], 1), round(g["top"], 1), round(g["right"], 1), round(g["bottom"], 1)]}
        if p["xrun"]:
            panel["x"] = _axis_dict(p["xrun"], "x")
        if p["yrun"]:
            panel["y"] = _axis_dict(p["yrun"], "y")
        panels_out.append(panel)

    # numbers that are real ticks; a number rejected from a tick run (e.g. "1e22" sitting just above
    # the top y tick) stays available as an axis multiplier
    used_ids = set()
    for p, panel in zip(pairs, panels_out):
        for ax, key in (("x", "xrun"), ("y", "yrun")):
            if p[key] and panel[ax]:
                used_ids |= {id(it) for (it, _), t in zip(p[key], panel[ax]["tick_labels"]) if t["kept"]}

    # Assign the remaining text to titles / axis labels by position
    claimed = set()
    labels_seen = []  # (text, box, role) for the debug overlay
    for idx, (panel, g) in enumerate(zip(panels_out, geoms)):
        prev_row = geoms[idx - 1]["xrow_cy"] if idx > 0 and geoms[idx - 1]["top"] < g["top"] - 5 else -1e9
        plot_w = max(g["right"] - g["left"], 1)
        plot_cx = (g["left"] + g["right"]) / 2
        next_top = min((gg["top"] for gg in geoms[idx + 1:] if gg["top"] > g["bottom"]), default=1e9)

        def free(it): return id(it) not in claimed
        inside = lambda it: g["left"] <= it.cx <= g["right"] and g["top"] <= it.cy <= g["bottom"]

        # title: nearest text above the plot top, below the previous panel's x tick row
        cands = [it for it in remaining if free(it) and not inside(it) and it.cy < g["top"] and it.cy > prev_row + 0.5 * g["xrow_h"]
                 and g["left"] - 0.4 * plot_w <= it.cx <= g["right"] + 0.4 * plot_w]
        if cands:
            t = min(cands, key=lambda it: g["top"] - it.cy)
            panel["title"] = t.text
            claimed.add(id(t))
            labels_seen.append((t.text, t.box, "title"))

        # x label: centered text just below this panel's x tick row, before the next panel's plot
        if panel["x"]:
            cands = [it for it in remaining if free(it) and g["xrow_cy"] + 0.6 * g["xrow_h"] < it.cy < next_top
                     and it.cy - g["xrow_cy"] <= LABEL_REACH * g["xrow_h"]
                     and abs(it.cx - plot_cx) <= CENTER_TOL * plot_w]
            if cands:
                t = min(cands, key=lambda it: it.cy - g["xrow_cy"])
                panel["x"]["label"] = t.text
                claimed.add(id(t))
                labels_seen.append((t.text, t.box, "label"))

        # y label: text immediately left of the y tick labels, within the panel's vertical span,
        # and never text that sits inside some panel's plot area (annotations of a neighbouring panel)
        if panel["y"]:
            span = g["bottom"] - g["top"]
            cands = [it for it in remaining if free(it) and not any(_in_plot(it, gg) for gg in geoms)
                     and it.box[2] <= g["ycol_left"] + 2
                     and g["ycol_left"] - it.box[2] <= LABEL_REACH * g["ytick_h"]
                     and g["top"] - 0.2 * span <= it.cy <= g["bottom"] + 0.2 * span]
            if cands:
                t = max(cands, key=lambda it: it.box[2])
                panel["y"]["label"] = t.text
                claimed.add(id(t))
                labels_seen.append((t.text, t.box, "label"))

        for ax in ("x", "y"):
            if panel[ax] and panel[ax]["label"]:
                panel[ax]["label_name"], panel[ax]["unit"] = split_unit(panel[ax]["label"])

        # axis multiplier printed beside the ticks ("1e22" above the y axis, "×10^3" at the end of the
        # x axis, as matplotlib/Origin do): tick labels then mean value × multiplier
        for ax in ("x", "y"):
            a = panel[ax]
            if not a or a["scale"] == "log":
                continue
            for it in items:
                if id(it) in used_ids or id(it) in claimed:
                    continue
                e = multiplier_exponent(it.text)
                if e is None:
                    continue
                if ax == "y":
                    near = (g["top"] - 4 * g["ytick_h"] <= it.cy <= g["top"] + g["ytick_h"]
                            and g["ycol_left"] - 3 * g["ytick_h"] <= it.cx <= g["left"] + 0.35 * plot_w)
                else:
                    near = (abs(it.cy - g["xrow_cy"]) <= 3 * g["xrow_h"] and it.cx >= g["right"] - 0.15 * plot_w)
                if near:
                    a["multiplier"] = 10.0 ** e
                    claimed.add(id(it))
                    labels_seen.append((it.text, it.box, "label"))
                    break

        # panel label such as (a) / (b): short text below the panel, centered under it
        below = [it for it in remaining if free(it) and re.fullmatch(r"\(?[A-Za-z]\)?", it.text.strip())
                 and it.cy > g["xrow_cy"] and it.cy < next_top and abs(it.cx - plot_cx) <= CENTER_TOL * plot_w]
        if below:
            t = min(below, key=lambda it: it.cy)
            panel["panel_label"] = t.text.strip()
            claimed.add(id(t))

        # remaining text inside the plot area (curve names, regime labels...) is kept as annotations
        panel["annotations"] = [it.text for it in remaining if free(it) and inside(it)
                                and sum(c.isalnum() for c in it.text) >= 2]

    # Confidence: mean over the two axes of every panel (a missing axis counts 0) so one gap does not
    # zero the whole figure; warnings say exactly what is missing
    confs = []
    if not panels_out:
        warnings.append("no numeric tick labels found: not a recognizable plot, or ticks were not read")
    for i, panel in enumerate(panels_out, 1):
        tag = f"panel {i}"
        for ax in ("x", "y"):
            a = panel[ax]
            if a is None:
                warnings.append(f"{tag}: {ax} axis ticks not found")
                confs.append(0.0)
                continue
            kept = [t for t in a["tick_labels"] if t["kept"]]
            dropped = len(a["tick_labels"]) - len(kept)
            if dropped:
                warnings.append(f"{tag}: {ax} axis dropped {dropped} inconsistent tick(s) (likely OCR misread)")
            r2 = a["calibration"]["r2"]
            if r2 < 0.999:
                warnings.append(f"{tag}: {ax} axis calibration R2={r2}")
            if a["scale"] == "linear" and not a["step_uniform"]:
                warnings.append(f"{tag}: {ax} axis tick steps are not uniform")
            if a["missing_ticks"]:
                warnings.append(f"{tag}: {ax} axis has {a['missing_ticks']} unread tick label(s) between the ones found")
            base = statistics.mean(t["ocr_conf"] for t in kept) if kept else 0.0
            confs.append(base * (1.0 if r2 >= 0.999 else 0.7 if r2 >= 0.99 else 0.4))
    if len(legend_entries) == 1:
        warnings.append("legend has a single entry (may be a false positive)")

    return {
        "figure": name,
        "size": [W, H],
        "panels": panels_out,
        "legend": {"present": bool(legend_entries), "entries": legend_entries},
        "confidence": round(statistics.mean(confs), 3) if confs else 0.0,
        "warnings": warnings,
        "_labels": [{"text": t, "box": [round(v, 1) for v in b], "role": r} for t, b, r in labels_seen],
        "_ocr": {"main": _to_dicts(raw_items), "rot": _to_dicts(rot_items), "rot_strips": strips},
    }


def draw_debug(img, result):
    """Overlay: green/red tick boxes, blue titles, magenta axis labels, orange legend."""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for panel in result["panels"]:
        for ax in ("x", "y"):
            a = panel[ax]
            if a:
                for t in a["tick_labels"]:
                    d.rectangle(t["box"], outline="green" if t["kept"] else "red", width=2)
    for lab in result["_labels"]:
        d.rectangle(lab["box"], outline="blue" if lab["role"] == "title" else "magenta", width=2)
    for e in result["legend"]["entries"]:
        d.rectangle(e["box"], outline="orange", width=2)
        d.rectangle(e["swatch"]["bbox"], outline="orange", width=2)
    return out
