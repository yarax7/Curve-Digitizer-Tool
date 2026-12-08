"""The paper record: one JSON document per paper that every agent fills in and every export reads.

    {"paper": {...manifest row...},
     "figures": [{"figure", "page", "class", "tier", "caption", "conditions", "panels", "series",
                  "status", "confidence", "review_reasons", "trace"}],
     "tables": [...validated tables...]}

A series carries its axes (label, unit, quantity, scale), its conditions (from the legend entry,
the panel label/title and the matching part of the caption), its points in data units, a
confidence and a status. Confidence policy (Elhuyar-style):
    >= ACCEPT  accept     < DROP  drop (reason kept)     in between  review
"""
import re

from src.context.conditions import merge, parse_conditions
from src.context.units import dimension_name, parse_unit, reference_electrode
from src.step2_context.analysis import bracket_unit

ACCEPT, DROP = 0.75, 0.35
MIN_CURVE_POINTS = 5
MAX_POINTS_SHEET = 400          # points per series in the Excel sheet; the JSON keeps all of them


def status_for(conf):
    return "accept" if conf >= ACCEPT else ("drop" if conf < DROP else "review")


def fix_per_area(label, unit):
    """'Current density (mA cm2)': text extraction often drops the superscript minus of cm⁻².
    When the label says 'density' and the unit multiplies by an area, it must divide by it."""
    if unit and label and "densit" in label.lower() and "/" not in unit:
        m = re.fullmatch(r"\s*(\S+)\s*(c?m|mm|μm)\s*2\s*", unit)
        if m:
            return f"{m.group(1)} {m.group(2)}-2"
    return unit


def axis_info(axis):
    if not axis:
        return None
    label = axis.get("label_name") or axis.get("label")
    unit = axis.get("unit")
    if axis.get("label") and (unit is None or parse_unit(unit) is None):
        hit = bracket_unit(axis["label"])          # e.g. 'Potential [V] vs. Na+' stored with unit 'Na'
        if hit:
            label, unit = hit
    unit = fix_per_area(axis.get("label") or label, unit)
    return {"label": label, "unit": unit, "quantity": dimension_name(unit) if unit else None,
            "reference": reference_electrode(axis.get("label") or ""), "scale": axis.get("scale")}


def caption_by_panel(caption):
    """Split '(a) ... (b) ...' captions so each panel only gets its own conditions."""
    parts = re.split(r"\(([a-h])\)", caption or "")
    if len(parts) < 4:
        return {}
    return {f"({parts[i]})": parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def thin(points, n=MAX_POINTS_SHEET):
    if len(points) <= n:
        return points
    step = len(points) / n
    return [points[int(i * step)] for i in range(n)] + [points[-1]]


def series_confidence(res, s):
    v = res.get("verification") or {}
    support = (v.get("series_support") or {}).get(s["id"])
    jump = (v.get("trace_jump_rate") or {}).get(s["id"]) or 0.0
    base = 0.95 if res["tier"].startswith(("A", "B")) else 0.7
    if support is not None and support < 0.8:
        base -= 0.35
    if jump > 0.05:
        base -= 0.3
    if s.get("name") is None:
        base -= 0.05
    n = sum(len(p) for p in s["paths"])
    if s["kind"] in ("trace", "line") and n < MIN_CURVE_POINTS:
        base = min(base, 0.3)              # a 2-4 point "curve" is a fragment, not a curve
    return round(max(0.0, min(1.0, base)), 3)


def figure_record(pid, rec, res, caption):
    """Turn a Step 3 result (+ caption) into the record's figure entry."""
    cap_text = caption.get("text", "") if caption else ""
    fig_conditions = parse_conditions(cap_text, source=f"caption ({caption.get('source')})") if cap_text else []
    by_panel = caption_by_panel(cap_text)
    panels = [{"x": axis_info(p.get("x")), "y": axis_info(p.get("y")), "title": p.get("title"),
               "panel_label": p.get("panel_label")} for p in res.get("panels", [])]
    series = []
    for s in res.get("series", []):
        p = panels[s["panel"] - 1] if 0 < s["panel"] <= len(panels) else {"x": None, "y": None}
        own = parse_conditions(s.get("name"), "legend") if s.get("name") else []
        pan = parse_conditions(p.get("title"), "panel title") if p.get("title") else []
        cap_part = by_panel.get(p.get("panel_label") or "", "")
        cap_conds = parse_conditions(cap_part, "caption (this panel)") if cap_part else fig_conditions
        pts = [pt for path in s["paths"] for pt in path]
        conf = series_confidence(res, s)
        series.append({
            "series_id": s["id"], "panel": s["panel"], "name": s.get("name"), "kind": s["kind"],
            "x": p["x"], "y": p["y"],
            "conditions": merge(own, pan, cap_conds),
            "n_points": len(pts), "points": pts,
            "confidence": conf, "status": status_for(conf),
            "notes": [f"fragment: only {len(pts)} points traced"] if s["kind"] in ("trace", "line") and len(pts) < MIN_CURVE_POINTS else [],
        })
    reasons = list(res.get("warnings", []))
    return {
        "figure": rec["file"][:-4], "page": rec["page"], "class": rec.get("class"),
        "tier": res.get("tier"), "caption": caption, "conditions": fig_conditions,
        "panels": panels, "series": series,
        "needs_review": bool((res.get("verification") or {}).get("needs_review")),
        "review_reasons": reasons, "trace": [],
    }
