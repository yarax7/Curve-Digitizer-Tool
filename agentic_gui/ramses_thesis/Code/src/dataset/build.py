"""Build a clean training table from paper records with a data definition.

A data definition (definitions/*.json) names what the downstream model predicts and what it
predicts it from, like Elhuyar's "data definition" string, but structured:

    {"name": "stress_strain",
     "target": {"name": "stress", "unit": "MPa", "synonyms": ["stress", "σ"]},
     "inputs": [{"name": "strain", "unit": "%", "source": "axis", "required": true, "synonyms": ["strain", "ε"]},
                {"name": "temperature", "unit": "°C", "source": "condition", "required": false,
                 "synonyms": ["T", "temperature"]}],
     "points_per_series": 50}

Matching, per curve:
  * the target and every "axis" input must match one of the curve's two axes: the axis unit must
    have the same dimension as the variable's unit (MPa ~ GPa ~ psi), and the axis label should
    contain a synonym. A synonym with no printed unit is accepted with "unit assumed" in notes.
  * "condition" inputs come from the curve's conditions (legend, panel, caption), matched by
    name synonym or, failing that, by quantity (anything that is a temperature, for °C).
  * values are converted to the definition's units; curves missing a required variable are listed
    with the reason instead of being dropped silently.
"""
import json
import re

from src.context.units import convert, dimension_name, parse_unit
from src.dataset.records import thin


def norm(s):
    return re.sub(r"[^a-z0-9α-ωσεγθ]+", " ", (s or "").lower()).strip()


def load_definition(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d.setdefault("inputs", [])
    for v in [d["target"]] + d["inputs"]:
        v.setdefault("synonyms", [v["name"]])
        v.setdefault("source", "axis" if v is d["target"] else "condition")
        v.setdefault("required", v is d["target"])
        v["quantity"] = dimension_name(v["unit"]) if v.get("unit") and parse_unit(v["unit"]) else v.get("quantity")
    return d


def _syn_hit(label, var):
    """A synonym appears in the label. Symbols of one or two characters ("V", "E", "Q", "T") must be
    the whole label: as a word inside a longer label they match far too much ("bias V", "γ+q")."""
    lab = norm(label)
    for s in var["synonyms"]:
        ns = norm(s)
        if not ns:
            continue
        if len(ns) <= 2:
            if lab == ns:
                return True
        elif f" {ns} " in f" {lab} ":
            return True
    return False


def match_axis(axis, var):
    """(score, note) for an axis against a variable; score 0 means no match."""
    if not axis:
        return 0.0, None
    syn = _syn_hit(axis.get("label"), var)
    unit = axis.get("unit")
    if unit and parse_unit(unit):
        if dimension_name(unit) != var["quantity"]:
            return 0.0, None
        return (1.0, None) if syn else (0.6, "matched by unit only")
    if syn:
        return 0.5, f"no unit on the axis: {var['unit']} assumed"
    return 0.0, None


def convert_axis(value, axis, var):
    if axis.get("unit") and parse_unit(axis["unit"]):
        return convert(value, axis["unit"], var["unit"])
    return value                                      # unit assumed (noted)


def match_condition(conds, var):
    by_name = [c for c in conds if any(norm(c["name"]) == norm(s) for s in var["synonyms"])]
    if var.get("quantity") == "material":
        mats = [c for c in conds if c["quantity"] == "material"]
        return (mats[0]["value"], None) if mats else (None, None)
    pool = by_name or [c for c in conds if c.get("quantity") and c["quantity"] == var.get("quantity")]
    for c in pool:
        if c.get("unit") and var.get("unit"):
            v = convert(c["value"], c["unit"], var["unit"])
            if v is not None:
                return v, None
        elif not c.get("unit") and isinstance(c["value"], (int, float)):
            return c["value"], "condition has no unit: definition unit assumed" if var.get("unit") else None
    return None, None


def build(records, definition):
    d = definition
    axis_vars = [d["target"]] + [v for v in d["inputs"] if v["source"] == "axis"]
    cond_vars = [v for v in d["inputs"] if v["source"] != "axis"]
    cols = ["paper", "figure", "series", "series name"] + [f"{v['name']} [{v['unit']}]" if v.get("unit") else v["name"]
                                                            for v in [d["target"]] + d["inputs"]] + ["confidence", "status", "notes"]
    rows, rejected, used = [], [], 0
    n_pts = d.get("points_per_series", 50)
    for rec in records:
        pid = rec["paper"]["id"]
        for f in rec["figures"]:
            for s in f["series"]:
                where = {"paper": pid, "figure": f["figure"], "series": s["series_id"]}
                if s["status"] == "drop":
                    rejected.append({**where, "reason": "extraction dropped (low confidence)"})
                    continue
                notes, assign = [], {}
                for var in axis_vars:                    # best axis for each axis variable, no reuse
                    best = None
                    for ax in ("x", "y"):
                        if ax in assign.values():
                            continue
                        sc, note = match_axis(s.get(ax), var)
                        if sc and (best is None or sc > best[0]):
                            best = (sc, ax, note)
                    if best:
                        assign[var["name"]] = best[1]
                        if best[2]:
                            notes.append(f"{var['name']}: {best[2]}")
                missing = [v["name"] for v in axis_vars if v["required"] and v["name"] not in assign]
                if missing:
                    labels = f"x='{(s.get('x') or {}).get('label')}' ({(s.get('x') or {}).get('unit')}), " \
                             f"y='{(s.get('y') or {}).get('label')}' ({(s.get('y') or {}).get('unit')})"
                    rejected.append({**where, "reason": f"axes do not match {', '.join(missing)}: {labels}"})
                    continue
                cond_vals = {}
                for var in cond_vars:
                    v, note = match_condition(s.get("conditions", []), var)
                    if v is not None:
                        cond_vals[var["name"]] = v
                        if note:
                            notes.append(f"{var['name']}: {note}")
                missing = [v["name"] for v in cond_vars if v["required"] and v["name"] not in cond_vals]
                if missing:
                    rejected.append({**where, "reason": f"missing required condition(s): {', '.join(missing)}"})
                    continue
                used += 1
                for x, y in thin(s["points"], n_pts):
                    row = {"paper": pid, "figure": f["figure"], "series": s["series_id"], "series name": s.get("name"),
                           "confidence": s["confidence"], "status": s["status"], "notes": "; ".join(notes)}
                    bad = False
                    for var in axis_vars:
                        ax = assign.get(var["name"])
                        if ax is None:
                            continue
                        val = convert_axis(x if ax == "x" else y, s[ax], var)
                        if val is None:
                            bad = True
                        row[cols[4 + ([d["target"]] + d["inputs"]).index(var)]] = val
                    for var in cond_vars:
                        row[cols[4 + ([d["target"]] + d["inputs"]).index(var)]] = cond_vals.get(var["name"])
                    if not bad:
                        rows.append(row)
    return {"definition": d, "columns": cols, "rows": rows, "rejected": rejected, "n_series_used": used}
