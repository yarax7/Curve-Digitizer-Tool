"""Ask: a researcher's request in words -> rows of values with where each one came from.

    from src.ask.answer import ask
    result = ask("mechanical properties of Mg-2Zn-1Mn", ["2604.19939"], records=records)

Steps: parse the request (rules; optional language model), read tables, figure curves (from the run's
paper records) and text, keep rows about the requested material, cross-check values found by two
sources, sort. Every row keeps its location, the raw cell, the method(s) and notes.
"""
import re

from src.ask import parse as P
from src.ask import sources as S
from src.common import paths
from src.dataset.records import status_for


def _title(pid):
    for m in paths.load_json(paths.MANIFEST, default=[]):
        if m["id"] == pid:
            return m.get("title") or ""
    return ""


def _mat_key(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _mentions(pid, materials):
    import pymupdf
    text = _mat_key(" ".join(p.get_text() for p in pymupdf.open(paths.pdf_path(pid))))
    return any(_mat_key(m) and _mat_key(m) in text for m in materials)


def material_match(row, materials, title):
    """Where the requested material appears for this row: 'sample', 'context', 'paper', or None."""
    if not materials:
        return "any"
    for m in materials:
        k = _mat_key(m)
        if not k:
            continue
        if k in _mat_key(row.get("sample")) or k in _mat_key(row.get("material")):
            return "sample"
        if k in _mat_key(row.get("context")):
            return "context"
        if k in _mat_key(title):
            return "paper"
    return None


def cross_check(rows):
    """A value stated in the text and also found in a table (same paper, property, value within 0.5%)
    is confirmed by two sources: both rows gain 0.1 confidence."""
    tables = [r for r in rows if r["source"] == "table"]
    for r in rows:
        if r["source"] != "text":
            continue
        for t in tables:
            if t["paper"] == r["paper"] and t["property"] == r["property"] and t["value"] is not None and r["value"] is not None \
                    and abs(t["value"] - r["value"]) <= 0.005 * max(1e-9, abs(t["value"])):
                for x, other in ((r, t), (t, r)):
                    if "text" not in x["methods"] or x is r:
                        x["confidence"] = round(min(1.0, x["confidence"] + 0.1), 2)
                        x["status"] = status_for(x["confidence"])
                        x["notes"].append(f"also found in the {other['source']} ({other['location']})")
                        x["methods"] = list(dict.fromkeys(x["methods"] + [f"{other['source']} agrees"]))
                if not r.get("sample"):
                    r["sample"] = t["sample"]
                break
    return rows


def ask(prompt, paper_ids, records=None, llm=None, log=print):
    q = P.parse(prompt, llm=llm)
    rows = []
    if not q["properties"]:
        return {"query": q, "rows": [], "message": "No known property in the request. Try e.g. 'yield strength', "
                "'hardness', 'band gap', or a group such as 'mechanical properties'."}
    recs = {r["paper"]["id"]: r for r in (records or [])}
    for pid in paper_ids:
        found = []
        if "tables" in q["sources"]:
            found += S.from_tables(pid, q)
        if "figures" in q["sources"] and pid in recs:
            found += S.from_figures(recs[pid], q)
        if "text" in q["sources"]:
            found += S.from_text(pid, q)
        title = _title(pid)
        for r in found:
            r["material_match"] = material_match(r, q["materials"], title)
        kept = [r for r in found if r["material_match"]]
        if q["materials"] and not kept and _mentions(pid, q["materials"]):
            # the paper is about the material, but no value is tied to it (e.g. bar chart categories):
            # return the paper's values for a person to check instead of nothing
            for r in found:
                r["material_match"] = "paper text"
                r["confidence"] = min(r["confidence"], 0.6)
                r["status"] = status_for(r["confidence"])
                r["notes"].append(f"{', '.join(q['materials'])} is named in the paper but not next to this value")
            kept = found
        log(f"{pid}: {len(kept)} value(s) ({len(found) - len(kept)} about other materials left out)")
        rows += kept
    rows = cross_check(rows)
    order = {"accept": 0, "review": 1, "drop": 2}
    rows.sort(key=lambda r: (order[r["status"]], r["paper"], r["property"], r["source"], r["location"]))
    by = {}
    for r in rows:
        by.setdefault(r["property"], {"accept": 0, "review": 0, "drop": 0})[r["status"]] += 1
    return {"query": q, "rows": rows, "summary": by}
