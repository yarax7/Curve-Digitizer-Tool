"""Write paper records to an Excel workbook (one per run) and JSON files (one per paper).

Sheets
  Papers   one row per paper
  Figures  one row per curve figure: page, class, method (tier), caption, review flag
  Series   one row per curve: name, axes with units, conditions, confidence, status
  Points   long format, one row per point: the training-ready core (thinned to 400 points per
           series to stay well inside Excel's row limit; the JSON keeps every point)
  Tables   validated tables from the papers' text, one block per table
  Review   everything that needs a human, with the reason
  Dataset  (only with a data definition) one row per point in the definition's variables
"""
import json
import os

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from src.dataset.records import thin

HEADER_FILL = PatternFill("solid", fgColor="DCE6F0")


def _conds_text(conds):
    out = []
    for c in conds:
        out.append(f"{c['name']}={c['value']}{(' ' + c['unit']) if c.get('unit') else ''}")
    return "; ".join(out)


def _sheet(wb, title, header, rows, widths=None):
    ws = wb.create_sheet(title)
    ws.append(header)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
    for r in rows:
        ws.append(r)
    ws.freeze_panes = "A2"
    for i, h in enumerate(header, 1):
        ws.column_dimensions[get_column_letter(i)].width = (widths or {}).get(h, max(10, min(40, len(h) + 4)))
    return ws


def write_json(records, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for r in records:
        with open(os.path.join(out_dir, f"{r['paper']['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1, ensure_ascii=False)


ANSWER_COLS = ["paper", "property", "value", "unit", "sample", "material", "versus", "versus value", "versus unit",
               "uncertainty", "source", "location", "raw", "raw unit", "methods", "confidence", "status", "notes", "context"]


def answer_rows(answer):
    return [[r["paper"], r["property"], r["value"], r["unit"], r.get("sample"), r.get("material"), r.get("versus"),
             r.get("versus_value"), r.get("versus_unit"), r.get("uncertainty"), r["source"], r["location"],
             str(r.get("raw")), r.get("raw_unit"), ", ".join(r.get("methods", [])), r["confidence"], r["status"],
             "; ".join(r.get("notes", [])), (r.get("context") or "")[:300]] for r in answer["rows"]]


def write_excel(records, path, dataset=None, answer=None):
    wb = Workbook()
    wb.remove(wb.active)
    papers, figures, series, points, review, tables = [], [], [], [], [], []
    for rec in records:
        p = rec["paper"]
        papers.append([p["id"], p.get("title"), p.get("field"), p.get("published"), p.get("primary_category"),
                       len(rec["figures"]), sum(len(f["series"]) for f in rec["figures"])])
        for f in rec["figures"]:
            cap = (f.get("caption") or {}).get("text") or ""
            figures.append([p["id"], f["figure"], f["page"], f.get("class"), f.get("tier"), len(f["series"]),
                            "yes" if f.get("needs_review") else "no", cap[:500]])
            if f.get("needs_review"):
                review.append([p["id"], f["figure"], "", "figure", "; ".join(f.get("review_reasons", []))[:500]])
            for s in f["series"]:
                x, y = s.get("x") or {}, s.get("y") or {}
                series.append([p["id"], f["figure"], s["series_id"], s.get("name"), s["kind"],
                               x.get("label"), x.get("unit"), x.get("quantity"), x.get("scale"),
                               y.get("label"), y.get("unit"), y.get("quantity"), y.get("scale"),
                               _conds_text(s.get("conditions", [])), s["n_points"], s["confidence"], s["status"],
                               "; ".join(s.get("notes", []))])
                if s["status"] != "accept":
                    review.append([p["id"], f["figure"], s["series_id"], s["status"],
                                   "; ".join(s.get("notes", [])) or f"confidence {s['confidence']}"])
                if s["status"] == "drop":
                    continue
                for k, (xv, yv) in enumerate(thin(s["points"])):
                    points.append([p["id"], f["figure"], s["series_id"], s.get("name"), k, xv, yv,
                                   x.get("unit"), y.get("unit"), s["status"]])
        for t in rec.get("tables", []):
            if t["status"] == "drop":
                continue
            tables.append([p["id"], t["table_id"], t["page"], t["status"], "; ".join(t["reasons"]), None])
            for row in t["rows"]:
                tables.append([None, None, None, None, None] + [" | ".join(c or "" for c in row)])
            if t["status"] == "review":
                review.append([p["id"], t["table_id"], "", "table", "; ".join(t["reasons"])])

    _sheet(wb, "Papers", ["paper", "title", "field", "published", "category", "curve figures", "series"], papers,
           {"title": 60})
    _sheet(wb, "Figures", ["paper", "figure", "page", "class", "method", "series", "needs review", "caption"], figures,
           {"caption": 80})
    _sheet(wb, "Series", ["paper", "figure", "series", "name", "kind", "x label", "x unit", "x quantity", "x scale",
                          "y label", "y unit", "y quantity", "y scale", "conditions", "points", "confidence",
                          "status", "notes"], series, {"conditions": 50, "notes": 40})
    _sheet(wb, "Points", ["paper", "figure", "series", "name", "i", "x", "y", "x unit", "y unit", "status"], points)
    _sheet(wb, "Tables", ["paper", "table", "page", "status", "reasons", "row"], tables, {"row": 100, "reasons": 40})
    _sheet(wb, "Review", ["paper", "figure/table", "series", "what", "reason"], review, {"reason": 90})
    if dataset is not None:
        cols = dataset["columns"]
        _sheet(wb, "Dataset", cols, [[r.get(c) for c in cols] for r in dataset["rows"]])
        _sheet(wb, "Dataset - not used", ["paper", "figure", "series", "reason"],
               [[r["paper"], r["figure"], r["series"], r["reason"]] for r in dataset["rejected"]], {"reason": 90})
        info = wb.create_sheet("Definition")
        info.append(["data definition", dataset["definition"]["name"]])
        info.append(["description", dataset["definition"].get("description", "")])
        info.append(["rows", len(dataset["rows"])])
        info.append(["series used / not used", f"{dataset['n_series_used']} / {len(dataset['rejected'])}"])
    if answer is not None:
        ws = _sheet(wb, "Answer", ANSWER_COLS, answer_rows(answer), {"notes": 50, "context": 60, "location": 30})
        wb.move_sheet("Answer", offset=-len(wb.sheetnames) + 1)            # first sheet: what was asked for
        q = answer["query"]
        info = wb.create_sheet("Request")
        for k in ("prompt", "properties", "materials", "versus", "sources", "method", "unmatched"):
            v = q.get(k)
            info.append([k, ", ".join(v) if isinstance(v, list) else v])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wb.save(path)
    return {"papers": len(papers), "figures": len(figures), "series": len(series), "points": len(points),
            "review": len(review), "tables": sum(1 for t in tables if t[0])}
