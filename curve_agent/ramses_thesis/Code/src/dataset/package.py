"""The dataset package: what one run hands over, in plain files (format described in
docs/dataset_format.md).

    <out>/manifest.json   format version, inputs (with SHA-256), models, settings, counts
    <out>/series.csv      one row per extracted curve
    <out>/points.csv      one row per data point (all points; long format, training-ready)
    <out>/tables.csv      validated tables from the text, one row per table row
    <out>/micrographs.csv (if micrographs were analysed) scale bar, nm/px, experimental particle sizes
    <out>/dataset.csv     (with a data definition) one row per point in the definition's variables
    <out>/answer.csv      (with a request) one row per value that answers it
    <out>/dataset.xlsx    the same content as an Excel workbook (Points thinned to 400 per curve)
    <out>/papers/<id>.json  the full record per paper (axes, conditions, agent trace)
"""
import csv
import datetime
import hashlib
import json
import os
import platform
import subprocess

from src.common import paths

FORMAT = "figure-dataset/1.0"

SERIES_COLS = ["paper", "figure", "page", "panel", "series", "name", "kind", "method", "x_label", "x_unit",
               "x_quantity", "x_scale", "y_label", "y_unit", "y_quantity", "y_scale", "conditions", "n_points",
               "confidence", "status", "notes"]
POINT_COLS = ["paper", "figure", "panel", "series", "name", "i", "x", "y", "x_unit", "y_unit", "method",
              "confidence", "status"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=paths.ROOT, capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=paths.ROOT, capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return (out.stdout.strip() + ("+uncommitted" if dirty else "")) or None
    except Exception:
        return None


def _write(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # BOM: Excel opens UTF-8 correctly
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def _conds(cs):
    return json.dumps([{k: c.get(k) for k in ("name", "value", "unit", "source")} for c in cs], ensure_ascii=False) if cs else ""


def models_used():
    from src.curve_model import infer
    out = {"figure detection (surya layout)": "vikp/surya_layout3", "text detection (surya)": "vikp/surya_det3",
           "OCR (surya)": "vikp/surya_rec2", "figure classifier (CLIP)": "openai/clip-vit-base-patch32"}
    if infer.available():
        p = infer.model_path()
        out["curve model"] = {"file": os.path.relpath(p, paths.ROOT), "sha256": sha256(p)}
    return out


def write_package(records, out_dir, definition=None, dataset=None, answer=None, inputs=(), offline=False):
    from src.dataset.records import ACCEPT, DROP
    series, points, tables = [], [], []
    for rec in records:
        pid = rec["paper"]["id"]
        for f in rec["figures"]:
            for s in f["series"]:
                x, y = s.get("x") or {}, s.get("y") or {}
                series.append([pid, f["figure"], f["page"], s["panel"], s["series_id"], s.get("name"), s["kind"],
                               f.get("tier"), x.get("label"), x.get("unit"), x.get("quantity"), x.get("scale"),
                               y.get("label"), y.get("unit"), y.get("quantity"), y.get("scale"),
                               _conds(s.get("conditions")), s["n_points"], s["confidence"], s["status"],
                               "; ".join(s.get("notes", []))])
                if s["status"] == "drop":
                    continue
                for i, (xv, yv) in enumerate(s["points"]):
                    points.append([pid, f["figure"], s["panel"], s["series_id"], s.get("name"), i, xv, yv,
                                   x.get("unit"), y.get("unit"), f.get("tier"), s["confidence"], s["status"]])
        for t in rec.get("tables", []):
            if t["status"] == "drop":
                continue
            for i, row in enumerate(t["rows"]):
                tables.append([pid, t["table_id"], t["page"], t["status"], i] + [c or "" for c in row])
    os.makedirs(out_dir, exist_ok=True)
    _write(os.path.join(out_dir, "series.csv"), SERIES_COLS, series)
    _write(os.path.join(out_dir, "points.csv"), POINT_COLS, points)
    width = max((len(r) - 5 for r in tables), default=0)
    _write(os.path.join(out_dir, "tables.csv"), ["paper", "table", "page", "status", "row"] +
           [f"c{i + 1}" for i in range(width)], tables)
    files = ["manifest.json", "series.csv", "points.csv", "tables.csv", "dataset.xlsx", "papers/"]
    micro = [[rec["paper"]["id"], m["figure"], (m.get("scale_bar") or {}).get("label"), m.get("nm_per_px"),
              (m.get("particles") or {}).get("count"), (m.get("particles") or {}).get("unit"),
              (m.get("particles") or {}).get("ecd_mean"), (m.get("particles") or {}).get("ecd_sd"),
              m.get("status", "review"), "; ".join(m.get("warnings", []))]
             for rec in records for m in rec.get("micrographs", [])]
    if micro:
        _write(os.path.join(out_dir, "micrographs.csv"), ["paper", "figure", "scale_label", "nm_per_px", "particles",
               "size_unit", "ecd_mean", "ecd_sd", "status", "warnings"], micro)
        files.append("micrographs.csv")
    if dataset is not None:
        _write(os.path.join(out_dir, "dataset.csv"), dataset["columns"],
               [[r.get(c) for c in dataset["columns"]] for r in dataset["rows"]])
        files.append("dataset.csv")
    if answer is not None:
        from src.dataset.export import ANSWER_COLS, answer_rows
        _write(os.path.join(out_dir, "answer.csv"), ANSWER_COLS, answer_rows(answer))
        files.append("answer.csv")

    manifest = {
        "format": FORMAT,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "offline": offline,
        "pipeline": {"commit": _git_commit(), "python": platform.python_version()},
        "inputs": [{"paper": pid, "file": os.path.basename(paths.pdf_path(pid)), "sha256": sha256(paths.pdf_path(pid))}
                   for pid in inputs if os.path.exists(paths.pdf_path(pid))],
        "models": models_used(),
        "settings": {"accept_confidence": ACCEPT, "drop_confidence": DROP,
                     "definition": definition["name"] if definition else None,
                     "request": answer["query"]["prompt"] if answer else None},
        "counts": {"papers": len(records), "series": len(series), "points": len(points),
                   "series_by_status": {k: sum(1 for s in series if s[19] == k) for k in ("accept", "review", "drop")},
                   "dataset_rows": len(dataset["rows"]) if dataset else None,
                   "answer_rows": len(answer["rows"]) if answer else None},
        "files": files,
        "spec": "docs/dataset_format.md",
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    return manifest
