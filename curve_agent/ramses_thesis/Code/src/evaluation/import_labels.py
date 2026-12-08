"""Turn the compact label notes in data/labels/raw/ into label files (src/evaluation/labels.py).

The raw notes were written while labelling the contact sheets; keeping them makes every label
traceable to the sheet it came from.

    detection_<split>.txt   page | true detections | false detections | missed figures | note
    classification.txt      sheet | one letter per tile (c, i, d, o)

Usage (from Code/):  python -m src.evaluation.import_labels
"""
import json
import os
import re

from src.common import paths
from src.evaluation import labels

RAW = os.path.join(labels.LABELS, "raw")
CLASSES = {"c": "curves", "i": "images", "d": "diagrams", "o": "not_a_figure"}


def _lines(name):
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]


def _ints(s):
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def detection():
    """One item per labelled page. Pages of a sheet that are not listed had no figure and no detection."""
    out = {}
    for split in ("dev", "new", "test"):
        listed = {}
        for line in _lines(f"detection_{split}.txt"):
            page, tp, fp, missed, *note = [p.strip() for p in line.split("|")]
            listed[page] = {"tp": _ints(tp), "fp": _ints(fp), "missed": int(missed or 0),
                            "note": note[0] if note else ""}
        index_path = os.path.join(labels.SHEETS, f"pages_{split}_index.json")
        if not os.path.exists(index_path):
            continue
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        for tiles in index.values():
            for t in tiles:
                out[t["item"]] = listed.get(t["item"], {"tp": [], "fp": [], "missed": 0, "note": ""})
        unknown = set(listed) - {t["item"] for tiles in index.values() for t in tiles}
        if unknown:
            raise ValueError(f"detection_{split}.txt names pages not on any sheet: {sorted(unknown)[:5]}")
    return out


TABLE_KINDS = {"f": "data_table", "p": "data_table_partial", "t": "text_table", "n": "not_a_table"}


def tables():
    return {k: TABLE_KINDS[v] for k, v in _sheet_letters("tables.txt").items()}


def _sheet_letters(name):
    """sheet | letters  ->  {item_id: letter}, checked against the sheet index."""
    out = {}
    for line in _lines(name):
        sheet, letters = [p.strip() for p in line.split("|")]
        kind_split = sheet.rsplit("_", 1)[0]
        with open(os.path.join(labels.SHEETS, f"{kind_split}_index.json"), encoding="utf-8") as f:
            tiles = json.load(f)[sheet]
        if len(letters) != len(tiles):
            raise ValueError(f"{sheet}: {len(letters)} labels for {len(tiles)} tiles")
        for t, ch in zip(tiles, letters):
            out[t["item"]] = ch
    return out


def classification():
    out = {}
    for line in _lines("classification.txt"):
        sheet, letters = [p.strip() for p in line.split("|")]
        kind_split = sheet.rsplit("_", 1)[0]                     # crops_dev
        with open(os.path.join(labels.SHEETS, f"{kind_split}_index.json"), encoding="utf-8") as f:
            tiles = json.load(f)[sheet]
        if len(letters) != len(tiles):
            raise ValueError(f"{sheet}: {len(letters)} labels for {len(tiles)} tiles")
        for t, ch in zip(tiles, letters):
            out[t["item"]] = CLASSES[ch]
    return out


CURVE_FIELDS = ["calib", "true", "found", "spurious", "splits", "values_ok", "named_ok", "named_wrong",
                "legend_curves", "x_unit", "y_unit"]


def curves():
    out = {}
    for line in _lines("curves.txt"):
        parts = [p.strip() for p in line.split("|")]
        fig, vals, note = parts[0], parts[1:12], parts[12] if len(parts) > 12 else ""
        rec = dict(zip(CURVE_FIELDS, vals))
        for k in CURVE_FIELDS[1:9]:
            rec[k] = int(rec[k])
        if rec["found"] > rec["true"] or rec["values_ok"] > rec["found"]:
            raise ValueError(f"{fig}: found/values_ok larger than true/found")
        m = re.search(r"merged=(\d+)", note)
        rec["merged"] = int(m.group(1)) if m else 0
        rec["note"] = note
        out[fig] = rec
    return out


def conditions():
    texts = {t["id"]: t["text"] for t in paths.load_json(os.path.join(RAW, "conditions_texts.json"), default=[])}
    out = {}
    for line in _lines("conditions.txt"):
        cid, exp = [p.strip() for p in line.split("|", 1)]
        expected = []
        if exp != "-":
            for item in exp.split(";"):
                q, v, *u = item.strip().split(":")
                if q == "material":
                    expected.append({"quantity": "material", "value": ":".join([v] + u), "unit": None})
                else:
                    expected.append({"quantity": q, "value": float(v), "unit": u[0] if u else None})
        out[cid] = {"text": texts[cid], "expected": expected}
    return out


ASK_TABLES = {"2405.08900": ["t_p29_1", "t_p30_1", "t_p30_2", "t_p31_1", "t_p31_2"]}
ASK_COLUMNS = {"E (GPa)": ("young's modulus", "GPa"), "YS (MPa)": ("yield strength", "MPa"),
               "UTS (MPa)": ("ultimate tensile strength", "MPa"), "EL (%)": ("elongation", "%"), "H (GPa)": ("hardness", "GPa")}


def ask():
    """Facts per paper: hand-typed (ask_manual.txt) + the 2405.08900 property tables, whose cells were
    checked against the page images (askpage_2405.08900_p29-31.png)."""
    from src.ask.parse import dictionary
    from src.context.tables import extract_tables
    from src.context.units import convert
    props = dictionary()["by_name"]
    facts = {}

    def add(pid, where, sample, prop, value, unit):
        target = props[prop].get("unit")
        v = float(value)
        if unit and target and unit != target:
            v = convert(v, unit, target)
        facts.setdefault(pid, []).append({"where": where, "sample": sample, "property": prop, "value": v})

    for line in _lines("ask_manual.txt"):
        pid, where, sample, prop, value, *unit = [p.strip() for p in line.split("|")]
        add(pid, where, sample, prop, value, unit[0] if unit else "")
    for pid, ids in ASK_TABLES.items():
        for t in extract_tables(pid):
            if t["table_id"] not in ids:
                continue
            heads = t["rows"][1]
            for r in t["rows"][2:]:
                for j, h in enumerate(heads):
                    if h in ASK_COLUMNS and j < len(r):
                        try:
                            v = float(r[j])
                        except ValueError:
                            continue                         # '·' = not measured
                        prop, unit = ASK_COLUMNS[h]
                        add(pid, f"{t['table_id']} (page {t['page']})", r[0], prop, v, unit)
    return {pid: {"prompt": "extract the mechanical properties", "facts": f} for pid, f in facts.items()}


def prompts():
    out = {}
    for line in _lines("prompts.txt"):
        qid, text, props, mats = [p.strip() for p in line.split("|")]
        out[qid] = {"prompt": text, "properties": [p.strip() for p in props.split(";") if p.strip()],
                    "materials": [] if mats == "-" else [m.strip() for m in mats.split(";")]}
    return out


def micrographs():
    out = {}
    for line in _lines("micro.txt"):
        fig, scales, kind = [p.strip() for p in line.split("|")]
        out[fig] = {"scales": [] if scales == "none" else [s.strip() for s in scales.split(";")], "kind": kind}
    return out


def main():
    for task, fn in (("detection", detection), ("classification", classification), ("curves", curves),
                     ("conditions", conditions), ("tables", tables), ("ask", ask), ("prompts", prompts), ("micrographs", micrographs)):
        got = fn()
        if got:
            labels.put_many(task, got)
        print(f"{task}: {len(got)} labels")


if __name__ == "__main__":
    main()
