"""Answer a query (src/ask/parse.py) from three places in a paper, as long-format rows.

    tables   PyMuPDF find_tables (validated, src/context/tables.py) -> header levels joined per column,
             each column matched to a property by synonym or symbol + unit dimension; one row per sample.
             Transposed tables (properties down the first column) are read too.
    figures  the paper record of a run (curves already extracted by the agents): a curve whose y axis
             is the property gives one row per point, with the x axis as the "versus" variable.
    text     sentences such as "a yield strength of 950 ± 12 MPa" (lowest confidence).

Confidence follows the ladder of the scientific-data-extraction skill (jkitchin/skillz), mapped onto
this project's accept/review/drop policy:
    one method 0.70 · a second method agrees +0.10 (pdfplumber re-reads the same table cell, or a table
    value is also stated in the text) · unit assumed −0.15 · outside the property's plausible range → 0.2
"""
import re
import warnings

import pymupdf

from src.ask.parse import dictionary, norm
from src.common import paths
from src.context.units import convert, dimension_name, parse_unit
from src.dataset.records import status_for, thin
from src.step2_context.analysis import split_unit

NUM = re.compile(r"[-+−]?\d+(?:[.,]\d+)?(?:\s*[×x]\s*10\^?[-−]?\d+)?")
PM = re.compile(r"^\s*([-+−]?\d+(?:\.\d+)?)\s*(?:±|\+/-|\(\s*±?\s*(\d+(?:\.\d+)?)\s*\))?\s*(\d+(?:\.\d+)?)?")


def number(cell):
    """(value, uncertainty) from '487', '487 ± 12', '1,038', '25.7%'; None for text, '-', 'N/A'."""
    if cell is None:
        return None
    c = cell.strip().replace("−", "-").replace("–", "-")
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", c):
        c = c.replace(",", "")
    c = c.replace(",", ".") if re.fullmatch(r"-?\d+,\d+", c) else c
    m = re.fullmatch(r"\s*([-+]?\d+(?:\.\d+)?)\s*(?:(?:±|\+/-)\s*(\d+(?:\.\d+)?))?\s*%?\s*", c)
    if not m:
        return None
    return float(m.group(1)), (float(m.group(2)) if m.group(2) else None)


def _unit_dim(u):
    try:
        return dimension_name(u) if u and parse_unit(u) else None
    except Exception:
        return None


def match_property(header, wanted):
    """(property, unit printed, how) for a table header or axis label, or None.
    Synonym anywhere in the header, or a symbol that is the whole name part ('YS (MPa)', 'E (GPa)')."""
    d = dictionary()["by_name"]
    if not header or not header.strip():
        return None
    name, unit = split_unit(header)
    unit = (unit or "").strip() or None
    if unit and unit.lower() in ("ul.", "ul", "-", "a.u.", "arb. units"):
        unit = None
    nname = norm(name)
    best = None
    for pname in wanted:
        p = d[pname]
        pdim = _unit_dim(p["unit"]) if p.get("unit") else None
        udim = _unit_dim(unit)
        if udim and pdim and udim != pdim and unit not in p.get("alt_units", []):
            continue                                        # wrong dimension: MPa never answers elongation
        if p["unit"] == "%" and unit and unit != "%":
            continue
        syn = any(re.search(rf"(?<![a-z0-9]){re.escape(norm(s))}(?![a-z0-9])", nname) for s in [pname] + p["synonyms"])
        last = name.split()[-1] if name.split() else ""
        sym = any(name.strip() == s or last == s for s in p["symbols"])
        if syn or sym:
            how = "synonym" if syn else "symbol"
            score = (2 if syn else 1) + (1 if unit else 0)
            if best is None or score > best[3]:
                best = (pname, unit, how, score)
    return best[:3] if best else None


def to_target(value, unit, prop):
    """Convert to the property's unit. Returns (value, note)."""
    target = prop.get("unit")
    if not target:
        return value, None
    if unit:
        if unit == target:
            return value, None
        v = convert(value, unit, target) if parse_unit(unit) and parse_unit(target) else None
        if v is not None:
            return v, None
        return value, f"unit {unit} kept (no conversion to {target})"
    return value, f"no unit printed: {target} assumed"


def confidence(base, notes, value, prop, agreed):
    c = base + (0.1 if agreed else 0.0)
    if any("assumed" in n for n in notes):
        c -= 0.15
    lo, hi = prop.get("range", [None, None])
    if lo is not None and value is not None and not (lo <= value <= hi):
        notes.append(f"outside the plausible range {lo}–{hi} {prop.get('unit') or ''}")
        c = min(c, 0.2)
    return round(max(0.0, min(1.0, c)), 2)


# ------------------------------------------------------------------ tables

def header_levels(rows):
    """Number of header rows: leading rows that are mostly text (at most 3)."""
    n = 0
    for r in rows[:3]:
        cells = [c for c in r if c and c.strip()]
        nums = sum(1 for c in cells if number(c) is not None)
        if cells and nums <= 0.3 * len(cells):
            n += 1
        else:
            break
    return n


def column_headers(rows, n):
    """Join header levels per column; a group title spans the empty cells to its right."""
    cols = max(len(r) for r in rows)
    levels = []
    for r in rows[:n]:
        filled, last = [], ""
        for j in range(cols):
            c = (r[j] if j < len(r) else "") or ""
            if c.strip():
                last = c.strip()
            filled.append(c.strip() or (last if r is not rows[n - 1] else ""))
        levels.append(filled)
    return [" ".join(dict.fromkeys(l[j] for l in levels if l[j])) for j in range(cols)]


def table_caption(page, bbox):
    """'Table 3. Mechanical properties of ...' just above (or below) the table."""
    best = None
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, txt = b[:5]
        if re.match(r"\s*Table\s+[A-Z]?\d+", txt):
            d = bbox[1] - y1 if y1 <= bbox[1] + 2 else y0 - bbox[3]
            if -2 <= d <= 80 and (best is None or d < best[0]):
                best = (d, " ".join(txt.split()))
    return best[1] if best else ""


def _plumber_numbers(pdf, page_no, bbox):
    """Numbers pdfplumber reads in the same region: the second method of the confidence ladder."""
    try:
        import pdfplumber
    except ImportError:
        return None
    try:
        page = pdf.pages[page_no - 1]
        crop = page.crop((max(0, bbox[0] - 1), max(0, bbox[1] - 1), min(page.width, bbox[2] + 1), min(page.height, bbox[3] + 1)))
        text = crop.extract_text() or ""
    except Exception:
        return None
    return {float(m.replace(",", "")) for m in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))}


def from_tables(pid, query, tables=None):
    from src.context.tables import extract_tables
    d = dictionary()["by_name"]
    wanted = query["properties"]
    tables = tables if tables is not None else extract_tables(pid)
    doc = pymupdf.open(paths.pdf_path(pid))
    try:
        import pdfplumber
        plumb = pdfplumber.open(paths.pdf_path(pid))
    except Exception:
        plumb = None
    out = []
    for t in tables:
        if t["status"] == "drop" or len(t["rows"]) < 2:
            continue
        rows = t["rows"]
        page = doc[t["page"] - 1]
        cap = table_caption(page, t["bbox_pt"])
        second = _plumber_numbers(plumb, t["page"], t["bbox_pt"]) if plumb else None
        n = header_levels(rows)
        found = []
        if n:
            heads = column_headers(rows, n)
            for j, h in enumerate(heads):
                m = match_property(h, wanted)
                if m:
                    found.append(("col", j, h, m))
        if not found:                                       # properties down the first column?
            for i, r in enumerate(rows):
                m = match_property(r[0] if r else "", wanted)
                if m:
                    found.append(("row", i, r[0], m))
        if not found:
            continue
        heads = column_headers(rows, n) if n else [""] * max(len(r) for r in rows)
        for kind, k, header, (pname, unit, how) in found:
            prop = d[pname]
            cells = ([(r[0] if r else "", r[k] if k < len(r) else None, f"row {r[0] if r else i}") for i, r in enumerate(rows[n:])]
                     if kind == "col" else
                     [(heads[j] if j < len(heads) else f"col {j}", rows[k][j], f"column {heads[j] if j < len(heads) else j}")
                      for j in range(1, len(rows[k]))])
            for sample, cell, where in cells:
                num = number(cell)
                if num is None:
                    continue
                raw, unc = num
                notes = [f"matched header '{header}' by {how}"]
                val, note = to_target(raw, unit, prop)
                if note:
                    notes.append(note)
                agreed = second is not None and raw in second
                if second is not None and not agreed:
                    notes.append("pdfplumber read this table differently")
                conf = confidence(0.70, notes, val, prop, agreed)
                out.append({"paper": pid, "source": "table", "location": f"{t['table_id']} (page {t['page']}), {where}",
                            "sample": (sample or "").strip(), "context": cap, "property": pname,
                            "value": val, "unit": prop.get("unit") if (unit or prop.get("unit")) else None,
                            "uncertainty": unc, "raw": cell, "raw_unit": unit, "versus": None, "versus_value": None,
                            "versus_unit": None, "confidence": conf, "status": status_for(conf),
                            "methods": ["pymupdf"] + (["pdfplumber"] if agreed else []), "notes": notes})
    if plumb:
        plumb.close()
    return out


# ------------------------------------------------------------------ figures

def from_figures(record, query):
    """Curves from a run's paper record whose y axis is a wanted property."""
    d = dictionary()["by_name"]
    out = []
    pid = record["paper"]["id"]
    for f in record["figures"]:
        cap = (f.get("caption") or {}).get("text") or ""
        for s in f["series"]:
            if s["status"] == "drop" or not s.get("y"):
                continue
            ylab = s["y"].get("label") or ""
            yunit = s["y"].get("unit")
            m = match_property(f"{ylab} ({yunit})" if yunit else ylab, query["properties"])
            if not m:
                continue
            pname, unit, how = m
            prop = d[pname]
            x = s.get("x") or {}
            mats = [c["value"] for c in s.get("conditions", []) if c.get("quantity") == "material"]
            for px, py in thin(s["points"], 50):
                notes = [f"y axis '{ylab}' matched by {how}"]
                val, note = to_target(py, unit, prop)
                if note:
                    notes.append(note)
                conf = confidence(min(0.7, s["confidence"]), notes, val, prop, False)
                if re.search(r"predict|model|estimat|simulat|fit", f"{ylab} {x.get('label') or ''}", re.I):
                    notes.append("axis says predicted/model values, not measurements")
                    conf = min(conf, 0.3)
                out.append({"paper": pid, "source": "figure", "location": f"{f['figure']} (page {f['page']}), {s['series_id']}",
                            "sample": s.get("name") or "", "context": cap[:300], "property": pname, "value": val,
                            "unit": prop.get("unit"), "uncertainty": None, "raw": py, "raw_unit": unit,
                            "versus": x.get("label"), "versus_value": px, "versus_unit": x.get("unit"),
                            "material": mats[0] if mats else None, "confidence": conf, "status": status_for(conf),
                            "methods": [f"tier {f.get('tier')}"], "notes": notes})
    return out


# ------------------------------------------------------------------ text

def from_text(pid, query):
    d = dictionary()["by_name"]
    doc = pymupdf.open(paths.pdf_path(pid))
    out = []
    unit_pat = r"(MPa|GPa|ksi|HV\d*|HRC|%|W\s?/\s?\(?m\s?·?K\)?|eV|mAh\s?/?\s?g(?:-1|−1)?|g\s?/\s?cm3|°C|K|S\s?/\s?cm|S\s?/\s?m|µm|nm)"
    for page in doc:
        text = " ".join(page.get_text().split())
        if re.search(r"^\s*(references|bibliography)\b", text[:200], re.I):
            continue
        for sent in re.split(r"(?<=[.;])\s+(?=[A-Z(])", text):
            if len(sent) > 600:
                continue
            for pname in query["properties"]:
                prop = d[pname]
                for syn in [pname] + prop["synonyms"]:
                    for m in re.finditer(rf"\b{re.escape(syn)}\b(?:\s+\([A-Za-z0-9_.]+\))?[^.;]{{0,60}}?(?:of|was|is|=|reached|reaching|about|approximately|~|:)\s*"
                                         rf"([-+−]?\d+(?:\.\d+)?)\s*(?:(?:±|\+/-)\s*(\d+(?:\.\d+)?)\s*)?{unit_pat}", sent, re.I):
                        raw, unc, unit = float(m.group(1).replace("−", "-")), m.group(2), m.group(3).replace(" ", "")
                        notes = [f"text: '{syn}' in a sentence"]
                        val, note = to_target(raw, unit, prop)
                        if note:
                            notes.append(note)
                        if _unit_dim(unit) and prop.get("unit") and _unit_dim(prop["unit"]) and _unit_dim(unit) != _unit_dim(prop["unit"]) \
                                and unit not in prop.get("alt_units", []):
                            continue
                        conf = confidence(0.55, notes, val, prop, False)
                        out.append({"paper": pid, "source": "text", "location": f"page {page.number + 1}", "sample": "",
                                    "context": sent[:300], "property": pname, "value": val, "unit": prop.get("unit"),
                                    "uncertainty": float(unc) if unc else None, "raw": m.group(0)[-40:], "raw_unit": unit,
                                    "versus": None, "versus_value": None, "versus_unit": None, "confidence": conf,
                                    "status": status_for(conf), "methods": ["text pattern"], "notes": notes})
                    break_out = any(r["context"] == sent[:300] and r["property"] == pname for r in out)
                    if break_out:
                        break
    # de-duplicate the same value found by two synonyms in one sentence
    seen, uniq = set(), []
    for r in out:
        k = (r["location"], r["property"], r["value"], r["context"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq
