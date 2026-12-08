"""Tables as a second data source, from PyMuPDF's find_tables, with validation.

find_tables also returns things that are not data tables (a figure's tick labels, a reference
list). Each candidate is checked and gets a status:
  accept   numeric data table with a header row
  review   probably a table, but something is off (merged rows, few numbers)
  drop     not a data table (inside a figure, references, almost no numbers); kept with the reason

Multi-line cells that hold several rows of one column (a common PDF artefact) are split back into
rows when every cell in the row has the same number of lines.
"""
import re
import warnings

import pymupdf

from src.common import paths

PT_PER_PX = 72.0 / 200.0
NUMERIC = re.compile(r"^[\s(]*[-+−]?\d+(?:[.,]\d+)?(?:\s*(?:±|\+/-)\s*\d+(?:[.,]\d+)?)?\s*%?[)\s]*$")
YEAR_REF = re.compile(r"\b(19|20)\d{2}\b.*[A-Za-z]{4,}|[A-Za-z]{4,}.*\b(19|20)\d{2}\b|et al\.|J\.|Journal|Phys\.|Rev\.")


def _is_num(cell):
    """A number, or several numbers merged into one cell ("108 −7.92 128.4", "15.5; 473")."""
    if not cell:
        return False
    toks = [t for t in re.split(r"[\s;]+", cell.replace("−", "-")) if t]
    return bool(toks) and all(NUMERIC.match(t) for t in toks)


def _merged(cell):
    return _is_num(cell) and len([t for t in re.split(r"[\s;]+", cell) if t]) > 1


def _split_multiline(rows):
    out = []
    for r in rows:
        cells = [c or "" for c in r]
        counts = {c.count("\n") + 1 for c in cells if c.strip()}
        if len(counts) == 1 and counts.pop() > 1:
            parts = [c.split("\n") if c.strip() else [""] * (cells[0].count("\n") + 1) for c in cells]
            n = max(len(p) for p in parts)
            for i in range(n):
                out.append([p[i].strip() if i < len(p) else "" for p in parts])
        else:
            out.append([" ".join(c.split()) for c in cells])
    return out


def validate(rows, bbox, figure_boxes):
    reasons = []
    flat = [c for r in rows for c in r if c]
    if not flat:
        return "drop", ["empty"]
    for fb in figure_boxes:
        ix = max(0, min(bbox[2], fb[2]) - max(bbox[0], fb[0]))
        iy = max(0, min(bbox[3], fb[3]) - max(bbox[1], fb[1]))
        if ix * iy > 0.5 * (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]):
            return "drop", ["inside a figure: tick labels read as a table"]
    if sum(1 for c in flat if YEAR_REF.search(c)) > 0.3 * len(flat):
        return "drop", ["looks like a reference list"]
    body = rows[1:] if len(rows) > 1 else rows
    cols = max(len(r) for r in rows)
    def numeric_column(j):
        # judged on non-empty cells: multi-row headers and merged cells leave many blanks
        cells = [r[j] for r in body if j < len(r) and r[j]]
        return len(cells) >= 2 and sum(_is_num(c) for c in cells) >= 0.5 * len(cells)
    numeric_cols = sum(1 for j in range(cols) if numeric_column(j))
    share = sum(_is_num(c) for c in flat) / len(flat)
    header_ok = rows and sum(_is_num(c) for c in rows[0] if c) <= 0.3 * max(1, sum(1 for c in rows[0] if c))
    if numeric_cols < 1 or share < 0.2:
        return "drop", [f"few numbers ({share:.0%} numeric cells)"]
    if numeric_cols < 2:
        reasons.append("only one numeric column")
    if sum(_merged(c) for c in flat) > 0.2 * len(flat):
        reasons.append("several numbers merged into one cell (columns not separated)")
    if not header_ok:
        reasons.append("no clear header row")
    if len(rows) < 3:
        reasons.append("fewer than 3 rows")
    return ("accept" if not reasons else "review"), reasons


def extract_tables(pid):
    """Validated tables of one paper."""
    recs = paths.load_json(f"{paths.figures_dir(pid)}/figures.json", default=[])
    doc = pymupdf.open(paths.pdf_path(pid))
    out = []
    for page in doc:
        fboxes = [[v * PT_PER_PX for v in r["box_px"]] for r in recs if r["page"] == page.number + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                found = page.find_tables().tables
            except Exception:
                continue
        for k, t in enumerate(found):
            raw = t.extract()
            rows = _split_multiline(raw)
            status, reasons = validate(rows, list(t.bbox), fboxes)
            out.append({"paper": pid, "table_id": f"t_p{page.number + 1}_{k + 1}", "page": page.number + 1,
                        "bbox_pt": [round(v, 1) for v in t.bbox], "rows": rows, "status": status, "reasons": reasons})
    return out
