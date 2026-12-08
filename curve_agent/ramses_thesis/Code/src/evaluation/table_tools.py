"""Compare table extractors recommended by the scientific-data-extraction skill on labelled pages.

For each labelled real data table (data/labels/tables.json) and for the property tables that
find_tables missed in the test papers (askpage sheets), check whether each tool finds a table there
and reads the property numbers of the answer key.

    pymupdf-lines   page.find_tables()                     (pipeline default: ruling lines)
    pymupdf-text    page.find_tables(strategy="text")      (alignment of words)
    pdfplumber      page.extract_tables()                   (lines)
    pdfplumber-text page.extract_tables(text strategies)    (alignment of words)
    pymupdf4llm     to_markdown(pages=[p])                  (markdown tables)

Usage (from Code/):  python -m src.evaluation.table_tools
"""
import re
import warnings

import pymupdf

from src.common import paths
from src.evaluation import labels

# pages where the answer key has table values (paper, page) -> numbers that should be read
MISSED = {("1209.4546", 41): [637, 305, 400, 970, 682, 748, 44, 34, 32, 395, 453, 431, 530, 326, 291, 265, 526, 322, 332, 295, 532],
          ("1712.09176", 31): [250, 290, 424, 510, 370, 386, 5.5, 14, 2.8, 1.5, 9, 8.6],
          ("2312.03308", 9): [75, 17, 5.85, 0.8, 0.38, 1.9, 1.1, 13.4, 1.32],
          ("2312.03308", 15): [15.9, 5.989, 0.183, 0.504]}


def nums(text):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", (text or "").replace(",", ""))}


def tool_numbers(tool, pid, pno):
    """All numbers inside the tables a tool finds on a page (None if the tool is missing)."""
    path = paths.pdf_path(pid)
    if tool.startswith("pymupdf-"):
        page = pymupdf.open(path)[pno - 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                tabs = page.find_tables(strategy="text" if tool == "pymupdf-text" else "lines").tables
            except Exception:
                return set(), 0
        cells = " ".join(" ".join(c or "" for r in t.extract() for c in r) for t in tabs)
        return nums(cells), len(tabs)
    if tool.startswith("pdfplumber"):
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            page = pdf.pages[pno - 1]
            settings = {"vertical_strategy": "text", "horizontal_strategy": "text"} if tool == "pdfplumber-text" else {}
            tabs = page.extract_tables(settings) or []
        cells = " ".join(" ".join(c or "" for r in t for c in r) for t in tabs)
        return nums(cells), len(tabs)
    if tool == "pymupdf4llm":
        import pymupdf4llm
        md = pymupdf4llm.to_markdown(path, pages=[pno - 1], show_progress=False)
        rows = [l for l in md.splitlines() if l.strip().startswith("|")]
        return nums(" ".join(rows)), sum(1 for l in md.splitlines() if re.match(r"\|\s*-", l.strip()))
    raise ValueError(tool)


TOOLS = ["pymupdf-lines", "pymupdf-text", "pdfplumber", "pdfplumber-text", "pymupdf4llm"]


def main():
    print("Answer-key table values read, per tool (pages whose tables the pipeline missed):")
    res = {t: [0, 0] for t in TOOLS}
    for (pid, pno), want in MISSED.items():
        line = f"  {pid} p{pno} ({len(want)} values):"
        for t in TOOLS:
            try:
                got, n = tool_numbers(t, pid, pno)
            except Exception as e:
                line += f"  {t}=error({type(e).__name__})"
                continue
            hit = sum(1 for w in want if any(abs(w - g) < 1e-9 for g in got))
            res[t][0] += hit
            res[t][1] += len(want)
            line += f"  {t}={hit}/{len(want)} [{n} tables]"
        print(line)
    print("Totals:", {t: f"{a}/{b}" for t, (a, b) in res.items()})

    # false tables: candidates labelled 'not a table' on pages without any real table
    lab = labels.items("tables")
    pages = {}
    for k, v in lab.items():
        pid, tid = k.split("/")
        pno = int(re.search(r"t_p(\d+)_", tid).group(1))
        pages.setdefault((pid, pno), set()).add(v["label"])
    clean = [p for p, s in pages.items() if s == {"not_a_table"}]
    print(f"\nPages where every candidate was labelled 'not a table' ({len(clean)}): tables each tool still reports")
    for t in TOOLS:
        n = 0
        for pid, pno in clean:
            try:
                n += tool_numbers(t, pid, pno)[1]
            except Exception:
                pass
        print(f"  {t}: {n}")


if __name__ == "__main__":
    main()
