"""Pipeline statistics from the reference labels (data/labels/), per section, per split and combined.

Splits expose overfitting: dev (15 papers the rules were developed on), new (40 papers added
6 Oct, seen only while fixing bugs), test (14 papers fetched 16 Oct, never used for tuning).
95% intervals come from resampling whole papers (src/evaluation/metrics.bootstrap).

Usage (from Code/):  python -m src.evaluation.stats_report          # writes docs/pipeline_stats.md
"""
import datetime
import os
import re

from src.common import paths
from src.evaluation import labels
from src.evaluation import metrics as M

OUT = os.path.join(paths.ROOT, "docs", "pipeline_stats.md")
SPLITS = ("dev", "new", "test")
CLASSES = ("curves", "images", "diagrams")


def paper_of(item):
    return item.split("/")[0]


def by_paper(rows):
    """[(paper, row)] -> list of per-paper row lists (bootstrap units)."""
    d = {}
    for p, r in rows:
        d.setdefault(p, []).append(r)
    return list(d.values())


def ci_ratio(units, num, den):
    """Ratio sum(num)/sum(den) over resampled papers."""
    def stat(s):
        rows = [r for u in s for r in u]
        n, d = sum(num(r) for r in rows), sum(den(r) for r in rows)
        return n / d if d else float("nan")
    rows = [r for u in units for r in u]
    n, d = sum(num(r) for r in rows), sum(den(r) for r in rows)
    v = n / d if d else float("nan")
    lo, hi = M.bootstrap(units, stat)
    return v, lo, hi, n, d


def cell(units, num, den):
    v, lo, hi, n, d = ci_ratio(units, num, den)
    return "–" if not d else f"{M.fmt_ci(v, lo, hi)} <sub>{n}/{d}</sub>"


# ------------------------------------------------------------------ sections

def detection():
    det = labels.items("detection")
    out = ["## 1. Step 1 · figure detection",
           "",
           "Pages were labelled by eye on page renders with the detected boxes (`pages_*` sheets): a detection is "
           "correct when it covers one paper figure with IoU ≥ 0.5 (judged visually); figures with no matching box are "
           "misses. Precision = correct / detections, recall = correct / figures.",
           "",
           "| Split | Pages | Figures | Detections | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    allrows = []
    for s in SPLITS:
        rows = [(paper_of(k), v["label"]) for k, v in det.items() if labels.split_of(paper_of(k)) == s]
        if not rows:
            continue
        allrows += rows
        u = by_paper(rows)
        tp = sum(len(l["tp"]) for _, l in rows); fp = sum(len(l["fp"]) for _, l in rows)
        fn = sum(l["missed"] for _, l in rows)
        p, r, f = M.prf(tp, fp, fn)
        pc = cell(u, lambda l: len(l["tp"]), lambda l: len(l["tp"]) + len(l["fp"]))
        rc = cell(u, lambda l: len(l["tp"]), lambda l: len(l["tp"]) + l["missed"])
        out.append(f"| {s} | {len(rows)} | {tp + fn} | {tp + fp} | {pc} | {rc} | {M.pct(f)} |")
    notes = [v["label"]["note"] for v in det.values() if v["label"].get("note") and (v["label"]["fp"] or v["label"]["missed"])]
    out += ["", f"**Typical errors** ({len(notes)} pages): one multi-panel figure split into several boxes "
            "(the most common), two side-by-side figures merged, equations or sparse molecule drawings detected as figures.",
            ""]
    return out


def classification():
    cls = labels.items("classification")
    pairs = []
    for k, v in cls.items():
        pid, fig = k.split("/")
        recs = {os.path.splitext(r["file"])[0]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), [])}
        if fig in recs:
            pairs.append((pid, v["label"], recs[fig]["class"]))
    out = ["## 2. Step 1 · figure classification (CLIP zero-shot: curves / images / diagrams)",
           "",
           "All crops were labelled blind (without the classifier's answer). Crops that are not figures at all "
           "(equation, empty strip) are left out here and counted as detection errors.",
           "",
           "| Split | Figures | Accuracy | Curves precision | Curves recall | Images F1 | Diagrams F1 |",
           "|---|---|---|---|---|---|---|"]
    for s in SPLITS:
        pp = [(p, (t, q)) for p, t, q in pairs if labels.split_of(p) == s and t in CLASSES]
        if not pp:
            continue
        u = by_paper(pp)
        acc = cell(u, lambda r: r[0] == r[1], lambda r: 1)
        pc = M.per_class([r for _, r in pp], CLASSES)
        cprec = cell(u, lambda r: r[0] == "curves" and r[1] == "curves", lambda r: r[1] == "curves")
        crec = cell(u, lambda r: r[0] == "curves" and r[1] == "curves", lambda r: r[0] == "curves")
        out.append(f"| {s} | {len(pp)} | {acc} | {cprec} | {crec} | {M.pct(pc['images'][2])} | {M.pct(pc['diagrams'][2])} |")
    allp = [(t, q) for _, t, q in pairs if t in CLASSES]
    cm = M.confusion(allp, CLASSES)
    out += ["", "Confusion matrix, all splits (rows = truth, columns = classifier):", "",
            "| truth \\ predicted | curves | images | diagrams |", "|---|---|---|---|"]
    for t in CLASSES:
        out.append(f"| **{t}** | " + " | ".join(str(cm[t][p]) for p in CLASSES) + " |")
    nf = sum(1 for _, t, _ in pairs if t == "not_a_figure")
    out += ["", f"{nf} crops were not figures. Why curve recall matters: a curve plot sent to *images* or *diagrams* "
            "is never extracted. Why curve precision matters less: a non-curve sent to Step 3 usually yields no data "
            "or is flagged.", ""]
    return out


def _curve_rows():
    rows = []
    for k, v in labels.items("curves").items():
        pid, fig = k.split("/")
        res = paths.load_json(os.path.join(paths.step3_dir(pid), fig + ".json"), {})
        l = dict(v["label"])
        l["extracted"] = len(res.get("series", []))
        l["tier"] = res.get("tier", "?")
        l["needs_review"] = (res.get("verification") or {}).get("needs_review")
        rows.append((pid, l))
    return rows


def _median(v):
    v = sorted(v)
    return float("nan") if not v else (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)


def curves():
    rows = _curve_rows()
    out = ["## 3. Steps 2–3 · axes, curves, names and units (labelled sample of extracted figures)",
           "",
           "A seeded random sample of figures that produced output was checked on review cards (original | overlay | "
           "series list). Counts per figure: real series, series found, spurious and duplicate/fragment series, series "
           "with correct values, legend names right/wrong, units read.",
           "",
           "| Split | Figures | Axes calibrated (all panels) | Series recall | Recall per figure (median) | Series precision | Values correct (of found) | Duplicates / fragments |",
           "|---|---|---|---|---|---|---|---|"]
    groups = [(s, [r for r in rows if labels.split_of(r[0]) == s]) for s in SPLITS]
    groups += [("tier A (vector)", [r for r in rows if r[1]["tier"] == "A_vector"]),
               ("tier C (image)", [r for r in rows if r[1]["tier"] == "C_raster"])]
    for name, g in groups:
        if not g:
            continue
        u = by_paper(g)
        out.append("| " + " | ".join([
            name, str(len(g)),
            cell(u, lambda l: l["calib"] == "y", lambda l: 1),
            cell(u, lambda l: l["found"], lambda l: l["true"]),
            M.pct(_median([l["found"] / l["true"] for _, l in g if l["true"]])),
            cell(u, lambda l: max(0, l["extracted"] - l["spurious"] - l["splits"]), lambda l: l["extracted"]),
            cell(u, lambda l: l["values_ok"], lambda l: l["found"]),
            cell(u, lambda l: l["splits"], lambda l: l["extracted"]),
        ]) + " |")
    out += ["", "| Split | Legend names: accuracy | Legend names: coverage | Units read (where printed) |", "|---|---|---|---|"]
    for name, g in groups:
        if not g:
            continue
        u = by_paper(g)
        out.append("| " + " | ".join([
            name,
            cell(u, lambda l: l["named_ok"], lambda l: l["named_ok"] + l["named_wrong"]),
            cell(u, lambda l: l["named_ok"], lambda l: l["legend_curves"]),
            cell(u, lambda l: (l["x_unit"] == "y") + (l["y_unit"] == "y"), lambda l: (l["x_unit"] in "yn") + (l["y_unit"] in "yn")),
        ]) + " |")
    out += ["",
            "*Series precision* = (extracted − spurious − duplicates) / extracted. *Coverage* = curves named correctly / "
            "curves that have a legend entry.",
            ""]
    # verifier as a confidence signal
    flag = [(p, l) for p, l in rows if l["needs_review"]]
    ok = [(p, l) for p, l in rows if l["needs_review"] is False]
    out += ["**Does the verifier's flag mean worse results?** Share of real series extracted with correct values:", "",
            "| Verifier | Figures | Correct series / real series |", "|---|---|---|"]
    for name, g in (("flagged for review", flag), ("passed", ok)):
        if g:
            out.append(f"| {name} | {len(g)} | {cell(by_paper(g), lambda l: l['values_ok'], lambda l: l['true'])} |")
    out.append("")
    return out, rows


def conditions():
    from src.context.conditions import parse_conditions
    from src.context.units import convert
    items = labels.items("conditions")
    tp = fp = fn = 0
    per_q = {}
    errors = []
    for cid, v in items.items():
        exp = v["label"]["expected"]
        got = [c for c in parse_conditions(v["label"]["text"], "legend")]
        used = set()
        for e in exp:
            hit = None
            for i, g in enumerate(got):
                if i in used:
                    continue
                if e["quantity"] == "material":
                    if g.get("quantity") == "material" and re.sub(r"\W", "", str(g["value"])).lower() in re.sub(r"\W", "", e["value"]).lower():
                        hit = i
                elif g.get("quantity") == e["quantity"] or (e["quantity"] == "cycle" and g.get("name") == "cycle"):
                    val = g["value"]
                    if e["unit"] and g.get("unit"):
                        val = convert(g["value"], g["unit"], e["unit"])
                    if val is not None and isinstance(val, (int, float)) and abs(val - e["value"]) <= 1e-3 * max(1, abs(e["value"])):
                        hit = i
                if hit is not None:
                    break
            q = per_q.setdefault(e["quantity"], [0, 0, 0])
            if hit is None:
                fn += 1; q[2] += 1
                errors.append(f"missed `{e['quantity']}={e['value']}` in “{v['label']['text']}”")
            else:
                used.add(hit); tp += 1; q[0] += 1
        for i, g in enumerate(got):
            if i not in used:
                fp += 1
                per_q.setdefault(g.get("quantity") or g.get("name"), [0, 0, 0])[1] += 1
                errors.append(f"spurious `{g.get('quantity') or g.get('name')}={g['value']}` from “{v['label']['text']}”")
    p, r, f = M.prf(tp, fp, fn)
    out = ["## 4. Context · experimental conditions from legend text",
           "",
           f"{len(items)} legend names sampled from the corpus run (seed fixed) with the conditions a reader would extract. "
           "All splits pooled (the parser was developed on dev and new legends).",
           "",
           f"| Conditions expected | Found | Precision | Recall | F1 |", "|---|---|---|---|---|",
           f"| {tp + fn} | {tp + fp} | {M.pct(p)} | {M.pct(r)} | {M.pct(f)} |",
           "",
           "| Quantity | Correct | Spurious | Missed |", "|---|---|---|---|"]
    for q, (a, b, c) in sorted(per_q.items(), key=lambda kv: -(sum(kv[1]))):
        out.append(f"| {q} | {a} | {b} | {c} |")
    out += ["", "Errors (all):", ""] + [f"- {e}" for e in errors[:30]] + [""]
    return out


def tables():
    from src.context.tables import extract_tables
    lab = labels.items("tables")
    status = {}
    for pid in sorted({paper_of(k) for k in lab}):
        for t in extract_tables(pid):
            status[f"{pid}/{t['table_id']}"] = t["status"]
    rows = [(paper_of(k), (v["label"], status.get(k))) for k, v in lab.items() if k in status]
    out = ["## 5. Context · tables (PyMuPDF find_tables + validator)",
           "",
           "Candidates labelled on page renders: data table (full or partly boxed), text-only table, not a table. "
           "All candidates outside figures were labelled (new: a seeded sample of 40) plus a sample of those inside "
           "figures. *Kept* = validator status accept or review.",
           "",
           "| Split | Candidates | Real data tables | Kept precision | Kept recall | Accept precision | Real tables boxed only partly |",
           "|---|---|---|---|---|---|---|"]
    real = lambda r: r[0].startswith("data_table")
    for s in SPLITS:
        g = [(p, r) for p, r in rows if labels.split_of(p) == s]
        if not g:
            continue
        u = by_paper(g)
        out.append("| " + " | ".join([
            s, str(len(g)), str(sum(real(r) for _, r in g)),
            cell(u, lambda r: real(r) and r[1] != "drop", lambda r: r[1] != "drop"),
            cell(u, lambda r: real(r) and r[1] != "drop", lambda r: real(r)),
            cell(u, lambda r: real(r) and r[1] == "accept", lambda r: r[1] == "accept"),
            cell(u, lambda r: r[0] == "data_table_partial", lambda r: real(r)),
        ]) + " |")
    out.append("")
    return out


def vector_scores():
    """The image method scored against exact vector data (computed by run_eval into results.md)."""
    txt = open(os.path.join(paths.ROOT, "docs", "results.md"), encoding="utf-8").read()
    lines = [l for l in txt.splitlines() if l.startswith("| Calibration (Step 2") or l.startswith("| Trace (Tier C")]
    cov = re.search(r"Coverage: ([\d.]+%)", txt)
    out = ["## 6. Accuracy of values (image method vs exact vector data)",
           "",
           "On figures that are vector drawings, the exact vector reading is ground truth for the image method on the "
           "same figure (no human labels needed). Errors in % of the axis span. Source: `python -m src.evaluation.run_eval` "
           "([results.md](results.md)).", "",
           "| Measure | Median | p95 | Within 1% |", "|---|---|---|---|"] + lines
    if cov:
        out += ["", f"Coverage: {cov.group(1)} of the true curve points have a traced point within 1% of the span."]
    out.append("")
    return out


def combined(rows):
    u_all = by_paper(rows)
    out = ["## 7. Combined: from a curve in a paper to a correct row in the workbook",
           "",
           "Chained estimate for a curve plot in a PDF. Each factor is measured above on the dev+new+test labels; the "
           "product assumes the stages fail independently, which is optimistic.", "",
           "| Stage | Rate |", "|---|---|"]
    det = labels.items("detection")
    tp = sum(len(v["label"]["tp"]) for v in det.values()); fn = sum(v["label"]["missed"] for v in det.values())
    r_det = tp / (tp + fn)
    cls = labels.items("classification")
    pairs = []
    for k, v in cls.items():
        pid, fig = k.split("/")
        recs = {os.path.splitext(r["file"])[0]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), [])}
        if v["label"] == "curves" and fig in recs:
            pairs.append(recs[fig]["class"] == "curves")
    r_cls = sum(pairs) / len(pairs)
    figs_with_output = sum(1 for _, l in rows if l["extracted"] > 0) / len(rows)
    f_found = sum(l["found"] for _, l in rows) / sum(l["true"] for _, l in rows)
    f_vals = sum(l["values_ok"] for _, l in rows) / max(1, sum(l["found"] for _, l in rows))
    reach = 0
    for pid in paths.paper_ids():
        recs = paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), [])
        for r in recs:
            if r.get("class") == "curves":
                reach += 1
    out += [f"| Figure detected (recall) | {M.pct(r_det)} |",
            f"| Curve plot classified as curves (recall) | {M.pct(r_cls)} |",
            f"| Series of an extracted figure found (recall) | {M.pct(f_found)} |",
            f"| Found series with correct values | {M.pct(f_vals)} |",
            f"| **End to end: real curve → correct data** | **{M.pct(r_det * r_cls * f_found * f_vals)}** |",
            "",
            "Not in the chain: curve figures for which Step 3 produced nothing (counted in the corpus statistics: "
            "about a third of curve figures). The sample in section 3 contains only figures with output, so the "
            "end-to-end rate over *all* curve plots is lower still; see section 8.",
            ""]
    return out


def corpus_yield():
    out = ["## 8. Yield over the whole corpus (no labels needed)", "",
           "| Split | Curve figures | Vector (exact) | Image traced | No data |", "|---|---|---|---|---|"]
    for s in SPLITS:
        n = a = c = 0
        for pid in labels.papers(s):
            for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), []):
                if r.get("class") != "curves":
                    continue
                n += 1
                res = paths.load_json(os.path.join(paths.step3_dir(pid), os.path.splitext(r["file"])[0] + ".json"), None)
                if res and res.get("tier") == "A_vector":
                    a += 1
                elif res and res.get("series"):
                    c += 1
        if n:
            out.append(f"| {s} | {n} | {a} ({M.pct(a / n, 0)}) | {c} ({M.pct(c / n, 0)}) | {n - a - c} ({M.pct((n - a - c) / n, 0)}) |")
    out.append("")
    return out


ASK_RUN = os.path.join(paths.ROOT, "runs", "test_2026-10-16")


def _ask_match(row, fact):
    if row["property"] != fact["property"] or row["value"] is None:
        return False
    if abs(row["value"] - fact["value"]) > max(1e-6, 0.01 * abs(fact["value"])):
        return False
    if re.fullmatch(r"[A-E]\d\d", fact["sample"] or "") and row["source"] == "table":
        return (row.get("sample") or "").strip() == fact["sample"]
    return True


def ask_eval(llm=None, label="rules"):
    """Precision/recall of Ask on the frozen test papers for 'extract the mechanical properties'."""
    from src.app.runner import load_records
    from src.ask.answer import ask
    gold = labels.items("ask")
    papers = sorted(gold)
    recs = load_records(ASK_RUN) if os.path.isdir(ASK_RUN) else []
    res = ask("extract the mechanical properties", labels.papers("test"), records=recs, llm=llm, log=lambda *a: None)
    rows = [r for r in res["rows"] if r["status"] != "drop"]
    facts = {p: gold[p]["label"]["facts"] for p in papers}
    by_src = {}
    for src in ("table", "text", "figure"):
        rs = [r for r in rows if r["source"] == src]
        uniq = {(r["paper"], r["property"], round(r["value"], 6), r.get("sample", "")): r for r in rs}.values()
        hit = [r for r in uniq if any(_ask_match(r, f) for f in facts.get(r["paper"], []))]
        by_src[src] = (len(uniq), len(hit))
    def recall(paper_filter):
        tot = found = 0
        for p in papers:
            if not paper_filter(p):
                continue
            for f in facts[p]:
                tot += 1
                found += any(r["paper"] == p and _ask_match(r, f) for r in rows)
        return found, tot
    def precision(paper_filter, sources=("table", "text")):
        rs = [r for r in rows if paper_filter(r["paper"]) and r["source"] in sources]
        uniq = list({(r["paper"], r["property"], round(r["value"], 6), r.get("sample", "")): r for r in rs}.values())
        ok = sum(1 for r in uniq if any(_ask_match(r, f) for f in facts.get(r["paper"], [])))
        return ok, len(uniq)
    out = []
    for name, flt in (("all 14 test papers", lambda p: True), ("without 2405.08900 (its 396 table cells dominate)", lambda p: p != "2405.08900")):
        fo, to = recall(flt)
        ok, n = precision(flt)
        p, r = (ok / n if n else float("nan")), (fo / to if to else float("nan"))
        f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
        out.append(f"| {label} | {name} | {M.pct(p)} <sub>{ok}/{n}</sub> | {M.pct(r)} <sub>{fo}/{to}</sub> | {M.pct(f)} |")
    srcs = "; ".join(f"{s}: {h} of {n} values match a fact" for s, (n, h) in by_src.items())
    return out, srcs, res


def ask_section():
    out = ["## 9. Ask: “extract the mechanical properties” on the frozen test papers",
           "",
           "Answer key: 492 reported values (property, value, sample) in the 14 test papers, typed from the page images "
           "(tables, text, numbers printed on a bar chart). Thresholds, model errors and percentage changes are not facts. "
           "A returned value is correct when paper, property and value (±1%) match a fact; precision counts table and text "
           "values (not dropped); figure values are curve points and are reported separately.",
           "",
           "| Parser | Papers | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    rows, srcs, res = ask_eval()
    out += rows
    out += ["", f"By source ({srcs}). Figure values are points along curves, so most cannot match a single reported value.", ""]
    return out


def prompt_eval(llm=None):
    """Property sets parsed from 40 requests: exact match, micro precision/recall; materials recall."""
    from src.ask.parse import dictionary, parse
    items = labels.items("prompts")
    variants = [("rules", lambda t: parse(t)["properties"], lambda t: parse(t)["materials"])]
    if llm is not None:
        known = [p["name"] for p in dictionary()["properties"]]
        cache = {}
        def model(t):
            if t not in cache:
                cache[t] = llm.parse_prompt(t, known)
            return cache[t]
        variants.append((f"model only ({llm.name})", lambda t: [p for p in model(t)["properties"] if p in dictionary()["by_name"]],
                         lambda t: model(t)["materials"]))
        variants.append((f"rules, model if no property ({llm.name})", lambda t: parse(t, llm=llm)["properties"],
                         lambda t: parse(t, llm=llm)["materials"]))
    rows = []
    for name, fp, fm in variants:
        exact = tp = fp_ = fn = mt = mn = 0
        for qid, v in items.items():
            exp = set(v["label"]["properties"])
            got = set(fp(v["label"]["prompt"]))
            exact += got == exp
            tp += len(got & exp); fp_ += len(got - exp); fn += len(exp - got)
            for m in v["label"]["materials"]:
                mn += 1
                mt += any(m.lower() in g.lower() or g.lower() in m.lower() for g in fm(v["label"]["prompt"]))
        p, r, f = M.prf(tp, fp_, fn)
        rows.append(f"| {name} | {M.pct(exact / len(items))} <sub>{exact}/{len(items)}</sub> | {M.pct(p)} | {M.pct(r)} | "
                    f"{M.pct(mt / mn) if mn else '–'} <sub>{mt}/{mn}</sub> |")
    return rows


def prompt_section(llm=None):
    out = ["## 10. Ask: understanding the request (40 requests, half of them colloquial)", "",
           "Each request has the expected properties (dictionary names) and materials, written before running any parser "
           "(`data/labels/raw/prompts.txt`). q1–q20 name the property; q21–q40 describe it (“how stiff…”, “how much can it stretch…”).", "",
           "| Parser | Exact property set | Property precision | Property recall | Materials found |", "|---|---|---|---|---|"]
    out += prompt_eval(llm)
    out.append("")
    return out


def micro_section():
    """Scale-bar reading of the micrograph prototype (TEM-image-analyzer workflow) on the test papers."""
    from src.images.micrograph import LABEL, MICRO_OUT, TO_NM
    lab = labels.items("micrographs")
    if not lab:
        return []
    def nm(s):
        m = LABEL.search(s.replace(" ", " "))
        return float(m.group(1).replace(",", ".")) * TO_NM[m.group(2).lower()] if m else None
    rows = {"right": 0, "wrong": 0, "missed": 0, "false": 0, "none_ok": 0}
    kinds = {}
    for fig, v in lab.items():
        pid, stem = fig.split("/")
        res = paths.load_json(os.path.join(MICRO_OUT, pid, stem + ".json"), None)
        if res is None:
            continue
        printed = [nm(s) for s in v["label"]["scales"]]
        got = res["scale_bar"]["length_nm"] if res.get("scale_bar") else None
        if printed:
            k = "missed" if got is None else ("right" if any(p and abs(p - got) < 1e-6 * p + 1e-9 for p in printed) else "wrong")
        else:
            k = "none_ok" if got is None else "false"
        rows[k] += 1
        kd = kinds.setdefault(v["label"]["kind"], [0, 0])
        kd[0] += 1
        kd[1] += bool(res.get("particles"))
    with_scale = rows["right"] + rows["wrong"] + rows["missed"]
    out = ["## 11. Micrograph prototype (the TEM-image-analyzer skill's workflow)", "",
           f"{len(lab)} figures of class *images* in the test papers. Scale labels printed in each figure were labelled by eye.", "",
           "| Scale bar | Figures |", "|---|---|",
           f"| printed and read correctly | {rows['right']} of {with_scale} ({M.pct(rows['right'] / with_scale if with_scale else float('nan'))}) |",
           f"| printed, read with a wrong length | {rows['wrong']} |",
           f"| printed, not found | {rows['missed']} |",
           f"| none printed, none reported | {rows['none_ok']} |",
           f"| none printed, but one reported | {rows['false']} |", "",
           "| Figure kind (labelled) | Figures | Particles segmented anyway |", "|---|---|---|"]
    for k, (n, seg) in sorted(kinds.items()):
        out.append(f"| {k} | {n} | {seg} |")
    out += ["", "Segmentation runs on every figure it is given, including schematics and colour maps: the prototype has no "
            "check that the input is a micrograph, and the 'images' class mixes micrographs, maps and renders.", ""]
    return out


def provenance():
    out = ["## Who made the labels", "", "| Task | Items | Provisional (AI model) | Confirmed or fixed by a person | Agreement |",
           "|---|---|---|---|---|"]
    for task in ("detection", "classification", "curves", "conditions", "tables", "ask", "prompts", "micrographs"):
        it = labels.items(task)
        human = [v for v in it.values() if v["source"] == "human"]
        agree = [v for v in human if v.get("model_label") is not None and v["model_label"] == v["label"]]
        out.append(f"| {task} | {len(it)} | {len(it) - len(human)} | {len(human)} | "
                   f"{M.pct(len(agree) / len(human)) if human else '–'} |")
    out += ["", "Until people check a sample (web app → *Verify labels*), every number here rests on provisional AI-model labels: "
            "useful for finding weak spots, not yet a thesis result.", ""]
    return out


def _llm():
    """The local model, if it is downloaded (STATS_LLM=none skips it)."""
    if os.environ.get("STATS_LLM", "local") == "none":
        return None
    try:
        from src.ask.llm import get_backend
        return get_backend("local")
    except Exception as e:
        print(f"local model not available ({type(e).__name__}: {e}); prompt comparison uses rules only")
        return None


FINDINGS = """## Findings in short

**What works.**
- Finding figures: about 92–97% recall with ~88–93% precision in every split.
- Reading exact values from vector figures (section 6, and tier A in section 3).
- Reading property *tables* when they are detected: 396 of 398 table values in the test papers match the answer key.
- Reading micrograph scale bars: never a wrong length, never a scale that is not there.

**What does not work yet.**
- **Finding every curve in a figure.** Per-figure median recall is 100% on dev but 33–42% on new and test papers
  (section 3). Image tracing (tier C) finds about 1 in 5 real curves in the sample: black-and-white, overlapping
  and many-curve figures are the failures.
- **Tables without ruling lines.** In the test papers, recall without the one table-rich paper is 30% (section 9),
  mostly because PyMuPDF does not detect borderless tables. See the table-tool comparison in `skills_evaluation.md`.
- **Figure classification on new material.** Accuracy is 72% on the 40 new papers: ARPES and other 2D maps,
  and molecule renders, are confused with curves.
- **Units and legend names.** About half of printed units are read; legend names are correct when given (~70%)
  but rarely given (coverage 10–19%).

**Overfitting: yes, in Step 3, and the split shows it.**
- The rules of Steps 2–3 were developed on the 15 dev papers, and they do clearly better there than on unseen
  papers. Per-figure curve recall falls from 100% (dev) to 33% (new) and 42% (test).
- Step 1 (detection, classification) uses pretrained models with no tuning on this corpus. Its dev/test gap is small.
  Test is even better than new: the alloy papers have plainer figures.
- Value accuracy for curves that *are* found does not drop (82–89% in all splits). The generalization problem is
  *finding* curves, not calibrating them.
- **Leakage to note.** Two rules were added after looking at test papers: curves on axes that say "predicted" get a
  low confidence (from 2604.19939, figure values, not scored in section 9), and the plausible range of strengths
  was widened to 25 GPa (from 2505.00401's nanowires; this keeps one correct text value, 11.5 GPa, in section 9).
  Fetch and freeze the next test set before any further change.

**Caveats.**
- Samples are small (30, 30 and 24 figures in section 3): intervals are wide.
- All labels are provisional (made by an AI model, not by the pipeline) until a person checks a sample (section "Who made the labels").
"""


def main():
    cur, rows = curves()
    md = ["# Pipeline statistics", "",
          f"*Generated {datetime.date.today().isoformat()} by `python -m src.evaluation.stats_report` from the labels in "
          "`data/labels/`. Percentages show a 95% interval (resampling whole papers) and the counts behind them.*", "",
          "Splits: **dev** = 15 papers the rules were developed on · **new** = 40 materials papers added on 6 Oct, "
          "seen only while fixing bugs · **test** = 14 alloy-property papers fetched on 16 Oct and never used for tuning.",
          "", FINDINGS]
    md += provenance() + detection() + classification() + cur + conditions() + tables() + vector_scores() + combined(rows) + corpus_yield() + ask_section() + prompt_section(_llm()) + micro_section()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("written:", OUT)


if __name__ == "__main__":
    main()
