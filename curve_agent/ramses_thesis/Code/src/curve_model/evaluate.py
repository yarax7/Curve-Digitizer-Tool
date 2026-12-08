"""Held-out comparison of curve finding: rule-based tracing (tier C) vs the trained model (C_model).

Ground truth: figures whose curves are exact from the PDF vector layer. Both methods only see the
200 DPI image of the figure (as for a scanned or bitmap figure), and both use the same Step 2 axes,
so the comparison is about finding and separating curves, in pixel space (no calibration effect):

    curve recall      share of true curves for which ONE predicted series covers >= 50% of the curve
                      (points within TOL of the plot size); median per figure and pooled
    series precision  share of predicted series with >= 50% of their points on some true curve
    point coverage    share of true curve points with a predicted point within TOL
    point precision   share of predicted points within TOL of a true curve

Second check, on raster-only figures with labelled curve counts (data/labels/curves.json): how often
the number of series equals the true number of curves.

Usage (from Code/):
    python -m src.curve_model.evaluate --models curvenet_dev curvenet_full --splits dev new test
Writes docs/curve_model_eval.md and data/curve_train/eval.json.
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from src.common import paths
from src.curve_model.real import vector_figures
from src.evaluation.labels import items, split_of
from src.evaluation.metrics import bootstrap

TOL = 0.015
DOC = os.path.join(paths.ROOT, "docs", "curve_model_eval.md")


def densify(path, step=2.0):
    p = np.asarray(path, float)
    if len(p) < 2:
        return p
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = int(np.hypot(*(b - a)) // step)
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 2)[1:]]
    return np.array(out)


def truth_curves(res):
    curves = []
    for s in res["series"]:
        if s["kind"] == "area":
            continue
        pts = [densify(p) if s["kind"] != "markers" else np.asarray(p, float) for p in s["px_paths"] if len(p)]
        pts = np.vstack(pts) if pts else np.zeros((0, 2))
        if len(pts) >= 2:
            curves.append(pts)
    return curves


def pred_curves(res):
    out = []
    for s in (res or {}).get("series", []):
        pts = [densify(p) if s["kind"] != "markers" else np.asarray(p, float) for p in s.get("px_paths", []) if len(p)]
        if pts:
            out.append(np.vstack(pts))
    return out


def score(truth, pred, scale):
    """Per-figure counts. scale = (w, h) of the plot area in pixels."""
    sc = np.asarray(scale, float)
    T = [t / sc for t in truth]
    P = [p / sc for p in pred]
    found = 0
    trees = [cKDTree(p) for p in P]
    for t in T:
        if any((tr.query(t)[0] <= TOL).mean() >= 0.5 for tr in trees):
            found += 1
    allT = np.vstack(T) if T else np.zeros((0, 2))
    allP = np.vstack(P) if P else np.zeros((0, 2))
    good_series = 0
    if len(allT):
        tt = cKDTree(allT)
        good_series = sum(1 for p in P if (tt.query(p)[0] <= TOL).mean() >= 0.5)
        pt_prec = (tt.query(allP)[0] <= TOL).sum() if len(allP) else 0
    else:
        pt_prec = 0
    cov = (cKDTree(allP).query(allT)[0] <= TOL).sum() if len(allP) and len(allT) else 0
    # "on-curve" matching suits sparse predictions (tables of a few points): a true curve is matched
    # when some predicted series has >= 50% of its points on that curve
    t_trees = [cKDTree(t) for t in T]
    matched = set()
    for p in P:
        if len(p) < 2:
            continue
        for i, tr in enumerate(t_trees):
            if (tr.query(p)[0] <= TOL).mean() >= 0.5:
                matched.add(i)
    return {"n_true": len(T), "found": found, "n_pred": len(P), "good_series": good_series, "matched": len(matched),
            "pts_true": len(allT), "pts_covered": int(cov), "pts_pred": len(allP), "pts_on_curve": int(pt_prec)}


def truth_values(res):
    """Single-panel vector figure -> {"curves": normalised true curves, "axes": (x, y), "spans": ...};
    None for multi-panel figures (a table from DePlot cannot be assigned to panels)."""
    from src.evaluation.vector_as_gt import _span
    panels = [p for p in res["panels"] if p.get("x") and p.get("y")]
    if len(panels) != 1:
        return None
    p = panels[0]
    spans = {ax: _span(p[ax]) for ax in ("x", "y")}
    if any(lo == hi for lo, hi in spans.values()):
        return None
    vt = {"axes": (p["x"], p["y"]), "spans": spans}
    curves = []
    for s in res["series"]:
        if s["kind"] == "area":
            continue
        pts = [densify(c, 0.004) if s["kind"] != "markers" else c for c in
               (norm_values(path, vt) for path in s["paths"]) if len(c)]
        pts = np.vstack(pts) if pts else np.zeros((0, 2))
        if len(pts) >= 2:
            curves.append(pts)
    vt["curves"] = curves
    return vt if curves else None


def norm_values(pts, vt):
    from src.evaluation.vector_as_gt import _norm
    ax, ay = vt["axes"]
    out = []
    for x, y in pts:
        nx, ny = _norm(ax, x, *vt["spans"]["x"]), _norm(ay, y, *vt["spans"]["y"])
        if nx is not None and ny is not None and -0.5 < nx < 1.5 and -0.5 < ny < 1.5:
            out.append((nx, ny))
    return np.asarray(out, float).reshape(-1, 2)


def pred_values(res, vt):
    """Predicted curves in the true axes' normalised value space (calibration errors included)."""
    if not res:
        return []
    if "_table" in res:
        series = [pts for pts in res["_table"].values()]
        return [c for c in (norm_values(s, vt) for s in series) if len(c)]
    out = []
    for s in res.get("series", []):
        pts = [norm_values(path, vt) for path in s["paths"]]
        pts = [densify(c, 0.004) if s["kind"] != "markers" else c for c in pts if len(c)]
        if pts:
            out.append(np.vstack(pts))
    return out


def plot_scale(res):
    boxes = [p["plot_box"] for p in res["panels"] if p.get("plot_box")]
    if not boxes:
        w, h = res.get("size", [500, 400])
        return (w, h)
    return (float(np.mean([b[2] - b[0] for b in boxes])), float(np.mean([b[3] - b[1] for b in boxes])))


def run_method(method, pid, stem, rec):
    from src.agents.figure_agent import ensure_step2
    if ensure_step2(pid, stem) is None:
        return None
    if method == "rules":
        from src.step3_extraction.raster import extract_raster
        res, _, _ = extract_raster(pid, stem, rec)
    else:
        from src.curve_model.infer import extract_model
        res, _, _ = extract_model(pid, stem, rec, name=method)
    return res


def aggregate(rows):
    def pooled(rs, a, b):
        s = sum(r[b] for r in rs)
        return sum(r[a] for r in rs) / s if s else float("nan")

    def median_recall(rs):
        v = [r["found"] / r["n_true"] for r in rs if r["n_true"]]
        return float(np.median(v)) if v else float("nan")

    by_paper = {}
    for r in rows:
        by_paper.setdefault(r["paper"], []).append(r)
    units = list(by_paper.values())
    flat = lambda us: [r for u in us for r in u]
    out = {"figures": len(rows), "papers": len(units), "true_curves": sum(r["n_true"] for r in rows)}
    for key, fn in (("curve_recall", lambda rs: pooled(rs, "found", "n_true")),
                    ("matched_recall", lambda rs: pooled(rs, "matched", "n_true")),
                    ("median_fig_recall", median_recall),
                    ("series_precision", lambda rs: pooled(rs, "good_series", "n_pred")),
                    ("point_coverage", lambda rs: pooled(rs, "pts_covered", "pts_true")),
                    ("point_precision", lambda rs: pooled(rs, "pts_on_curve", "pts_pred"))):
        v = fn(rows)
        lo, hi = bootstrap(units, lambda us, fn=fn: fn(flat(us)), n=1000)
        out[key] = (v, lo, hi)
    out["series_per_true_curve"] = sum(r["n_pred"] for r in rows) / max(1, out["true_curves"])
    return out


def count_check(methods, splits):
    """Raster-only labelled figures: does the number of series equal the true number of curves?"""
    from src.step3_extraction.raster import extract_raster  # noqa: F401  (loads the rules tier)
    labels = items("curves")
    rows = []
    for fid, rec in labels.items():
        pid, stem = fid.split("/")
        sp = split_of(pid)
        if sp not in splits:
            continue
        saved = paths.load_json(os.path.join(paths.step3_dir(pid), f"{stem}.json"))
        if not saved or not saved.get("tier", "").startswith("C"):
            continue
        true_n = rec["label"].get("true")
        if not true_n:
            continue
        row = {"figure": fid, "split": sp, "true": true_n}
        for m in methods:
            res = run_method(m, pid, stem, None)
            row[m] = len(res["series"]) if res else 0
        rows.append(row)
    return rows


def fmt(t):
    v, lo, hi = t
    return "–" if v != v else f"{100 * v:.0f}% ({100 * lo:.0f}–{100 * hi:.0f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["curvenet"])
    ap.add_argument("--splits", nargs="+", default=["dev", "new", "test"])
    ap.add_argument("--no-counts", action="store_true")
    ap.add_argument("--deplot", action="store_true", help="also compare the pretrained DePlot model (value space)")
    a = ap.parse_args()
    methods = ["rules"] + a.models
    cards = {m: paths.load_json(os.path.join(paths.ROOT, "models", f"{m.split(':')[-1]}.json"), default={})
             for m in a.models}

    rows = {m: [] for m in methods}
    vmethods = methods + (["deplot"] if a.deplot else [])
    vrows = {m: [] for m in vmethods}
    for pid, stem, res, img_path in vector_figures(set(a.splits)):
        if (res.get("verification") or {}).get("needs_review"):
            continue
        truth = truth_curves(res)
        if not truth:
            continue
        rec = {r["file"][:-4]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"))}[stem]
        where = {"paper": pid, "figure": stem, "split": split_of(pid)}
        preds = {}
        for m in methods:
            preds[m] = run_method(m, pid, stem, rec)
            row = score(truth, pred_curves(preds[m]), plot_scale(res))
            rows[m].append({**row, **where})
        line = "  ".join(f"{m}: {rows[m][-1]['found']}/{rows[m][-1]['n_true']}" for m in methods)
        vt = truth_values(res) if a.deplot else None
        if vt:                                       # single-panel figure: value-space comparison
            if "deplot" in vmethods:
                from PIL import Image

                from src.curve_model import deplot
                table = deplot.parse_table(deplot.read_table(Image.open(img_path)))
                preds["deplot"] = {"_table": table}
            for m in vmethods:
                row = score(vt["curves"], pred_values(preds.get(m), vt), (1.0, 1.0))
                vrows[m].append({**row, **where})
            line += f"   | values: " + "  ".join(f"{m}: {vrows[m][-1]['matched']}/{vrows[m][-1]['n_true']}" for m in vmethods)
        print(pid, stem, line)

    result = {"tol": TOL, "methods": methods, "cards": {m: {k: c.get(k) for k in ("real_splits", "n_synthetic", "n_real", "iters", "minutes")} for m, c in cards.items()},
              "by_split": {}, "rows": rows}
    for sp in a.splits:
        result["by_split"][sp] = {m: aggregate([r for r in rows[m] if r["split"] == sp]) for m in methods}
    if a.deplot:
        result["value_space"] = {sp: {m: aggregate([r for r in vrows[m] if r["split"] == sp]) for m in vmethods}
                                 for sp in a.splits}
        result["vmethods"] = vmethods
    counts = [] if a.no_counts else count_check(methods, a.splits)
    result["counts"] = counts
    os.makedirs(os.path.join(paths.DATA, "curve_train"), exist_ok=True)
    with open(os.path.join(paths.DATA, "curve_train", "eval.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=float)
    write_doc(result, a.splits)
    print(f"written {DOC}")


def write_doc(result, splits):
    methods = result["methods"]
    seen = {m: set(result["cards"].get(m, {}).get("real_splits") or []) for m in methods}
    L = ["# Curve model: held-out evaluation", "",
         "*Generated by `python -m src.curve_model.evaluate`. Do not edit by hand.*", "",
         "Ground truth: curves read exactly from the PDF vector layer. Every method sees only the 200 DPI "
         "image of the figure and the same Step 2 axes; scores are in pixel space, tolerance "
         f"{100 * result['tol']:.1f}% of the plot size. Intervals: 95% bootstrap over papers.", "",
         "Methods:", "- **rules**: the existing colour-tracing tier C (built by hand on the dev papers)."]
    for m in methods[1:]:
        c = result["cards"].get(m, {})
        L.append(f"- **{m}**: trained on {c.get('n_synthetic')} synthetic plots + {c.get('n_real')} real figures "
                 f"from splits {', '.join(c.get('real_splits') or []) or 'none'} ({c.get('iters')} steps, "
                 f"{c.get('minutes')} min).")
    L += ["", "A cell is marked *(trained on)* when the model saw real figures from that split; only the other "
          "cells measure generalization.", ""]
    L += ["## Curve finding in pixel space (same Step 2 axes for every method)", ""]
    for key, title in (("curve_recall", "Curve recall (pooled)"), ("median_fig_recall", "Curve recall, median per figure"),
                       ("series_precision", "Series precision"), ("point_coverage", "Point coverage"),
                       ("point_precision", "Point precision")):
        L += [f"### {title}", "", "| split | figures | true curves | " + " | ".join(methods) + " |",
              "|---|---|---|" + "---|" * len(methods)]
        for sp in splits:
            agg = result["by_split"][sp]
            cells = [fmt(agg[m][key]) + (" *(trained on)*" if sp in seen[m] else "") for m in methods]
            L.append(f"| {sp} | {agg['rules']['figures']} | {agg['rules']['true_curves']} | " + " | ".join(cells) + " |")
        L.append("")
    if result.get("value_space"):
        vm = result["vmethods"]
        L += ["## Against an existing pretrained model (DePlot), in axis-value space", "",
              "DePlot (google/deplot) writes the data table behind a chart from the image alone. It cannot "
              "assign values to panels, so this comparison uses single-panel figures only, in the true axes' "
              "normalised value space (so axis-reading errors count, for every method). A curve counts as "
              "found when one predicted series has at least half its points on it (suits DePlot's sparse tables).", ""]
        for key, title in (("matched_recall", "Curves found (on-curve match)"),
                           ("series_precision", "Series precision"), ("point_precision", "Point precision")):
            L += [f"### {title}", "", "| split | figures | true curves | " + " | ".join(vm) + " |",
                  "|---|---|---|" + "---|" * len(vm)]
            for sp in splits:
                agg = result["value_space"][sp]
                cells = [fmt(agg[m][key]) + (" *(trained on)*" if sp in seen.get(m, set()) else "") for m in vm]
                L.append(f"| {sp} | {agg['rules']['figures']} | {agg['rules']['true_curves']} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["### Predicted series per true curve (1.0 is ideal; > 1 means curves split into pieces)", "",
          "| split | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for sp in splits:
        agg = result["by_split"][sp]
        L.append(f"| {sp} | " + " | ".join(f"{agg[m]['series_per_true_curve']:.2f}" for m in methods) + " |")
    if result["counts"]:
        L += ["", "### Raster-only figures: number of series vs labelled number of curves", "",
              "| split | figures | " + " | ".join(f"{m} exact / within ±1" for m in methods) + " |",
              "|---|---|" + "---|" * len(methods)]
        for sp in splits:
            rs = [r for r in result["counts"] if r["split"] == sp]
            if not rs:
                continue
            cells = []
            for m in methods:
                ex = sum(1 for r in rs if r[m] == r["true"]) / len(rs)
                w1 = sum(1 for r in rs if abs(r[m] - r["true"]) <= 1) / len(rs)
                cells.append(f"{100 * ex:.0f}% / {100 * w1:.0f}%")
            L.append(f"| {sp} | {len(rs)} | " + " | ".join(cells) + " |")
        L += ["", "Labels for these counts are the provisional AI-model labels (see pipeline_stats.md)."]
    with open(DOC, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
