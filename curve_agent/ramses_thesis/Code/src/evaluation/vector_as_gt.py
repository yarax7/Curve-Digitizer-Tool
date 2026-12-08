"""Free ground truth from vector figures, and the accuracy of the raster method on real figures.

For every figure Tier A extracted exactly, the Step 1 crop is a 200 DPI raster render of the very
same figure. So running Tier C (Step 2 OCR axes + colour tracing) on that crop and comparing with
Tier A measures the raster method on real papers with no hand labelling:

  calibration error  Tier C's axis mapping evaluated at Tier A's exact tick positions,
                     |value error| as % of the axis span
  trace error        distance from each Tier C point to the nearest Tier A curve point,
                     in axis-normalised units (% of span; log axes in decades)
  coverage           share of Tier A curve points with a Tier C point within 1% of span

It also saves each Tier A result as ground truth (schema v2, source "vector") in
data/ground_truth/<paper>/<figure>.json, unless a file already exists there (human labels win).

Usage (from Code/):
    python -m src.evaluation.vector_as_gt              # all Tier A figures
    python -m src.evaluation.vector_as_gt --no-save    # only measure
"""
import argparse
import math
import os

import numpy as np

from src.common import paths
from src.step3_extraction.series import to_pixel, to_value

PT_PER_PX = 72.0 / 200.0


def _norm(axis, v, lo, hi):
    """Value -> position in [0, 1] of the axis span (log axes in log space)."""
    if axis["scale"] == "log":
        if v <= 0:
            return None
        return (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return (v - lo) / (hi - lo)


def _span(axis):
    vals = [t["value"] for t in axis["tick_labels"] if t["kept"]]
    return min(vals), max(vals)


def ground_truth_from_vector(res):
    """Schema v2 ground truth from a Tier A result."""
    panels = []
    for p in res["panels"]:
        entry = {"title": p.get("title"), "plot_box": p.get("plot_box")}
        for ax in ("x", "y"):
            a = p.get(ax)
            entry[ax] = None if not a else {
                "label": a.get("label_name") or a.get("label"),
                "unit": a.get("unit"),
                "scale": a["scale"],
                "points": [{"pixel": t["px"], "value": t["value"]} for t in a["tick_labels"] if t["kept"]],
                "tick_values": [t["value"] for t in a["tick_labels"] if t["kept"]],
            }
        panels.append(entry)
    series = []
    for s in res["series"]:
        pts = [p for path in s["paths"] for p in path]
        step = max(1, len(pts) // 400)                       # keep files readable
        series.append({"panel": s["panel"], "name": s.get("name"), "kind": s["kind"], "points": pts[::step]})
    return {
        "_verified": True,
        "_note": "Automatic ground truth from the PDF vector layer (Tier A). Spot-check the overlay "
                 "data/step3_output/<paper>/<figure>_replot.png; set _verified to false if it is wrong.",
        "schema": 2,
        "source": "vector",
        "figure": res["figure"],
        "panels": panels,
        "series": series,
        "legend": {"present": res["legend"]["present"], "entries": [e["text"] for e in res["legend"]["entries"]]},
    }


def _match_panels(a_panels, c_panels):
    pairs = []
    for ai, ap in enumerate(a_panels):
        if not (ap.get("x") and ap.get("y")):
            continue
        ab = ap["plot_box"]
        ac = ((ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2)
        best, bd = None, None
        for ci, cp in enumerate(c_panels):
            if not (cp.get("x") and cp.get("y")):
                continue
            cb = cp["plot_box"]
            d = math.dist(ac, ((cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2))
            if bd is None or d < bd:
                best, bd = ci, d
        if best is not None and bd < 0.25 * max(ab[2] - ab[0], ab[3] - ab[1]):
            pairs.append((ai, best))
    return pairs


def compare(a_res, c_res):
    """Calibration and trace errors of the raster result against the vector result."""
    cal_err, trace_err, covered, total = [], [], 0, 0
    for ai, ci in _match_panels(a_res["panels"], c_res["panels"]):
        ap, cp = a_res["panels"][ai], c_res["panels"][ci]
        spans = {}
        for ax in ("x", "y"):
            lo, hi = _span(ap[ax])
            spans[ax] = (lo, hi)
            for t in ap[ax]["tick_labels"]:
                if not t["kept"]:
                    continue
                v = to_value(cp[ax], t["px"])
                n_true = _norm(ap[ax], t["value"], lo, hi)
                n_c = _norm(ap[ax], v, lo, hi)
                if n_true is not None and n_c is not None:
                    cal_err.append(abs(n_c - n_true) * 100)

        def normed(res_panel_series, axes_panel):
            out = []
            for s in res_panel_series:
                for path in s["paths"]:
                    for x, y in path:
                        nx = _norm(axes_panel["x"], x, *spans["x"])
                        ny = _norm(axes_panel["y"], y, *spans["y"])
                        if nx is not None and ny is not None:
                            out.append((nx, ny))
            return np.array(out) if out else np.zeros((0, 2))

        A = normed([s for s in a_res["series"] if s["panel"] == ai + 1 and s["kind"] != "area"], ap)
        C = normed([s for s in c_res["series"] if s["panel"] == ci + 1], ap)
        if len(A) == 0 or len(C) == 0:
            continue
        A = A[:: max(1, len(A) // 3000)]
        C = C[:: max(1, len(C) // 3000)]
        d_c = np.sqrt(((C[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        # a point more than a full span away is simply wrong; cap so one wild figure (e.g. a log
        # axis traced near zero) cannot dominate the statistics
        trace_err += list(np.minimum(d_c * 100, 100.0))
        d_a = np.sqrt(((A[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        covered += int((d_a * 100 <= 1.0).sum())
        total += len(A)
    return cal_err, trace_err, covered, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-save", action="store_true", help="do not write ground-truth files")
    args = parser.parse_args()

    from src.step3_extraction.raster import extract_raster

    cal_all, trace_all, cov, tot, n_fig, saved = [], [], 0, 0, 0, 0
    rows = []
    for pid in paths.paper_ids():
        d = paths.step3_dir(pid)
        if not os.path.isdir(d):
            continue
        recs = {r["file"][:-4]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])}
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json"):
                continue
            a_res = paths.load_json(os.path.join(d, f))
            if a_res.get("tier") != "A_vector":
                continue
            stem = f[:-5]
            rec = recs.get(stem)
            # only compare when Tier A read exactly the Step 1 crop (same pixel frame)
            if rec is None or abs(a_res["source"]["clip_pt"][0] - rec["box_px"][0] * PT_PER_PX) > 0.5:
                continue
            if not args.no_save:
                gt_path = os.path.join(paths.ground_truth_dir(pid), f"{stem}.json")
                if not os.path.exists(gt_path):
                    paths.save_json(gt_path, ground_truth_from_vector(a_res))
                    saved += 1
            c_res, _, why = extract_raster(pid, stem, rec)
            if c_res is None:
                rows.append((f"{pid}/{stem}", None, None, None, why))
                continue
            cal, tr, cv, tt = compare(a_res, c_res)
            n_fig += 1
            cal_all += cal
            trace_all += tr
            cov += cv
            tot += tt
            rows.append((f"{pid}/{stem}", np.median(cal) if cal else None, np.median(tr) if tr else None,
                         cv / tt if tt else None, ""))

    print(f"{'figure':32} {'calib err %':>11} {'trace err %':>11} {'coverage':>9}")
    for name, c, t, cv, why in rows:
        fmt = lambda v, p="{:.2f}": "-" if v is None else p.format(v)
        print(f"{name:32} {fmt(c):>11} {fmt(t):>11} {fmt(cv, '{:.0%}'):>9}  {why}")
    print(f"\nfigures compared: {n_fig}   ground-truth files written: {saved}")
    if cal_all:
        c = np.array(cal_all)
        print(f"calibration error (% of axis span): median {np.median(c):.3f}  p95 {np.percentile(c, 95):.3f}  "
              f"within 1%: {100 * (c <= 1).mean():.1f}%")
    if trace_all:
        t = np.array(trace_all)
        print(f"trace error (% of span):            median {np.median(t):.3f}  p95 {np.percentile(t, 95):.3f}  "
              f"within 1%: {100 * (t <= 1).mean():.1f}%")
    if tot:
        print(f"coverage of vector curve points within 1%: {100 * cov / tot:.1f}%")
    return {"calibration": cal_all, "trace": trace_all, "coverage": cov / tot if tot else None, "rows": rows}


if __name__ == "__main__":
    main()
