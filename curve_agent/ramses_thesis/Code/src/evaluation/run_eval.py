"""Evaluation harness (Paper2Agent's method: measure each part by taking it away).

Writes docs/results.md with:
  1. Raster vs vector on the same real figures   (vector_as_gt: free ground truth, 36+ figures)
  2. Synthetic stress tests, tiers A and C        (exact truth; not real papers)
  3. Ablation: tick-mark refinement               Tier A on synthetic PDFs with/without it
  4. Ablation: consensus (RANSAC) axis fit        Step 2 on real figures with/without it,
                                                  scored against vector ground truth
  5. Verifier usefulness                          trace error of figures it flagged vs passed
  6. Human-labelled figures                       once you have labelled some (score.py)
  7. Optional AI tier (repeated runs)             only if a Claude backend is configured

Usage (from Code/):
    python -m src.evaluation.run_eval               # everything that does not need OCR models
    python -m src.evaluation.run_eval --with-ocr    # also re-evaluates Tier C on synthetic PNGs (slow on CPU)
    python -m src.evaluation.run_eval --vlm-runs 3  # also the AI tier, 3 repeats (costs API usage)
"""
import argparse
import datetime
import io
import os
from contextlib import redirect_stdout

import numpy as np
from PIL import Image

from src.common import paths

DOC = os.path.join(paths.ROOT, "docs", "results.md")


def _stats(a):
    a = np.array(a)
    if len(a) == 0:
        return "-", "-", "-"
    return f"{np.median(a):.3f}", f"{np.percentile(a, 95):.3f}", f"{100 * (a <= 1).mean():.1f}%"


class _NoOcr:
    """Ablations re-use saved OCR text; if the changed geometry asks for a new read, return nothing."""

    def read(self, img, rotate_cw=False):
        return []


def _run_vector_as_gt():
    import sys
    from src.evaluation import vector_as_gt
    old = sys.argv
    sys.argv = ["vector_as_gt", "--no-save"]
    try:
        return vector_as_gt.main()
    finally:
        sys.argv = old


def section_synthetic(lines, with_ocr):
    from src.evaluation import synth_plots
    from src.step3_extraction.vector import extract_vector
    if not os.path.exists(os.path.join(paths.SYNTH, "lin_basic.json")):
        for i, case in enumerate(synth_plots.CASES):
            synth_plots.make_case(case, paths.SYNTH, 7 + i)
    lines += ["## 2. Synthetic stress tests (exact truth, not real papers)", "",
              "Median error per plot, % of axis span. n = series found.", ""]
    if with_ocr:
        with redirect_stdout(io.StringIO()) as buf:
            rows = synth_plots.evaluate(paths.SYNTH)
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        lines += ["| Case | A calibration | A trace | A n | C calibration | C trace | C n |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            a, c = r.get("A", (None, None, 0)), r.get("C", (None, None, 0))
            lines.append(f"| {r['case']} | {fmt(a[0])} | {fmt(a[1])} | {a[2]} | {fmt(c[0])} | {fmt(c[1])} | {c[2]} |")
    else:
        lines += ["| Case | A calibration | A trace | A n |", "|---|---|---|---|"]
        for case in synth_plots.CASES:
            truth = paths.load_json(os.path.join(paths.SYNTH, f"{case[0]}.json"))
            res, _ = extract_vector(os.path.join(paths.SYNTH, f"{case[0]}.pdf"), 1, None)
            if res is None or not res["series"]:
                lines.append(f"| {case[0]} | - | - | 0 |")
                continue
            cal, tr = synth_plots.score_against_truth(res, truth)
            lines.append(f"| {case[0]} | {np.median(cal):.2f} | {np.median(tr):.2f} | {len(res['series'])} |")
        lines += ["", "(Tier C columns: run with `--with-ocr`.)"]
    lines.append("")


def section_ablation_ticks(lines):
    from src.evaluation import synth_plots
    from src.step3_extraction import vector
    lines += ["## 3. Ablation: tick-mark refinement (Tier A)", "",
              "Calibration error on the synthetic PDFs, with tick positions taken from the tick marks "
              "(normal) vs from the centres of the tick labels.", "",
              "| Variant | Median | p95 | Within 1% |", "|---|---|---|---|"]
    for flag, name in ((True, "tick marks (normal)"), (False, "label centres (ablated)")):
        vector.REFINE_TICKS = flag
        errs = []
        for case in synth_plots.CASES:
            truth = paths.load_json(os.path.join(paths.SYNTH, f"{case[0]}.json"))
            res, _ = vector.extract_vector(os.path.join(paths.SYNTH, f"{case[0]}.pdf"), 1, None)
            if res and res["panels"]:
                cal, _ = synth_plots.score_against_truth(res, truth)
                errs += cal
        m, p, w = _stats(errs)
        lines.append(f"| {name} | {m} | {p} | {w} |")
    vector.REFINE_TICKS = True
    lines.append("")


def section_ablation_consensus(lines):
    from src.evaluation.score import Acc, score_v2
    from src.step2_context import ticks
    from src.step2_context.analysis import analyze_figure
    lines += ["## 4. Ablation: consensus (RANSAC) axis fit (Step 2)", "",
              "Step 2 re-run from its saved OCR text on the real figures that have vector ground truth, "
              "with the consensus fit (normal) vs plain least squares on every tick.", "",
              "| Variant | Median | p95 | Within 1% | Scale correct |", "|---|---|---|---|---|"]
    jobs = []
    for pid in paths.paper_ids():
        gd = paths.ground_truth_dir(pid)
        if not os.path.isdir(gd):
            continue
        for f in os.listdir(gd):
            gt = paths.load_json(os.path.join(gd, f)) if f.endswith(".json") else None
            s2 = paths.load_json(os.path.join(paths.step2_dir(pid), f)) if gt else None
            fig = next((p for _, p in paths.find_figures(pid) if os.path.basename(p) == f[:-5] + ".png"), None)
            if gt and gt.get("source") == "vector" and s2 and s2.get("_ocr") and fig:
                jobs.append((gt, s2["_ocr"], fig))
    for flag, name in ((True, "consensus (normal)"), (False, "least squares (ablated)")):
        ticks.USE_CONSENSUS = flag
        acc = Acc()
        for gt, ocr_cache, fig in jobs:
            res = analyze_figure(Image.open(fig), _NoOcr(), cache=ocr_cache)
            score_v2(gt, res, acc)
        m, p, w = _stats(acc.lists["calibration error %"])
        h, n = acc.hits["scale correct"]
        lines.append(f"| {name} | {m} | {p} | {w} | {h}/{n} |")
    ticks.USE_CONSENSUS = True
    lines += ["", f"Figures: {len(jobs)}.", ""]


def section_verifier(lines, vg):
    lines += ["## 5. Does the verifier flag the bad extractions?", "",
              "Tier C figures in the comparison above, split by whether the verifier marked them "
              "`needs_review`; median trace error of each group (% of span).", ""]
    flagged, passed = [], []
    for name, cal, tr, cov, why in vg["rows"]:
        if tr is None:
            continue
        pid, stem = name.split("/")
        from src.step3_extraction.raster import extract_raster
        from src.step3_extraction.verify import verify
        res, img, _ = extract_raster(pid, stem)
        if res is None:
            continue
        v = verify(res, img)
        (flagged if v["needs_review"] else passed).append(tr)
    lines += ["| Group | Figures | Median trace error |", "|---|---|---|",
              f"| flagged for review | {len(flagged)} | {np.median(flagged):.2f} |" if flagged else "| flagged for review | 0 | - |",
              f"| passed | {len(passed)} | {np.median(passed):.2f} |" if passed else "| passed | 0 | - |", ""]


def section_human(lines):
    from src.evaluation import score
    buf = io.StringIO()
    import sys
    old = sys.argv
    sys.argv = ["score", "--source", "human"]
    try:
        with redirect_stdout(buf):
            score.main()
    finally:
        sys.argv = old
    lines += ["## 6. Human-labelled figures", "", "```", buf.getvalue().strip(), "```", ""]


def section_vlm(lines, runs):
    from src.step3_extraction import vlm
    lines += ["## 7. Optional AI tier (Claude reading the chart image)", ""]
    if runs <= 0:
        lines += ["Not run (use `--vlm-runs N`; it costs API usage).", ""]
        return
    if vlm.available() is None:
        lines += ["Not run: no Claude backend configured (see TODO.md, optional AI tier).", ""]
        return
    from src.evaluation import synth_plots
    errs = []
    for case in synth_plots.CASES:
        truth = paths.load_json(os.path.join(paths.SYNTH, f"{case[0]}.json"))
        img = Image.open(os.path.join(paths.SYNTH, f"{case[0]}.png"))
        for _ in range(runs):
            out = vlm.extract_with_vlm(img)
            if out.get("status") != "ok":
                continue
            fake = {"panels": [], "series": []}
            for i, p in enumerate(out["data"]["panels"], 1):
                fake["series"] += [{"panel": i, "kind": "trace", "paths": [s["points"]]} for s in p["series"]]
            # compare in data space only (the model reports values, not pixels)
            for ti, tp in enumerate(truth["panels"]):
                spans = {ax: (tp[ax]["scale"], min(q["value"] for q in tp[ax]["points"]), max(q["value"] for q in tp[ax]["points"])) for ax in ("x", "y")}
                T = [(synth_plots._norm(spans["x"][0], x, *spans["x"][1:]), synth_plots._norm(spans["y"][0], y, *spans["y"][1:]))
                     for s in truth["series"] if s["panel"] == ti + 1 for x, y in s["points"]]
                P = [(synth_plots._norm(spans["x"][0], x, *spans["x"][1:]), synth_plots._norm(spans["y"][0], y, *spans["y"][1:]))
                     for s in fake["series"] if s["panel"] == ti + 1 for x, y in s["paths"][0]]
                T = np.array([t for t in T if None not in t])
                P = np.array([q for q in P if None not in q])
                if len(T) and len(P):
                    d = np.sqrt(((P[:, None, :] - T[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
                    errs += list(np.minimum(d * 100, 100))
    m, p, w = _stats(errs)
    lines += [f"Synthetic set, {runs} run(s) per plot. Trace error (% of span): median {m}, p95 {p}, within 1%: {w}.", ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-ocr", action="store_true")
    parser.add_argument("--vlm-runs", type=int, default=0)
    args = parser.parse_args()

    lines = ["# Results", "",
             f"Generated by `python -m src.evaluation.run_eval` on {datetime.date.today().isoformat()}. "
             "Regenerate after any pipeline change; do not edit by hand.", ""]
    vg = _run_vector_as_gt_quiet()
    section_vector_vs_raster_from(lines, vg)
    section_synthetic(lines, args.with_ocr)
    section_ablation_ticks(lines)
    section_ablation_consensus(lines)
    section_verifier(lines, vg)
    section_human(lines)
    section_vlm(lines, args.vlm_runs)
    with open(DOC, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {DOC}")


def _run_vector_as_gt_quiet():
    with redirect_stdout(io.StringIO()):
        return _run_vector_as_gt()


def section_vector_vs_raster_from(lines, r):
    rows = [x for x in r["rows"] if x[1] is not None]
    lines += ["## 1. Raster method vs exact vector data, same real figures", "",
              f"{len(rows)} real figures from the corpus that have a vector layer. The Step 1 crop is a 200 DPI "
              "raster of the same figure, so Tier A's exact output is ground truth for the raster pipeline "
              "(Step 2 OCR axes + Tier C colour tracing). Errors are % of the axis span (log axes in decades), "
              "capped at 100%.", "",
              "| Measure | Median | p95 | Within 1% |", "|---|---|---|---|"]
    m, p, w = _stats(r["calibration"])
    lines.append(f"| Calibration (Step 2 OCR) | {m} | {p} | {w} |")
    m, p, w = _stats(r["trace"])
    lines.append(f"| Trace (Tier C colour tracing) | {m} | {p} | {w} |")
    if r["coverage"] is not None:
        lines += ["", f"Coverage: {100 * r['coverage']:.1f}% of the true curve points have a traced point within 1% of span."]
    lines.append("")


if __name__ == "__main__":
    main()
