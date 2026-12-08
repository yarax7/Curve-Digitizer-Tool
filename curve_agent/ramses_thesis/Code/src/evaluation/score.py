"""Score pipeline output against verified ground truth, per ground-truth source and per tier.

Ground truth (data/ground_truth/<paper>/<figure>.json, only "_verified": true is scored):
  schema v2  source "human" (annotate.py), "vector" (vector_as_gt.py)
  schema v1  hand-edited Step 2 templates (make_label_templates.py) - scored as before

Metrics (v2):
  calibration error   predicted value at each ground-truth reference pixel, |error| as % of the
                      axis span (log axes in decades)
  scale               linear/log correct
  tick recall/prec.   printed tick values found
  label / unit        normalised text match, where the ground truth has one
  trace error         Step 3 series vs ground-truth series, % of span (when both exist)

Usage (from Code/):
    python -m src.evaluation.score                        # Step 3 output (falls back to Step 2)
    python -m src.evaluation.score --pred step2           # Step 2 only (axes, labels)
    python -m src.evaluation.score --source human         # only your hand-verified figures
"""
import argparse
import math
import os
import re
from collections import defaultdict

import numpy as np

from src.common import paths
from src.step3_extraction.series import to_value


def norm_text(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _pos(scale, v, lo, hi):
    if scale == "log":
        if v is None or v <= 0 or lo <= 0 or hi <= lo:
            return None
        return (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return None if hi == lo else (v - lo) / (hi - lo)


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if b else None


def match_panels(gt_panels, pred_panels):
    """Pair ground-truth and predicted panels by plot-box centre (falls back to order)."""
    pairs, used = [], set()
    full = [(i, p) for i, p in enumerate(pred_panels) if p.get("x") or p.get("y")]
    for gi, g in enumerate(gt_panels):
        gc = _centre(g.get("plot_box"))
        best, bd = None, None
        for pi, p in full:
            if pi in used:
                continue
            pc = _centre(p.get("plot_box"))
            d = math.dist(gc, pc) if gc and pc else abs(gi - pi) * 1e6
            if bd is None or d < bd:
                best, bd = pi, d
        gb = g.get("plot_box")
        if best is not None and gc and bd is not None and gb and bd > 0.25 * max(gb[2] - gb[0], gb[3] - gb[1]):
            best = None                    # nearest predicted panel is somewhere else: not a match
        if best is not None:
            used.add(best)
            pairs.append((gi, best))
    return pairs


class Acc:
    def __init__(self):
        self.lists = defaultdict(list)
        self.hits = defaultdict(lambda: [0, 0])
        self.figs = 0

    def hit(self, k, ok):
        self.hits[k][0] += bool(ok)
        self.hits[k][1] += 1


def score_v2(gt, pred, acc):
    pairs = match_panels(gt["panels"], pred.get("panels", []))
    acc.hit("panel matched", len(pairs) == len([p for p in gt["panels"] if p.get("x") or p.get("y")]))
    for gi, pi in pairs:
        g, p = gt["panels"][gi], pred["panels"][pi]
        spans = {}
        for ax in ("x", "y"):
            ga, pa = g.get(ax), p.get(ax)
            if not ga or not ga.get("points"):
                continue
            vals = [pt["value"] for pt in ga["points"]]
            lo, hi = min(vals), max(vals)
            spans[ax] = (ga["scale"], lo, hi)
            if not pa or "calibration" not in pa:
                acc.hit("axis found", False)
                continue
            acc.hit("axis found", True)
            acc.hit("scale correct", pa["scale"] == ga["scale"])
            for pt in ga["points"]:
                a = _pos(ga["scale"], to_value(pa, pt["pixel"]), lo, hi)
                b = _pos(ga["scale"], pt["value"], lo, hi)
                if a is not None and b is not None:
                    acc.lists["calibration error %"].append(min(abs(a - b) * 100, 100.0))
            gt_ticks = set(round(v, 9) for v in (ga.get("tick_values") or vals))
            pr_ticks = set(round(t["value"], 9) for t in pa["tick_labels"] if t.get("kept", True))
            acc.hits["tick recall"][0] += len(gt_ticks & pr_ticks)
            acc.hits["tick recall"][1] += len(gt_ticks)
            acc.hits["tick precision"][0] += len(gt_ticks & pr_ticks)
            acc.hits["tick precision"][1] += len(pr_ticks)
            if ga.get("label"):
                acc.hit("axis label", norm_text(ga["label"]) in (norm_text(pa.get("label_name")), norm_text(pa.get("label"))))
            if ga.get("unit"):
                acc.hit("axis unit", norm_text(ga["unit"]) == norm_text(pa.get("unit")))

        gs = [s for s in gt.get("series", []) if s["panel"] == gi + 1]
        ps = [s for s in pred.get("series", []) if s["panel"] == pi + 1 and s.get("kind") != "area"]
        if gs and ps and "x" in spans and "y" in spans:
            def normed(ss):
                pts = []
                for s in ss:
                    seq = s["points"] if "points" in s else [q for path in s["paths"] for q in path]
                    for x, y in seq:
                        nx, ny = _pos(spans["x"][0], x, *spans["x"][1:]), _pos(spans["y"][0], y, *spans["y"][1:])
                        if nx is not None and ny is not None:
                            pts.append((nx, ny))
                return np.array(pts)
            T, P = normed(gs), normed(ps)
            if len(T) and len(P):
                P = P[:: max(1, len(P) // 3000)]
                T = T[:: max(1, len(T) // 3000)]
                d = np.sqrt(((P[:, None, :] - T[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
                acc.lists["trace error %"] += list(np.minimum(d * 100, 100.0))


def report(acc, title):
    print(f"\n{title}   (figures: {acc.figs})")
    for k, v in acc.lists.items():
        a = np.array(v)
        print(f"  {k:24} median {np.median(a):.3f}   p95 {np.percentile(a, 95):.3f}   within 1%: {100 * (a <= 1).mean():.1f}%   (n={len(a)})")
    for k, (h, n) in acc.hits.items():
        print(f"  {k:24} {h}/{n} ({100 * h / n:.0f}%)" if n else f"  {k:24} n/a")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", choices=["step3", "step2"], default="step3")
    parser.add_argument("--source", choices=["human", "vector", "all"], default="all")
    args = parser.parse_args()

    groups = defaultdict(Acc)
    legacy = []
    skipped = 0
    for pid in sorted(os.listdir(paths.GROUND_TRUTH)) if os.path.isdir(paths.GROUND_TRUTH) else []:
        for f in sorted(os.listdir(os.path.join(paths.GROUND_TRUTH, pid))):
            if not f.endswith(".json"):
                continue
            gt = paths.load_json(os.path.join(paths.GROUND_TRUTH, pid, f))
            if not gt.get("_verified"):
                skipped += 1
                continue
            if gt.get("schema") != 2:
                legacy.append((pid, f, gt))
                continue
            if args.source != "all" and gt.get("source") != args.source:
                continue
            pred = None
            if args.pred == "step3":
                pred = paths.load_json(os.path.join(paths.step3_dir(pid), f))
            if pred is None:
                pred = paths.load_json(os.path.join(paths.step2_dir(pid), f))
            if pred is None:
                continue
            tier = pred.get("tier", "step2")
            # scoring Tier A against the vector ground truth it produced is circular: skip
            if gt.get("source") == "vector" and tier.startswith(("A", "B")):
                continue
            acc = groups[(gt.get("source"), tier)]
            acc.figs += 1
            score_v2(gt, pred, acc)

    print(f"Unverified ground-truth files skipped: {skipped}")
    if not groups and not legacy:
        print("Nothing to score yet: label figures with annotate.py (see docs/ground_truth_guide.md).")
    for (src, tier), acc in sorted(groups.items()):
        report(acc, f"ground truth: {src}   predictions: {tier}")
    if legacy:
        from src.evaluation.score_step2 import Counter, score_figure
        print(f"\nLegacy v1 labels: {len(legacy)} (scored with score_step2 rules)")
        acc = {k: Counter() for k in ("panel_count", "title", "axis_label", "unit", "scale", "step",
                                      "legend_present", "tick_tp", "tick_prec", "spurious_text")}
        acc.update(legend_tp=0, legend_gt=0, legend_pred=0)
        for pid, f, gt in legacy:
            pred = paths.load_json(os.path.join(paths.step2_dir(pid), f))
            if pred:
                score_figure(pred, gt, acc)
        for k in ("panel_count", "title", "axis_label", "unit", "scale", "step", "legend_present"):
            print(f"  {k:24} {acc[k].show()}")
    print("\nNote: vector ground truth is only used to score the raster pipeline (Tier C / Step 2);"
          " Tier A is never scored against its own output.")


if __name__ == "__main__":
    main()
