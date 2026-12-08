"""Score Step 2 predictions against hand-verified ground truth.

Usage (from Code/):
    python -m src.evaluation.score_step2
    python -m src.evaluation.score_step2 --pred-root data/step2_output_donut --name donut

Only ground-truth files with "_verified": true are scored. Panels are matched by order
(top-to-bottom, left-to-right), as both files list them.
"""
import argparse
import os
import re
import statistics

from src.common import paths


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def tick_pr(pred_vals, gt_vals):
    """Matched count between two lists of tick values (relative tolerance 1e-6)."""
    remaining = list(gt_vals)
    matched = 0
    for v in pred_vals:
        for g in remaining:
            if abs(v - g) <= 1e-6 * max(1.0, abs(g)):
                matched += 1
                remaining.remove(g)
                break
    return matched


def step_of(values):
    vals = sorted(values)
    d = [b - a for a, b in zip(vals, vals[1:])]
    return statistics.median(d) if d else None


class Counter:
    def __init__(self):
        self.n = 0
        self.hit = 0

    def add(self, ok):
        self.n += 1
        self.hit += bool(ok)

    def show(self):
        return f"{self.hit}/{self.n} ({100*self.hit/self.n:.0f}%)" if self.n else "n/a"


def score_figure(pred, gt, acc):
    gp, pp = gt["panels"], pred.get("panels", [])
    acc["panel_count"].add(len(gp) == len(pp))

    for i, g in enumerate(gp):
        p = pp[i] if i < len(pp) else {}
        if g.get("title"):
            acc["title"].add(norm(g["title"]) == norm(p.get("title")))
        elif p.get("title"):
            acc["spurious_text"].add(False)

        for ax in ("x", "y"):
            ga, pa = g.get(ax), p.get(ax)
            if not ga:
                continue
            pa = pa or {}
            if ga.get("label"):
                pred_name = pa.get("label_name") or pa.get("label")
                acc["axis_label"].add(norm(ga["label"]) == norm(pred_name))
            elif pa.get("label"):
                acc["spurious_text"].add(False)
            if ga.get("unit"):
                acc["unit"].add(norm(ga["unit"]) == norm(pa.get("unit")))
            acc["scale"].add(ga.get("scale", "linear") == pa.get("scale"))

            gvals = ga.get("tick_values", [])
            pvals = [t["value"] for t in pa.get("tick_labels", []) if t.get("kept", True)]
            m = tick_pr(pvals, gvals)
            acc["tick_tp"].hit += m
            acc["tick_tp"].n += len(gvals)          # recall denominator
            acc["tick_prec"].hit += m
            acc["tick_prec"].n += len(pvals)        # precision denominator

            if ga.get("scale", "linear") == "linear" and len(gvals) > 1:
                gs, ps = step_of(gvals), pa.get("step")
                acc["step"].add(ps is not None and gs and abs(ps - gs) <= 0.01 * abs(gs))

    gl = [norm(t) for t in gt.get("legend", {}).get("entries", [])]
    pl = [norm(e["text"]) for e in pred.get("legend", {}).get("entries", [])]
    acc["legend_present"].add(bool(gl) == bool(pl))
    tp = len(set(gl) & set(pl))
    acc["legend_tp"] += tp
    acc["legend_gt"] += len(gl)
    acc["legend_pred"] += len(pl)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred-root", default=paths.STEP2_OUT, help="folder with <paper>/<figure>.json predictions")
    parser.add_argument("--name", default="ocr+geometry", help="label for this method in the report")
    args = parser.parse_args()

    acc = {k: Counter() for k in ("panel_count", "title", "axis_label", "unit", "scale", "step",
                                  "legend_present", "tick_tp", "tick_prec", "spurious_text")}
    acc.update(legend_tp=0, legend_gt=0, legend_pred=0)
    scored, skipped_unverified, missing_pred = 0, 0, 0

    for pid in sorted(os.listdir(paths.GROUND_TRUTH)) if os.path.isdir(paths.GROUND_TRUTH) else []:
        for f in sorted(os.listdir(os.path.join(paths.GROUND_TRUTH, pid))):
            if not f.endswith(".json"):
                continue
            gt = paths.load_json(os.path.join(paths.GROUND_TRUTH, pid, f))
            if not gt.get("_verified"):
                skipped_unverified += 1
                continue
            pred = paths.load_json(os.path.join(args.pred_root, pid, f))
            if pred is None:
                missing_pred += 1
                continue
            score_figure(pred, gt, acc)
            scored += 1

    print(f"Method: {args.name}")
    print(f"Figures scored: {scored}   (unverified skipped: {skipped_unverified}, no prediction: {missing_pred})")
    if not scored:
        print("Nothing to score yet. Create labels with make_label_templates, correct them, set _verified to true.")
        return

    recall = acc["tick_tp"].hit / acc["tick_tp"].n if acc["tick_tp"].n else 0
    prec = acc["tick_prec"].hit / acc["tick_prec"].n if acc["tick_prec"].n else 0
    lp = acc["legend_tp"] / acc["legend_pred"] if acc["legend_pred"] else 0
    lr = acc["legend_tp"] / acc["legend_gt"] if acc["legend_gt"] else 0
    lf = 2 * lp * lr / (lp + lr) if lp + lr else 0

    rows = [
        ("panel count correct", acc["panel_count"].show()),
        ("panel title exact (normalized)", acc["title"].show()),
        ("axis label exact (normalized)", acc["axis_label"].show()),
        ("axis unit exact (normalized)", acc["unit"].show()),
        ("axis scale (linear/log)", acc["scale"].show()),
        ("tick step within 1%", acc["step"].show()),
        ("tick value recall", f"{recall:.2f}"),
        ("tick value precision", f"{prec:.2f}"),
        ("legend present/absent", acc["legend_present"].show()),
        ("legend entries F1", f"{lf:.2f}   (P {lp:.2f}, R {lr:.2f})"),
        ("spurious text where GT has none", f"{acc['spurious_text'].n} case(s)"),
    ]
    width = max(len(r[0]) for r in rows)
    for name, val in rows:
        print(f"  {name.ljust(width)}  {val}")


if __name__ == "__main__":
    main()
