"""Create ground-truth label files, pre-filled from Step 2 output, for you to correct by hand.

Usage (from Code/):
    python -m src.evaluation.make_label_templates --paper 2202.13945
    python -m src.evaluation.make_label_templates --all --limit 10

Each file lands in data/ground_truth/<paper>/<figure>.json with "_verified": false.
Edit the fields to match the figure (open the PNG next to it), then set "_verified": true.
Existing files are never overwritten unless --force is given, so your labeling is safe.
See docs/ground_truth_guide.md for the field-by-field guide.
"""
import argparse
import os

from src.common import paths


def template_from_prediction(pred):
    panels = []
    for p in pred.get("panels", []):
        panel = {"title": p.get("title")}
        for ax in ("x", "y"):
            a = p.get(ax)
            panel[ax] = None if not a else {
                "label": a.get("label_name") if a.get("unit") else a.get("label"),
                "unit": a.get("unit"),
                "scale": a.get("scale", "linear"),
                "tick_values": [t["value"] for t in a["tick_labels"] if t["kept"]],
            }
        panels.append(panel)
    entries = [e["text"] for e in pred.get("legend", {}).get("entries", [])]
    return {
        "_verified": False,
        "_instructions": "Correct every field against the figure image, then set _verified to true. "
                         "See docs/ground_truth_guide.md.",
        "figure": pred.get("figure"),
        "panels": panels,
        "legend": {"present": bool(entries), "entries": entries},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int, help="stop after this many new templates")
    parser.add_argument("--force", action="store_true", help="overwrite existing label files (destroys your edits)")
    args = parser.parse_args()

    ids = paths.paper_ids() if args.all else (args.paper or [])
    if not ids:
        parser.error("give --all or --paper")

    made = 0
    for pid in ids:
        pred_dir = paths.step2_dir(pid)
        if not os.path.isdir(pred_dir):
            continue
        for f in sorted(os.listdir(pred_dir)):
            if not f.endswith(".json"):
                continue
            out = os.path.join(paths.ground_truth_dir(pid), f)
            if os.path.exists(out) and not args.force:
                continue
            paths.save_json(out, template_from_prediction(paths.load_json(os.path.join(pred_dir, f))))
            print(f"created {os.path.relpath(out, paths.ROOT)}")
            made += 1
            if args.limit and made >= args.limit:
                print(f"\n{made} template(s) created. Label them, then run the scorer.")
                return
    print(f"\n{made} template(s) created. Label them, then run: python -m src.evaluation.score_step2")


if __name__ == "__main__":
    main()
