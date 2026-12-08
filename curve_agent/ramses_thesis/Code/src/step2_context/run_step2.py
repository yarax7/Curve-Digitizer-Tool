"""Step 2: read axes, units, tick spacing and legend from extracted figures.

Usage (from Code/):
    python -m src.step2_context.run_step2 --all                       # every curves figure in the corpus
    python -m src.step2_context.run_step2 --paper 2202.13945
    python -m src.step2_context.run_step2 --figure data/figures/2202.13945/curves/fig_p9_1.png

Writes data/step2_output/<paper>/<figure>.json plus <figure>_debug.png (boxes drawn over the figure).
"""
import argparse
import os

from PIL import Image

from src.common import paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append", help="paper id; repeatable")
    parser.add_argument("--all", action="store_true", help="every paper with extracted figures")
    parser.add_argument("--figure", help="a single figure PNG path")
    parser.add_argument("--classes", nargs="+", default=["curves"], help="figure classes to process (default: curves)")
    parser.add_argument("--force", action="store_true", help="redo figures that already have output")
    parser.add_argument("--only-needed", action="store_true",
                        help="skip figures Step 3 already read exactly from the vector layer (they need no OCR)")
    parser.add_argument("--reuse-ocr", action="store_true",
                        help="redo the analysis from the OCR text saved in existing outputs (fast: no image reading)")
    args = parser.parse_args()

    jobs = []  # (paper_id, figure_path)
    if args.figure:
        fig = os.path.abspath(args.figure)
        paper_id = os.path.basename(os.path.dirname(os.path.dirname(fig)))
        jobs.append((paper_id, fig))
    else:
        ids = paths.paper_ids() if args.all else (args.paper or [])
        if not ids:
            parser.error("give --all, --paper or --figure")
        for pid in ids:
            jobs += [(pid, p) for _, p in paths.find_figures(pid, classes=args.classes)]

    if not jobs:
        print("No figures to process. Run the Step 1 scripts first.")
        return

    # Heavy imports after argument parsing so --help is instant
    from src.step2_context.analysis import analyze_figure, draw_debug

    class LazyOcr:
        """Loads the OCR models only when something actually has to be read."""
        engine = None

        def read(self, *a, **k):
            if self.engine is None:
                from src.step2_context.ocr import OcrEngine
                self.engine = OcrEngine()
            return self.engine.read(*a, **k)

    ocr = LazyOcr()
    for paper_id, fig_path in jobs:
        stem = os.path.splitext(os.path.basename(fig_path))[0]
        out_dir = paths.step2_dir(paper_id)
        json_path = os.path.join(out_dir, f"{stem}.json")
        exists = os.path.exists(json_path)
        if exists and not (args.force or args.reuse_ocr):
            print(f"skip (done) {paper_id}/{stem}")
            continue
        if args.only_needed and not exists:
            s3 = paths.load_json(os.path.join(paths.step3_dir(paper_id), f"{stem}.json"))
            if s3 and s3.get("tier", "").startswith(("A", "B")):
                continue

        cache = None
        if exists and args.reuse_ocr:
            old = paths.load_json(json_path, default={})
            cache = old.get("_ocr") or ({"main": old["_all_text"]} if "_all_text" in old else None)

        img = Image.open(fig_path)
        result = analyze_figure(img, ocr, name=f"{paper_id}/{stem}", cache=cache)
        os.makedirs(out_dir, exist_ok=True)
        draw_debug(img, result).save(os.path.join(out_dir, f"{stem}_debug.png"))
        paths.save_json(json_path, result)

        n_pan = len(result["panels"])
        n_leg = len(result["legend"]["entries"])
        print(f"{paper_id}/{stem}: {n_pan} panel(s), legend entries: {n_leg}, "
              f"confidence {result['confidence']}, warnings: {len(result['warnings'])}")


if __name__ == "__main__":
    main()
