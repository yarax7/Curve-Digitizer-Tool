"""Step 3: turn curve figures into data series, routing each figure to the most exact method.

Tiers, tried in order per figure:
  A   vector layer of the paper PDF        exact text + exact paths          (vector.py)
  B   LaTeX-source figure file             A on the isolated figure file, or better-resolution raster input
  M   trained curve model                  Step 2 axes + learned curve pixels (src/curve_model/infer.py)
  C   raster pipeline                      Step 2 axes + colour tracing       (raster.py)
  +   optional AI backend (--vlm claude)   raster figures only / baseline     (vlm.py)

Usage (from Code/):
    python -m src.step3_extraction.run_step3 --all
    python -m src.step3_extraction.run_step3 --paper 0709.0266
    python -m src.step3_extraction.run_step3 --figure 0709.0266/fig_p6_1
    python -m src.step3_extraction.run_step3 --all --tiers C          # force a tier (ablations)

Writes data/step3_output/<paper>/<figure>.json, .csv and _replot.png (overlay for checking).
"""
import argparse
import os

from src.common import paths

PT_PER_PX = 72.0 / 200.0      # Step 1 crops are 200 DPI renders of the page


def default_tiers():
    """A, B, then the trained curve model when its weights exist, then the colour rules."""
    from src.curve_model import infer
    return "ABMC" if infer.available() else "ABC"


def figure_jobs(args):
    jobs = []
    if args.figure:
        pid, stem = args.figure.replace("\\", "/").split("/")[-2:]
        jobs.append((pid, os.path.splitext(stem)[0]))
        return jobs
    ids = paths.paper_ids() if args.all else (args.paper or [])
    for pid in ids:
        recs = paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])
        jobs += [(pid, os.path.splitext(r["file"])[0]) for r in recs if r.get("class") in args.classes]
    return jobs


def run_figure(pid, stem, tiers, vlm=None):
    """Returns (result, image) from the first tier that produces series."""
    from src.step3_extraction import vector
    recs = {r["file"]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])}
    rec = recs.get(stem + ".png")
    tried = []

    if "A" in tiers and rec:
        clip = [v * PT_PER_PX for v in rec["box_px"]]
        res, img = vector.extract_vector(paths.pdf_path(pid), rec["page"], clip, name=f"{pid}/{stem}")
        if res is not None and res["series"]:
            return res, img, tried
        tried.append("A: " + ("not vector" if res is None else "vector, but no series found"))

    if "B" in tiers:
        from src.step3_extraction import source_figures
        res, img, why = source_figures.try_source(pid, stem, rec)
        if res is not None and res["series"]:
            return res, img, tried
        tried.append("B: " + why)

    if "M" in tiers:
        from src.curve_model import infer
        res, img, why = infer.extract_model(pid, stem, rec)
        if res is not None and res["series"]:
            return res, img, tried
        tried.append("M: " + why)

    if "C" in tiers:
        from src.step3_extraction import raster
        res, img, why = raster.extract_raster(pid, stem, rec, vlm=vlm)
        if res is not None:
            return res, img, tried
        tried.append("C: " + why)
    return None, None, tried


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--figure", help="<paper>/<figure>, e.g. 0709.0266/fig_p6_1")
    parser.add_argument("--classes", nargs="+", default=["curves"])
    parser.add_argument("--tiers", default=None,
                        help="tiers to try, in order (default ABMC with a curve model in models/, else ABC)")
    parser.add_argument("--vlm", choices=["claude"], help="optional AI backend for raster figures (off by default)")
    parser.add_argument("--out", default=paths.STEP3_OUT, help="output root (ablations write elsewhere)")
    args = parser.parse_args()

    jobs = figure_jobs(args)
    if not jobs:
        parser.error("no figures: give --all, --paper or --figure (and run Step 1 first)")

    from src.step3_extraction.series import write_outputs
    from src.step3_extraction.verify import overlay, verify

    counts = {}
    for pid, stem in jobs:
        try:
            res, img, tried = run_figure(pid, stem, (args.tiers or default_tiers()).upper(), vlm=args.vlm)
        except Exception as e:                      # one bad figure must not stop a corpus run
            print(f"{pid}/{stem}: ERROR {type(e).__name__}: {e}")
            counts["error"] = counts.get("error", 0) + 1
            continue
        if res is None:
            print(f"{pid}/{stem}: no tier succeeded ({'; '.join(tried)})")
            counts["none"] = counts.get("none", 0) + 1
            continue
        res["routing"] = tried
        from src.step3_extraction.series import secondary_axis_warnings
        res["warnings"] += secondary_axis_warnings(res)
        verify(res, img)
        out_dir = os.path.join(args.out, pid)
        write_outputs(out_dir, stem, res)
        overlay(res, img).save(os.path.join(out_dir, f"{stem}_replot.png"))
        counts[res["tier"]] = counts.get(res["tier"], 0) + 1
        v = res["verification"]
        print(f"{pid}/{stem}: tier {res['tier']}, {len(res['series'])} series, "
              f"named {sum(1 for s in res['series'] if s['name'])}, min support {v['min_support']}, "
              f"review {v['needs_review']}")
    print("\nSummary:", counts)


if __name__ == "__main__":
    main()
