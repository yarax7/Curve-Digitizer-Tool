"""Plan check: Tier A on a LaTeX-source figure file vs the same figure inside the paper PDF.

Both should give the same data. Reports, per figure, the distance from each source-file point to
the nearest page-PDF point, as % of axis span.

python -m tests.check_source_vs_page
"""
import math
import os

import numpy as np

from src.common import paths
from src.step3_extraction.source_figures import source_file
from src.step3_extraction.vector import extract_vector

PT_PER_PX = 72.0 / 200.0


def norm_points(res):
    out = []
    for s in res["series"]:
        p = res["panels"][s["panel"] - 1]
        xs = [t["value"] for t in p["x"]["tick_labels"] if t["kept"]]
        ys = [t["value"] for t in p["y"]["tick_labels"] if t["kept"]]

        def n(v, lo, hi, scale):
            if scale == "log":
                return None if v <= 0 else (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
            return (v - lo) / (hi - lo)
        for path in s["paths"]:
            for x, y in path:
                a = n(x, min(xs), max(xs), p["x"]["scale"])
                b = n(y, min(ys), max(ys), p["y"]["scale"])
                if a is not None and b is not None:
                    out.append((s["panel"], a, b))
    return out


def main():
    checked = 0
    for pid in paths.paper_ids():
        recs = paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])
        for r in recs:
            if r.get("class") != "curves":
                continue
            path, kind, why = source_file(pid, r["file"][:-4], r)
            if kind != "vector":
                continue
            page_res, _ = extract_vector(paths.pdf_path(pid), r["page"], [v * PT_PER_PX for v in r["box_px"]])
            src_res, _ = extract_vector(path, 1, None)
            if not (page_res and src_res and page_res["series"] and src_res["series"]):
                continue
            # compare only single-panel figures: panel numbering can differ between the two
            if len(page_res["panels"]) != 1 or len(src_res["panels"]) != 1:
                continue
            A = np.array([(a, b) for _, a, b in norm_points(page_res)])
            B = np.array([(a, b) for _, a, b in norm_points(src_res)])
            if len(A) == 0 or len(B) == 0:
                continue
            B = B[:: max(1, len(B) // 2000)]
            A = A[:: max(1, len(A) // 4000)]
            d = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)).min(axis=1) * 100
            print(f"{pid}/{r['file'][:-4]:14} vs {os.path.basename(path):40} median {np.median(d):.4f}%  "
                  f"p95 {np.percentile(d, 95):.4f}%  within 0.1%: {100 * (d <= 0.1).mean():.1f}%")
            checked += 1
    print(f"\n{checked} single-panel figures compared")


if __name__ == "__main__":
    main()
