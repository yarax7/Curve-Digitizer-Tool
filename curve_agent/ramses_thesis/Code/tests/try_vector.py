"""Manual check: run Tier A on a few corpus figures and print a summary.

python -m tests.try_vector 1305.2876/fig_p5_1 0709.0266/fig_p6_1 ...
"""
import os
import sys

from src.common import paths
from src.step3_extraction.vector import extract_vector

SCALE = 72.0 / 200.0


def run(fig):
    pid, stem = fig.split("/")
    recs = {r["file"]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"))}
    r = recs[stem + ".png"]
    clip = [v * SCALE for v in r["box_px"]]
    res, img = extract_vector(paths.pdf_path(pid), r["page"], clip, name=fig)
    print(f"\n=== {fig}")
    if res is None:
        print("   not vector")
        return
    for i, p in enumerate(res["panels"], 1):
        for ax in "xy":
            a = p[ax]
            if a:
                anch = sum(t.get("anchor") == "tick_mark" for t in a["tick_labels"])
                print(f"   panel {i} {ax}: {a['scale']:6} r2={a['calibration']['r2']} step={a['step']} "
                      f"ticks={[t['text'] for t in a['tick_labels'] if t['kept']]} anchored={anch} "
                      f"label={a['label']!r}")
    for s in res["series"][:12]:
        xs = [x for p in s["paths"] for x, _ in p]
        ys = [y for p in s["paths"] for _, y in p]
        print(f"   {s['id']:7} {s['kind']:7} name={s['name']!r:20} n={s['n_points']:5} color={s['style']['color']} "
              f"x[{min(xs):.4g},{max(xs):.4g}] y[{min(ys):.4g},{max(ys):.4g}]")
    if len(res["series"]) > 12:
        print(f"   ... {len(res['series'])} series")
    print("   legend:", [e["text"] for e in res["legend"]["entries"]])
    from src.step3_extraction.verify import overlay, verify
    v = verify(res, img)
    print("   verification: min_support", v["min_support"], "needs_review", v["needs_review"])
    print("   warnings:", res["warnings"])
    out = os.path.join(os.environ.get("TEMP", "."), f"tierA_{pid}_{stem}.png")
    overlay(res, img).save(out)
    print("   overlay:", out)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        run(f)
