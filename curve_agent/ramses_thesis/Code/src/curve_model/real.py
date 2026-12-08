"""Training masks from real paper figures: the vector layer gives the exact curves for free.

For a figure Tier A read exactly from the PDF (the Step 1 crop is a 200 DPI render of the same
region), every series' pixel path is known. A pixel belongs to curve k when it is ink (differs from
the background), lies within the curve's stroke (line) or marker radius, and, for coloured curves,
has the curve's colour. Pixels claimed by two curves, and filled areas, are "ignore" (255).

Only figures whose Tier A result passed verification are used (needs_review false), and only papers
of the requested splits: the frozen test split is never used for training.

Usage (from Code/):
    python -m src.curve_model.real --splits dev new     # writes data/curve_train/real/
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

from src.common import paths
from src.evaluation.labels import split_of
from src.step2_context.legend import _background

OUT = os.path.join(paths.DATA, "curve_train", "real")
PT_PER_PX = 72.0 / 200.0
MARKER_R = 7          # px at 200 DPI: typical 4-6 pt markers
INK = 45              # RGB distance from the background that counts as ink
COLOUR_TOL = 90


def vector_figures(splits):
    """(paper, stem, tier A result, image path) for verified Tier A figures of the given splits."""
    for pid in paths.paper_ids():
        if split_of(pid) not in splits:
            continue
        d = paths.step3_dir(pid)
        if not os.path.isdir(d):
            continue
        recs = {r["file"][:-4]: r for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])}
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json"):
                continue
            res = paths.load_json(os.path.join(d, f))
            stem = f[:-5]
            rec = recs.get(stem)
            if res.get("tier") != "A_vector" or rec is None:
                continue
            if abs(res["source"]["clip_pt"][0] - rec["box_px"][0] * PT_PER_PX) > 0.5:
                continue                                   # not the same pixel frame as the crop
            img = os.path.join(paths.figures_dir(pid), rec.get("class", "curves"), stem + ".png")
            if os.path.exists(img):
                yield pid, stem, res, img


def instance_map(img, res):
    """Instance map (uint8) for one real figure, from its exact vector series."""
    arr = np.asarray(img.convert("RGB")).astype(int)
    H, W, _ = arr.shape
    bg = _background(arr.astype(np.uint8))
    ink = np.abs(arr - bg).max(axis=2) > INK
    inst = np.zeros((H, W), np.uint8)
    claimed = np.zeros((H, W), np.int16)
    k = 0
    for s in res["series"]:
        zone = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(zone)
        if s["kind"] == "area":
            for p in s["px_paths"]:
                if len(p) >= 3:
                    dr.polygon([tuple(q) for q in p], fill=1)
            inst[np.asarray(zone) > 0] = 255
            continue
        k += 1
        if k > 250:
            break
        width_px = (s.get("style", {}).get("width") or 0.5) / PT_PER_PX
        for p in s["px_paths"]:
            pts = [tuple(q) for q in p]
            if s["kind"] == "markers" or len(pts) == 1:
                for x, y in pts:
                    dr.ellipse([x - MARKER_R, y - MARKER_R, x + MARKER_R, y + MARKER_R], fill=1)
            else:
                dr.line(pts, fill=1, width=max(3, int(round(width_px)) + 2), joint="curve")
        z = np.asarray(zone) > 0
        m = z & ink
        col = s.get("style", {}).get("color")
        if col and (max(col) - min(col)) >= 35:            # coloured curve: also the colour must match
            m &= np.abs(arr - np.array(col)).max(axis=2) <= COLOUR_TOL
        claimed[m] += 1
        inst[m & (inst == 0)] = k
    inst[claimed > 1] = 255
    return inst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["dev", "new"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if "test" in a.splits:
        ap.error("the test split is frozen: it is never used for training")
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for pid, stem, res, path in vector_figures(set(a.splits)):
        if (res.get("verification") or {}).get("needs_review"):
            continue
        img = Image.open(path).convert("RGB")
        inst = instance_map(img, res)
        name = f"{split_of(pid)}__{pid}__{stem}"
        img.save(os.path.join(a.out, name + ".png"))
        Image.fromarray(inst).save(os.path.join(a.out, name + "_inst.png"))
        n += 1
    print(f"{n} real figures with masks in {a.out}")


if __name__ == "__main__":
    main()
