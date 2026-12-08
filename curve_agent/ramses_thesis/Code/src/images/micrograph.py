"""Micrograph prototype: the workflow of the 'tem-image-analyzer' skill (a5c-ai/babysitter), as code.

The skill is instructions only (no code). Its sizing workflow, implemented here:
  1. calibrate the pixel size from the scale bar   -> find the bar, read its label ("200 nm"), nm per pixel
  2. detect particles                                -> Otsu threshold, watershed for touching particles
  3. measure                                        -> equivalent circular diameter and max Feret diameter
  4. report                                         -> count, mean, standard deviation, histogram (nm)
The skill's crystallography part (SAED indexing, lattice fringes, zone axes) is out of scope.

Usage (from Code/):
    python -m src.images.micrograph --paper 1209.4546                 # every 'images' figure of a paper
    python -m src.images.micrograph --figure 1707.01920/fig_p16_1
Writes data/micro_output/<paper>/<figure>.json and <figure>_particles.png.
"""
import argparse
import os
import re

import numpy as np
from PIL import Image, ImageDraw

from src.common import paths

MICRO_OUT = os.path.join(paths.DATA, "micro_output")
LABEL = re.compile(r"(\d+(?:[.,]\d+)?)\s*(nm|µm|μm|um|mm|Å|A)\b", re.I)
TO_NM = {"nm": 1.0, "µm": 1e3, "μm": 1e3, "um": 1e3, "mm": 1e6, "å": 0.1, "a": 0.1}
_OCR = None


def gray(img):
    return np.asarray(img.convert("L"), dtype=np.float32)


def find_bars(g):
    """Candidate scale bars: solid, thin, horizontal rectangles (dark or bright), lower part of the image
    preferred. Returns [(x0, y0, x1, y1, polarity)] best first."""
    from scipy import ndimage as ndi
    H, W = g.shape
    out = []
    for pol, mask in (("bright", g > 215), ("dark", g < 45)):
        lab, n = ndi.label(mask)
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if not (0.04 * W <= w <= 0.6 * W and 2 <= h <= max(4, 0.04 * H) and w >= 6 * h):
                continue
            fill = (lab[sl] == i).mean()
            if fill < 0.85:
                continue
            # the bar must stand out from what is around it (a white bar on a white margin is not a bar)
            y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            ring = g[max(0, y0 - 3):min(H, y1 + 3), max(0, x0 - 3):min(W, x1 + 3)]
            if abs(float(ring.mean()) - float(g[sl].mean())) < 25:
                continue
            score = (y0 / H) + 0.3 * fill
            out.append((x0, y0, x1, y1, pol, score))
    out.sort(key=lambda b: -b[5])
    return [b[:5] for b in out]


def ocr_items(img):
    global _OCR
    if _OCR is None:
        from src.step2_context.ocr import OcrEngine
        _OCR = OcrEngine()
    return _OCR.read(img)


def text_items(pid, rec, img):
    """Text inside the figure: the PDF's own text layer first (exact), OCR for text inside the image."""
    import pymupdf
    items = []
    page = pymupdf.open(paths.pdf_path(pid))[rec["page"] - 1]
    s = 72.0 / rec.get("dpi", 200)
    bx = [v * s for v in rec["box_px"]]
    for w in page.get_text("words", clip=pymupdf.Rect(*bx)):
        items.append((w[4], [(w[0] - bx[0]) / s, (w[1] - bx[1]) / s, (w[2] - bx[0]) / s, (w[3] - bx[1]) / s]))
    joined = " ".join(t for t, _ in items)
    if not LABEL.search(joined):
        items = [(t.text, t.box) for t in ocr_items(img)]
    # join neighbouring words so "200" + "nm" become one label
    merged = []
    for t, b in sorted(items, key=lambda x: (round(x[1][1] / 10), x[1][0])):
        if merged and abs(merged[-1][1][1] - b[1]) < 0.6 * (b[3] - b[1] + 1) and 0 <= b[0] - merged[-1][1][2] < 2 * (b[3] - b[1] + 1):
            pt, pb = merged[-1]
            merged[-1] = (pt + " " + t, [pb[0], min(pb[1], b[1]), b[2], max(pb[3], b[3])])
        else:
            merged.append((t, list(b)))
    return merged


def read_scale(bar, texts):
    """The scale label nearest the bar: above, below, or inside it, horizontally overlapping."""
    x0, y0, x1, y1, _ = bar
    best = None
    for t, b in texts:
        m = LABEL.search(t)
        if not m:
            continue
        overlap = min(x1, b[2]) - max(x0, b[0])
        dy = max(0, b[1] - y1, y0 - b[3])
        if overlap < -0.5 * (x1 - x0) or dy > 6 * max(4, y1 - y0) + 20:
            continue
        d = dy + max(0, -overlap)
        if best is None or d < best[0]:
            v = float(m.group(1).replace(",", "."))
            best = (d, v * TO_NM[m.group(2).lower()], m.group(0))
    return (best[1], best[2]) if best else (None, None)


def segment(g, exclude):
    """Particles: Otsu threshold on the smoothed image (the minority phase is the particles),
    watershed on the distance transform to split touching ones. exclude: boxes to ignore (bar, labels)."""
    from scipy import ndimage as ndi
    from skimage import filters, measure, morphology, segmentation
    from skimage.feature import peak_local_max
    sm = filters.gaussian(g / 255.0, sigma=1.5)
    t = filters.threshold_otsu(sm)
    fg = sm < t
    if fg.mean() > 0.5:
        fg = ~fg
    for x0, y0, x1, y1 in exclude:
        fg[max(0, int(y0) - 4):int(y1) + 4, max(0, int(x0) - 4):int(x1) + 4] = False
    fg = morphology.remove_small_objects(morphology.binary_opening(fg, morphology.disk(1)), 20)
    dist = ndi.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=5, labels=measure.label(fg), exclude_border=False)
    markers = np.zeros_like(dist, dtype=int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = segmentation.watershed(-dist, markers, mask=fg)
    lab = segmentation.clear_border(lab)
    return lab, measure.regionprops(lab)


def analyze(pid, rec, img=None):
    stem = os.path.splitext(rec["file"])[0]
    if img is None:
        img = Image.open([q for c, q in paths.find_figures(pid) if os.path.basename(q) == rec["file"]][0]).convert("RGB")
    g = gray(img)
    bars = find_bars(g)
    texts = text_items(pid, rec, img)
    res = {"paper": pid, "figure": stem, "scale_bar": None, "nm_per_px": None, "particles": None, "warnings": []}
    bar = None
    for b in bars[:5]:
        value, text = read_scale(b, texts)
        if value:
            bar = b
            res["scale_bar"] = {"box": [int(v) for v in b[:4]], "length_px": int(b[2] - b[0]), "label": text, "length_nm": value}
            res["nm_per_px"] = value / (b[2] - b[0])
            break
    if bar is None:
        res["warnings"].append("no scale bar with a readable length: sizes stay in pixels" if bars else "no scale bar found")
    exclude = ([bar[:4]] if bar else []) + [b for t, b in texts]
    lab, props = segment(g, exclude)
    k = res["nm_per_px"] or 1.0
    unit = "nm" if res["nm_per_px"] else "px"
    ecd = np.array([p.equivalent_diameter_area * k for p in props]) if props else np.array([])
    feret = np.array([p.feret_diameter_max * k for p in props]) if props else np.array([])
    if len(ecd):
        hist, edges = np.histogram(ecd, bins=min(15, max(5, len(ecd) // 10)))
        res["particles"] = {"count": int(len(ecd)), "unit": unit,
                            "ecd_mean": float(ecd.mean()), "ecd_sd": float(ecd.std(ddof=1)) if len(ecd) > 1 else 0.0,
                            "ecd_median": float(np.median(ecd)), "feret_mean": float(feret.mean()),
                            "histogram": {"edges": [float(e) for e in edges], "counts": [int(c) for c in hist]}}
        if len(ecd) < 200:
            res["warnings"].append(f"only {len(ecd)} particles: the skill asks for at least 200 for size statistics")
    else:
        res["warnings"].append("no particles segmented")
    if len(bars) > 1 and bar is not None:
        res["warnings"].append(f"{len(bars)} bar candidates: multi-panel figure, one scale used for all panels")
    out = os.path.join(MICRO_OUT, pid)
    os.makedirs(out, exist_ok=True)
    paths.save_json(os.path.join(out, stem + ".json"), res)
    overlay(img, lab, bar, res).save(os.path.join(out, stem + "_particles.png"))
    return res


def overlay(img, lab, bar, res):
    from skimage.segmentation import find_boundaries
    o = np.asarray(img.convert("RGB")).copy()
    o[find_boundaries(lab)] = [40, 120, 230]
    im = Image.fromarray(o)
    d = ImageDraw.Draw(im)
    if bar:
        d.rectangle(bar[:4], outline=(220, 30, 30), width=3)
    p = res["particles"]
    msg = (f"scale {res['scale_bar']['label']} = {res['scale_bar']['length_px']} px" if res["scale_bar"] else "no scale") + \
          (f" | {p['count']} particles, ECD {p['ecd_mean']:.3g} ± {p['ecd_sd']:.2g} {p['unit']}" if p else "")
    d.rectangle([0, 0, min(im.width, 9 * len(msg)), 18], fill=(255, 255, 255))
    d.text((3, 3), msg, fill=(200, 20, 20))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", action="append")
    ap.add_argument("--figure")
    a = ap.parse_args()
    jobs = []
    if a.figure:
        pid, stem = a.figure.split("/")
        jobs = [(pid, r) for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), []) if r["file"] == stem + ".png"]
    for pid in a.paper or []:
        jobs += [(pid, r) for r in paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), []) if r.get("class") == "images"]
    for pid, rec in jobs:
        r = analyze(pid, rec)
        p = r["particles"]
        scale = r["scale_bar"]["label"] if r["scale_bar"] else "-"
        sizes = f"{p['count']} particles, ECD {p['ecd_mean']:.3g} {p['unit']}" if p else "0 particles"
        warn = "; " + "; ".join(r["warnings"]) if r["warnings"] else ""
        print(f"{pid}/{r['figure']}: scale {scale}; {sizes}{warn}")


if __name__ == "__main__":
    main()
