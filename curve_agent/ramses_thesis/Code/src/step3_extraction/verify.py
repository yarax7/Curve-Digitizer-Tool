"""Self-check for extracted series (Paper2Agent's "test verifier" idea, applied to figures).

support: share of each series' points that land on ink in the ORIGINAL figure image. A vector path
that is invisible (clipped, white, hidden) or a raster trace that wandered off the curve scores low.
The overlay PNG shows the calibration (red dots at the extreme ticks, thin lines at every tick the
fit predicts) and every extracted series over a faded copy of the figure, for a human to check.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.step2_context.legend import _background
from src.step3_extraction.series import to_pixel

INK_DIFF = 40
SUPPORT_OK = 0.8
PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (170, 110, 40), (0, 128, 128), (128, 0, 0)]


def _samples(path, step=3.0):
    if len(path) == 1:
        return [tuple(path[0])]
    out = []
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        n = max(1, int(math.dist((x0, y0), (x1, y1)) / step))
        out += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
    out.append(tuple(path[-1]))
    return out


def ink_mask(img, radius=2):
    arr = np.asarray(img.convert("RGB")).astype(int)
    ink = (np.abs(arr - _background(arr)).max(axis=2) > INK_DIFF)
    m = Image.fromarray((ink * 255).astype(np.uint8))
    return np.asarray(m.filter(ImageFilter.MaxFilter(2 * radius + 1))) > 0


def verify(result, img):
    line_mask = ink_mask(img, radius=2)
    marker_mask = ink_mask(img, radius=6)     # a hollow marker has no ink at its centre, only around it
    H, W = line_mask.shape
    per, low = {}, []
    for s in result.get("series", []):
        if s["kind"] == "area":
            continue                          # filled regions are pale by design; not an ink test
        mask = marker_mask if s["kind"] == "markers" else line_mask
        pts = [p for path in s["px_paths"] for p in _samples(path)]
        inside = [(x, y) for x, y in pts if 0 <= x < W and 0 <= y < H]
        hit = sum(1 for x, y in inside if mask[int(y), int(x)])
        score = hit / len(inside) if inside else 0.0
        per[s["id"]] = round(score, 3)
        if score < SUPPORT_OK:
            low.append(s["id"])
    # Raster traces are made FROM ink, so support is high by construction. What goes wrong there is
    # hopping between neighbouring curves: measure the share of steps that jump vertically.
    jumpy = {}
    for s in result.get("series", []):
        if s["kind"] != "trace":
            continue
        steps = jumps = 0
        for path in s["px_paths"]:
            for (xa, ya), (xb, yb) in zip(path, path[1:]):
                steps += 1
                if abs(yb - ya) > 10 and abs(xb - xa) <= 2:
                    jumps += 1
        rate = jumps / steps if steps else 0.0
        jumpy[s["id"]] = round(rate, 3)
        if rate > 0.05:
            low.append(s["id"])
    result["verification"] = {
        "method": "ink_support" + ("+trace_jumps" if jumpy else ""),
        "series_support": per,
        "trace_jump_rate": jumpy or None,
        "min_support": min(per.values()) if per else None,
        "needs_review": bool(low) or not per,
    }
    if low:
        result["warnings"].append(f"{len(low)} series poorly supported by the image ink or hopping between curves: "
                                  f"{', '.join(low)}")
    return result["verification"]


def overlay(result, img):
    base = Image.blend(img.convert("RGB"), Image.new("RGB", img.size, "white"), 0.55)
    d = ImageDraw.Draw(base)
    W, H = img.size
    for panel in result.get("panels", []):
        for ax in ("x", "y"):
            a = panel.get(ax)
            if not a:
                continue
            kept = [t for t in a["tick_labels"] if t["kept"]]
            if len(kept) < 2:
                continue
            # a thin line at every tick position the calibration predicts (checks the whole fit)
            for t in kept:
                p = to_pixel(a, t["value"])
                if p is None:
                    continue
                if ax == "x":
                    d.line([(p, 0), (p, H)], fill=(255, 150, 150), width=1)
                else:
                    d.line([(0, p), (W, p)], fill=(255, 150, 150), width=1)
            # red dots at the extreme ticks (the two reference points per axis)
            for t in (min(kept, key=lambda t: t["px"]), max(kept, key=lambda t: t["px"])):
                if ax == "x":
                    x, y = t["px"], t["box"][1] - 4
                else:
                    x, y = t["box"][2] + 4, t["px"]
                d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(220, 0, 0))
    for k, s in enumerate(result.get("series", [])):
        c = PALETTE[k % len(PALETTE)]
        for path in s["px_paths"]:
            if s["kind"] == "markers" or len(path) == 1:
                for x, y in path:
                    d.line([(x - 4, y - 4), (x + 4, y + 4)], fill=c, width=2)
                    d.line([(x - 4, y + 4), (x + 4, y - 4)], fill=c, width=2)
            else:
                d.line([tuple(p) for p in path], fill=c, width=2)
    return base
