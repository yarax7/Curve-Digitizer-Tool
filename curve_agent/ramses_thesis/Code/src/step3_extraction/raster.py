"""Tier C: data series from a raster figure (no vector layer available).

Axes and calibration come from Step 2 (OCR + geometry). Series are traced by colour inside the axes
frame: target colours are the legend swatch colours Step 2 found plus the dominant saturated colours
of the plot area; for each colour, every pixel column is scanned and the centre of each run of that
colour becomes a point. Gridlines, frame lines and text boxes are masked out first. Dark (black/gray)
curves are traced only when no coloured series exists, with lower confidence, because gridlines and
text share their colour.
"""
import os

import numpy as np
from PIL import Image

from src.common import paths
from src.step2_context.legend import _background
from src.step3_extraction.series import SCHEMA_VERSION, extended_plot_rect, sig, to_value

COLOR_TOL = 60          # RGB distance for "same colour"
MIN_SATURATION = 35     # max-min channel spread for a colour to count as coloured (pastels are ~50)
MIN_COLOR_SHARE = 0.002 # a dominant colour must cover this share of the plot area
GAP_PX = 4              # split a trace where consecutive columns are further apart


def _saturation(c):
    return int(max(c)) - int(min(c))


def raster_frame(arr, R, bg=None):
    """Axes frame from long straight lines of ink around the plot (like vector.find_frame, on
    pixels). Any colour counts, since many styles draw a gray frame."""
    x0, y0, x1, y1 = [int(round(v)) for v in R]
    H, W, _ = arr.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W - 1, x1), min(H - 1, y1)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return [x0, y0, x1, y1]
    bg = _background(arr) if bg is None else bg
    inkm = np.abs(arr[y0:y1 + 1, x0:x1 + 1].astype(int) - bg).max(axis=2) > 40
    rows = np.flatnonzero(inkm.mean(axis=1) > 0.6) + y0
    cols = np.flatnonzero(inkm.mean(axis=0) > 0.6) + x0
    frame = [x0, y0, x1, y1]
    mid_y, mid_x = (y0 + y1) / 2, (x0 + x1) / 2
    # the frame is the OUTERMOST long line on each side; the inner ones are gridlines
    # (a thick frame line spans several adjacent rows: step past all of them)
    if len(rows):
        top = rows[rows < mid_y]
        bottom = rows[rows > mid_y]
        if len(top):
            t = int(top.min())
            while t + 1 in set(top.tolist()):
                t += 1
            frame[1] = t + 2
        if len(bottom):
            b = int(bottom.max())
            while b - 1 in set(bottom.tolist()):
                b -= 1
            frame[3] = b - 2
    if len(cols):
        left = cols[cols < mid_x]
        right = cols[cols > mid_x]
        if len(left):
            l_ = int(left.min())
            while l_ + 1 in set(left.tolist()):
                l_ += 1
            frame[0] = l_ + 2
        if len(right):
            r_ = int(right.max())
            while r_ - 1 in set(right.tolist()):
                r_ -= 1
            frame[2] = r_ - 2
    return frame


def _text_mask(shape, boxes, pad=3):
    m = np.zeros(shape, dtype=bool)
    H, W = shape
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        m[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)] = True
    return m


def dominant_colours(pixels, k=8):
    """Saturated colours covering a meaningful share of the plot, coarsely quantised."""
    sat = pixels.max(axis=1).astype(int) - pixels.min(axis=1).astype(int)
    col = pixels[sat >= MIN_SATURATION]
    if len(col) == 0:
        return []
    q = (col // 32) * 32 + 16
    vals, counts = np.unique(q, axis=0, return_counts=True)
    order = np.argsort(-counts)
    out = []
    for i in order[:k * 3]:
        if counts[i] < MIN_COLOR_SHARE * len(pixels):
            break
        c = col[np.all(q == vals[i], axis=1)].mean(axis=0)
        if all(np.abs(c - o).max() > COLOR_TOL for o in out):
            out.append(c)
        if len(out) >= k:
            break
    return [np.round(c).astype(int) for c in out]


def trace(mask, x0, y0):
    """Column scan: centre of every run of mask pixels, grouped into paths along x."""
    H, W = mask.shape
    paths_, cur, last = [], [], None
    for x in range(W):
        col = np.flatnonzero(mask[:, x])
        if len(col) == 0:
            continue
        runs = np.split(col, np.flatnonzero(np.diff(col) > 1) + 1)
        centres = [float(r.mean()) for r in runs]
        # follow the run closest to the previous point; others start their own paths
        if last is not None and x - last[0] <= GAP_PX:
            c = min(centres, key=lambda v: abs(v - last[1]))
            if abs(c - last[1]) <= 6 * GAP_PX:
                cur.append((x + x0, c + y0))
                last = (x, c)
                continue
        if len(cur) >= 2:
            paths_.append(cur)
        c = centres[0] if last is None else min(centres, key=lambda v: abs(v - last[1]))
        cur, last = [(x + x0, c + y0)], (x, c)
    if len(cur) >= 2:
        paths_.append(cur)
    return paths_


def extract_series_raster(img, step2, legend_entries, tol_scale=1.0, allowed=None):
    """tol_scale < 1 traces with stricter colour matching (used when a checker sees curve-hopping).
    allowed: optional boolean image mask of pixels that may be curve pixels (from the curve model)."""
    arr = np.asarray(img.convert("RGB"))
    H, W, _ = arr.shape
    bg = _background(arr)
    size = (W, H)
    full = [p for p in step2["panels"] if p.get("x") and p.get("y")]
    text_boxes = [t["box"] for t in step2.get("_ocr", {}).get("main", [])] + [e["box"] for e in legend_entries]
    text_boxes += [e["swatch"]["bbox"] for e in legend_entries if e.get("swatch")]
    tmask = _text_mask((H, W), text_boxes)

    # the whole legend block is not data (its border and swatches would be traced otherwise)
    if legend_entries:
        lb = [min(e["box"][0] for e in legend_entries), min(e["box"][1] for e in legend_entries),
              max(e["box"][2] for e in legend_entries), max(e["box"][3] for e in legend_entries)]
        for e in legend_entries:
            if e.get("swatch"):
                sb = e["swatch"]["bbox"]
                lb = [min(lb[0], sb[0]), min(lb[1], sb[1]), max(lb[2], sb[2]), max(lb[3], sb[3])]
        tmask |= _text_mask((H, W), [lb], pad=12)

    series, warnings = [], []
    for pi, panel in enumerate(step2["panels"]):
        if not (panel.get("x") and panel.get("y")):
            continue
        R = extended_plot_rect(panel, size, full)
        F = raster_frame(arr, R, bg)
        panel["data_box"] = [round(v, 1) for v in F]
        x0, y0, x1, y1 = F
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        sub = arr[y0:y1 + 1, x0:x1 + 1].astype(int)
        free = ~tmask[y0:y1 + 1, x0:x1 + 1]
        if allowed is not None:
            free &= allowed[y0:y1 + 1, x0:x1 + 1]

        targets = [(np.array(e["swatch"]["color"]), e["text"]) for e in legend_entries
                   if e.get("swatch") and e["swatch"].get("color") and _saturation(e["swatch"]["color"]) >= MIN_SATURATION]
        for c in dominant_colours(sub[free].reshape(-1, 3)):
            if all(np.abs(c - t).max() > COLOR_TOL for t, _ in targets):
                targets.append((c, None))

        found = False
        for colour, name in targets:
            # colour tolerance shrinks when another target colour is close (shades of one palette),
            # so neighbouring curves are not merged into one trace
            others = [np.abs(colour - t).max() for t, _ in targets if t is not colour]
            tol = min(COLOR_TOL, max(12, 0.45 * min(others))) if others else COLOR_TOL
            tol = max(8, tol * tol_scale)
            m = (np.abs(sub - colour).max(axis=2) <= tol) & free
            # straight rows/columns full of this colour are gridlines or reference lines, not data
            m[m.mean(axis=1) > 0.5, :] = False
            m[:, m.mean(axis=0) > 0.5] = False
            if m.sum() < 20:
                continue
            ps = trace(m, x0, y0)
            if ps:
                s = _to_series(panel, pi, ps, name, [int(v) for v in colour], "colour")
                s["style"]["colour_tolerance"] = round(float(tol), 1)
                series.append(s)
                found = True

        if not found:
            dark = (sub.max(axis=2) < 110) & free
            # remove gridlines / frame remnants: rows and columns that are mostly dark
            dark[dark.mean(axis=1) > 0.5, :] = False
            dark[:, dark.mean(axis=0) > 0.5] = False
            ps = trace(dark, x0, y0)
            if ps:
                series.append(_to_series(panel, pi, ps, None, [0, 0, 0], "dark"))
                warnings.append(f"panel {pi + 1}: no coloured series; traced dark pixels (curves, markers and "
                                f"leftover text are not separated)")
    return series, warnings


def _to_series(panel, pi, px_paths, name, colour, how):
    data = [[[sig(to_value(panel["x"], x)), sig(to_value(panel["y"], y))] for x, y in p] for p in px_paths]
    return {
        "id": f"p{pi + 1}_c{abs(hash((pi, tuple(colour)))) % 10000}",
        "panel": pi + 1,
        "name": name,
        "name_source": "legend_colour" if name else None,
        "kind": "trace",
        "style": {"color": colour, "traced_by": how},
        "n_points": sum(len(p) for p in data),
        "paths": data,
        "px_paths": [[[round(x, 1), round(y, 1)] for x, y in p] for p in px_paths],
    }


def extract_raster(pid, stem, rec=None, vlm=None, step2=None, img=None, tol_scale=1.0):
    """Tier C entry point: (result, image, reason). Uses Step 2's output for the Step 1 crop."""
    if step2 is None:
        step2 = paths.load_json(os.path.join(paths.step2_dir(pid), f"{stem}.json"))
    if step2 is None:
        return None, None, "no Step 2 output (run run_step2 first)"
    if img is None:
        fig = next((p for _, p in paths.find_figures(pid) if os.path.basename(p) == stem + ".png"), None)
        if fig is None:
            return None, None, "figure image not found"
        img = Image.open(fig).convert("RGB")
    if not any(p.get("x") and p.get("y") for p in step2["panels"]):
        return None, None, "Step 2 found no panel with both axes"

    result = {k: v for k, v in step2.items() if k not in ("_ocr",)}
    result["panels"] = [dict(p) for p in step2["panels"]]
    result["warnings"] = list(step2.get("warnings", []))
    series, warnings = extract_series_raster(img, {**step2, "panels": result["panels"]},
                                             step2.get("legend", {}).get("entries", []), tol_scale=tol_scale)
    for n, s in enumerate(series, 1):
        s["id"] = f"p{s['panel']}_s{n}"
    result["warnings"] += warnings
    if vlm:
        from src.step3_extraction import vlm as vlm_mod
        result["vlm"] = vlm_mod.extract_with_vlm(img, backend=vlm)
    if not series:
        result["warnings"].append("no series traced")
    result.update({"schema": SCHEMA_VERSION, "tier": "C_raster", "series": series,
                   "source": {"image": f"{pid}/{stem}.png (Step 1 crop, 200 DPI)"}})
    return result, img, "raster tracing"
