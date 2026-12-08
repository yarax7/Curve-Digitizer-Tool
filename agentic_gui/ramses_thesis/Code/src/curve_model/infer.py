"""Tier C_model: curves from a raster figure with the trained network.

    image -> network -> curve-pixel probability + per-pixel embedding
          -> pixels inside each panel's data box, grouped into curves by embedding
          -> each curve traced like the rule-based tier (column runs) or, for marker series,
             one point per marker -> series in data units with the Step 2 axis calibration

Axes, ticks and calibration still come from Step 2 (OCR); only "which pixels are which curve" is
learned. The deployed weights are models/curvenet.pt (override with the CURVE_MODEL variable).
"""
import os

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from src.common import paths
from src.curve_model.net import CurveNet, normalize
from src.step2_context.legend import _background
from src.step3_extraction.raster import COLOR_TOL, MIN_SATURATION, raster_frame, trace
from src.step3_extraction.series import SCHEMA_VERSION, extended_plot_rect, sig, to_value

MODELS = os.path.join(paths.ROOT, "models")
THRESHOLD = 0.5
MIN_CURVE_PX = 25
MAX_MARKER_PX = 26
MODE = "hybrid"          # "hybrid": colour tracing inside the model's curve mask where colours exist
_MODEL = {}


def model_path(name=None):
    name = name or os.environ.get("CURVE_MODEL") or "curvenet"
    return name if name.endswith(".pt") and os.path.exists(name) else os.path.join(MODELS, f"{name}.pt")


def available(name=None):
    return os.path.exists(model_path(name))


def load(name=None):
    p = model_path(name)
    if p not in _MODEL:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = CurveNet()
        m.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
        _MODEL[p] = m.to(dev).eval()
    return _MODEL[p]


@torch.no_grad()
def predict(img, name=None):
    """(probability H x W, embedding E x H x W) as numpy arrays."""
    model = load(name)
    dev = next(model.parameters()).device
    a = np.asarray(img.convert("RGB"))
    H, W, _ = a.shape
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw), (0, 0)), constant_values=255)
    logit, emb = model(normalize(a).to(dev))
    prob = torch.sigmoid(logit)[0, 0, :H, :W].cpu().numpy()
    return prob, emb[0, :, :H, :W].cpu().numpy()


def cluster(vecs, radius=1.5, min_px=MIN_CURVE_PX, seed=0):
    """Greedy mean-shift on embeddings: label per vector (-1 = noise)."""
    n = len(vecs)
    labels = np.full(n, -1)
    if n == 0:
        return labels
    v = torch.from_numpy(vecs).float()
    if torch.cuda.is_available():
        v = v.cuda()
    remaining = torch.ones(n, dtype=torch.bool, device=v.device)
    order = np.random.default_rng(seed).permutation(n)
    centres, k = [], 0
    for i in order:
        if not remaining[i]:
            continue
        c = v[i]
        for _ in range(6):
            members = remaining & ((v - c).norm(dim=1) < radius)
            if members.sum() == 0:
                break
            c = v[members].mean(0)
        members = remaining & ((v - c).norm(dim=1) < radius)
        remaining &= ~members
        if int(members.sum()) >= min_px:
            centres.append(c)
        if int(remaining.sum()) < min_px:
            break
    if not centres:
        return labels
    C = torch.stack(centres)
    d = torch.cdist(v, C)
    best, idx = d.min(1)
    lab = torch.where(best < 1.5 * radius, idx, torch.full_like(idx, -1))
    return lab.cpu().numpy()


def _marker_points(mask):
    """Marker series: many small blobs -> one point per blob (centroid); None if it looks like a line."""
    lab, n = ndimage.label(mask)
    if n < 4:
        return None
    areas = ndimage.sum(mask, lab, range(1, n + 1))
    if np.median(areas) > 400 or areas.max() > 2500:
        return None
    # markers are small and compact (at 200 DPI a 4-8 pt marker is 10-24 px); pieces of a line are
    # longer, and a dashed line's blobs are elongated
    sl = ndimage.find_objects(lab)
    sides = np.array([(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in sl])
    big = sides.max(axis=1)
    elong = big / np.maximum(1, sides.min(axis=1))
    if (big <= MAX_MARKER_PX).mean() < 0.8 or np.median(elong) > 2.2:
        return None
    cy, cx = np.array(ndimage.center_of_mass(mask, lab, range(1, n + 1))).T
    keep = areas >= 4
    return sorted(zip(cx[keep], cy[keep]))


def _not_data_mask(shape, step2, legend_entries):
    """Text and the legend block are never data (as in the rule tier): their pixels are ignored."""
    from src.step3_extraction.raster import _text_mask
    boxes = [t["box"] for t in step2.get("_ocr", {}).get("main", [])] + [e["box"] for e in legend_entries]
    m = _text_mask(shape, boxes)
    if legend_entries:
        lb = [min(e["box"][0] for e in legend_entries), min(e["box"][1] for e in legend_entries),
              max(e["box"][2] for e in legend_entries), max(e["box"][3] for e in legend_entries)]
        for e in legend_entries:
            if e.get("swatch"):
                sb = e["swatch"]["bbox"]
                lb = [min(lb[0], sb[0]), min(lb[1], sb[1]), max(lb[2], sb[2]), max(lb[3], sb[3])]
        m |= _text_mask(shape, [lb], pad=12)
    return m


def _merge_pieces(groups, colours, diag):
    """Join pieces of one curve: similar colour, little overlap along x, and one piece starts near
    where the other ends (dashed lines and gaps split a curve into several groups)."""
    def ends(g):
        ys, xs = g
        i0, i1 = np.argmin(xs), np.argmax(xs)
        return (xs[i0], ys[i0]), (xs[i1], ys[i1])
    changed = True
    while changed and len(groups) > 1:
        changed = False
        order = sorted(range(len(groups)), key=lambda i: groups[i][1].min())
        for ai in order:
            for bi in order:
                if ai == bi:
                    continue
                A, B = groups[ai], groups[bi]
                if np.abs(colours[ai] - colours[bi]).max() > 45:
                    continue
                a_lo, a_hi = A[1].min(), A[1].max()
                b_lo, b_hi = B[1].min(), B[1].max()
                overlap = max(0, min(a_hi, b_hi) - max(a_lo, b_lo))
                if overlap > 0.1 * min(a_hi - a_lo + 1, b_hi - b_lo + 1) or b_lo < a_lo:
                    continue
                (_, _), (ax1, ay1) = ends(A)
                (bx0, by0), _ = ends(B)
                if np.hypot(bx0 - ax1, by0 - ay1) <= 0.04 * diag:
                    n_a, n_b = len(A[0]), len(B[0])
                    groups[ai] = (np.concatenate([A[0], B[0]]), np.concatenate([A[1], B[1]]))
                    colours[ai] = (colours[ai] * n_a + colours[bi] * n_b) / (n_a + n_b)
                    del groups[bi], colours[bi]
                    changed = True
                    break
            if changed:
                break
    return groups, colours


def extract_series_hybrid(img, step2, legend_entries, name=None):
    """Colour panels: colour tracing restricted to the model's curve pixels (gridlines, text, legend
    and frame are already gone). Panels where colour finds nothing (black and white, one colour):
    the model's own curve separation."""
    from src.step3_extraction.raster import extract_series_raster
    prob, emb = predict(img, name)
    allowed = ndimage.binary_dilation(prob > THRESHOLD, np.ones((5, 5), bool))
    panels = [dict(p) for p in step2["panels"]]
    col, w1 = extract_series_raster(img, {**step2, "panels": panels}, legend_entries, allowed=allowed)
    col = [s for s in col if s["style"].get("traced_by") == "colour"]
    for s in col:
        s["style"]["traced_by"] = "model+colour"
    done = {s["panel"] for s in col}
    mod, w2 = extract_series_model(img, step2, legend_entries, name, pred=(prob, emb))
    out = col + [s for s in mod if s["panel"] not in done]
    for p, q in zip(step2["panels"], panels):
        if q.get("data_box"):
            p["data_box"] = q["data_box"]
    return out, ([] if out else ["curve model found no curves"])


def extract_series_model(img, step2, legend_entries, name=None, pred=None):
    arr = np.asarray(img.convert("RGB"))
    H, W, _ = arr.shape
    bg = _background(arr)
    prob, emb = pred if pred is not None else predict(img, name)
    prob = np.where(_not_data_mask((H, W), step2, legend_entries), 0.0, prob)
    full = [p for p in step2["panels"] if p.get("x") and p.get("y")]
    series, warnings = [], []
    swatches = [(np.array(e["swatch"]["color"]), e["text"]) for e in legend_entries
                if e.get("swatch") and e["swatch"].get("color") and
                max(e["swatch"]["color"]) - min(e["swatch"]["color"]) >= MIN_SATURATION]
    for pi, panel in enumerate(step2["panels"]):
        if not (panel.get("x") and panel.get("y")):
            continue
        F = raster_frame(arr, extended_plot_rect(panel, (W, H), full), bg)
        panel["data_box"] = [round(v, 1) for v in F]
        x0, y0, x1, y1 = [int(v) for v in F]
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        m = prob[y0:y1 + 1, x0:x1 + 1] > THRESHOLD
        ys, xs = np.nonzero(m)
        if len(ys) < MIN_CURVE_PX:
            continue
        lab = cluster(emb[:, y0:y1 + 1, x0:x1 + 1][:, ys, xs].T)
        sub = arr[y0:y1 + 1, x0:x1 + 1].astype(float)
        groups, colours = [], []
        for k in sorted(set(lab.tolist()) - {-1}):
            sel = lab == k
            groups.append((ys[sel], xs[sel]))
            colours.append(sub[ys[sel], xs[sel]].mean(axis=0))
        bw, bh = x1 - x0, y1 - y0
        groups, colours = _merge_pieces(groups, colours, np.hypot(bw, bh))
        for (gy, gx), colour in zip(groups, colours):
            # leftovers that are not curves: tiny pieces, and marks hugging the frame (ticks, frame lines)
            if gx.max() - gx.min() < 0.03 * bw and gy.max() - gy.min() < 0.03 * bh and len(gx) < 150:
                continue
            # tick marks along the frame are sparse; a curve lying on the axis covers it continuously
            edge = 8
            if ((gx < edge) | (gx > bw - edge) | (gy < edge) | (gy > bh - edge)).mean() > 0.8:
                cols_cov = len(np.unique(gx)) / (gx.max() - gx.min() + 1)
                rows_cov = len(np.unique(gy)) / (gy.max() - gy.min() + 1)
                if max(cols_cov, rows_cov) < 0.6:
                    continue
            inst = np.zeros_like(m)
            inst[gy, gx] = True
            pts = _marker_points(inst)
            if pts is not None:
                px_paths, kind = [[(x + x0, y + y0)] for x, y in pts], "markers"
            else:
                closed = ndimage.binary_closing(inst, np.ones((5, 5), bool)) | inst
                px_paths = [p for p in trace(closed, x0, y0) if len(p) >= 3]
                kind = "trace"
            if not px_paths:
                continue
            name_ = None
            if swatches and max(colour) - min(colour) >= MIN_SATURATION:
                d, t = min(((np.abs(colour - c).max(), t) for c, t in swatches), key=lambda z: z[0])
                if d <= COLOR_TOL:
                    name_ = t
            data = [[[sig(to_value(panel["x"], x)), sig(to_value(panel["y"], y))] for x, y in p] for p in px_paths]
            series.append({
                "id": "", "panel": pi + 1, "name": name_, "name_source": "legend_colour" if name_ else None,
                "kind": kind, "style": {"color": [int(v) for v in colour], "traced_by": "model"},
                "n_points": sum(len(p) for p in data), "paths": data,
                "px_paths": [[[round(float(x), 1), round(float(y), 1)] for x, y in p] for p in px_paths]})
    if not series:
        warnings.append("curve model found no curves")
    return series, warnings


def extract_model(pid, stem, rec=None, step2=None, img=None, name=None, mode=None):
    """Tier C_model entry point: (result, image, reason), same contract as raster.extract_raster.
    mode "hybrid" (default) or "model"; a name like "hybrid:curvenet_dev" sets both."""
    if name and ":" in name:
        mode, name = name.split(":", 1)
    mode = mode or MODE
    if not available(name):
        return None, None, f"no curve model at {model_path(name)}"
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
    result = {k: v for k, v in step2.items() if k != "_ocr"}
    result["panels"] = [dict(p) for p in step2["panels"]]
    result["warnings"] = list(step2.get("warnings", []))
    fn = extract_series_hybrid if mode == "hybrid" else extract_series_model
    series, warnings = fn(img, {**step2, "panels": result["panels"]}, step2.get("legend", {}).get("entries", []), name)
    for n, s in enumerate(series, 1):
        s["id"] = f"p{s['panel']}_s{n}"
    result["warnings"] += warnings
    result.update({"schema": SCHEMA_VERSION, "tier": "C_model", "series": series,
                   "model": os.path.basename(model_path(name)), "mode": mode,
                   "source": {"image": f"{pid}/{stem}.png (Step 1 crop, 200 DPI)"}})
    if not series:
        return None, img, "curve model found no curves"
    return result, img, "curve model"
