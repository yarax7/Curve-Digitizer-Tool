"""Shared by all tiers: calibration round trips, plot areas, series output (JSON + CSV)."""
import csv
import math
import os

from src.step2_context.analysis import _axis_dict
from src.step2_context.ocr import TextItem

SCHEMA_VERSION = 2


def to_value(axis, px):
    """Figure pixel -> data value, using the axis calibration pixel = a * f(tick) + b.
    An axis multiplier ("1e22" printed by the axis) scales the printed tick values."""
    cal = axis["calibration"]
    f = (px - cal["b"]) / cal["a"]
    v = 10.0 ** f if axis["scale"] == "log" else f
    return v * axis.get("multiplier", 1.0)


def to_pixel(axis, value):
    cal = axis["calibration"]
    value = value / axis.get("multiplier", 1.0)
    if axis["scale"] == "log":
        if value <= 0:
            return None
        value = math.log10(value)
    return cal["a"] * value + cal["b"]


def sig(v, digits=6):
    return float(f"{v:.{digits}g}")


def recalibrate(axis_dict, axis, positions):
    """Rebuild an axis from new pixel positions for its ticks (e.g. tick marks instead of label centers).
    positions: one pixel value (or None to leave out) per entry of axis_dict['tick_labels']."""
    run = []
    for t, p in zip(axis_dict["tick_labels"], positions):
        if p is None:
            continue
        b = t["box"]
        if axis == "x":
            w = (b[2] - b[0]) / 2
            box = [p - w, b[1], p + w, b[3]]
        else:
            h = (b[3] - b[1]) / 2
            box = [b[0], p - h, b[2], p + h]
        run.append((TextItem(text=t["text"], box=box, conf=t.get("ocr_conf", 1.0)), t["value"]))
    if len(run) < 2:
        return None
    new = _axis_dict(run, axis)
    if new is None:
        return None
    for k in ("label", "label_name", "unit", "multiplier"):
        if k in axis_dict:
            new[k] = axis_dict.get(k)
    return new


def extended_plot_rect(panel, size, others=()):
    """Area where the panel's data can be: the tick-bounded box grown by about one tick step on each
    side (data often runs past the last labelled tick to the frame), never over its own tick labels
    and never into a neighbouring panel (bounded by the other panels' tick labels)."""
    W, H = size
    x, y = panel["x"], panel["y"]
    xs = [t for t in x["tick_labels"] if t["kept"]]
    ys = [t for t in y["tick_labels"] if t["kept"]]
    xstep = abs(xs[-1]["px"] - xs[0]["px"]) / max(len(xs) - 1, 1)
    ystep = abs(ys[-1]["px"] - ys[0]["px"]) / max(len(ys) - 1, 1)
    left = max(max(t["box"][2] for t in ys) + 1, min(t["px"] for t in xs) - xstep)
    right = min(W, max(t["px"] for t in xs) + xstep)
    top = max(0, min(t["px"] for t in ys) - ystep)
    bottom = min(min(t["box"][1] for t in xs) - 1, max(t["px"] for t in ys) + ystep)

    for o in others:
        if o is panel:
            continue
        for ax in ("x", "y"):
            for t in (o[ax]["tick_labels"] if o.get(ax) else []):
                bx0, by0, bx1, by1 = t["box"]
                if by1 > top and by0 < bottom:                       # beside us
                    if bx0 >= max(t_["px"] for t_ in xs):
                        right = min(right, bx0 - 1)
                    if bx1 <= min(t_["px"] for t_ in xs):
                        left = max(left, bx1 + 1)
                if bx1 > left and bx0 < right:                       # above/below us
                    if by1 <= min(t_["px"] for t_ in ys):
                        top = max(top, by1 + 1)
                    if by0 >= max(t_["px"] for t_ in ys):
                        bottom = min(bottom, by0 - 1)
    return [left, top, right, bottom]


def secondary_axis_warnings(result):
    """A y-tick column to the right of a complete panel, not paired with any x axis, is a second y
    axis (e.g. phase next to impedance). Series drawn against it are converted with the left axis,
    so warn: this is not handled yet."""
    out = []
    panels = result.get("panels", [])
    for i, p in enumerate(panels, 1):
        if not (p.get("x") and p.get("y")):
            continue
        box = p.get("data_box") or p.get("plot_box")
        for q in panels:
            if q is p or q.get("x") or not q.get("y"):
                continue
            ys = [t for t in q["y"]["tick_labels"] if t["kept"]]
            if not ys:
                continue
            left = min(t["box"][0] for t in ys)
            cy = sum(t["px"] for t in ys) / len(ys)
            if box[2] - 5 <= left <= box[2] + 80 and box[1] - 20 <= cy <= box[3] + 20:
                lab = q["y"].get("label")
                out.append(f"panel {i}: second y axis on the right{f' ({lab})' if lab else ''}; "
                           f"series plotted against it are converted with the left axis (not handled)")
    return out


def write_outputs(out_dir, stem, result):
    """<stem>.json (full result) and <stem>.csv (series, path, x, y)."""
    from src.common import paths
    os.makedirs(out_dir, exist_ok=True)
    paths.save_json(os.path.join(out_dir, f"{stem}.json"), result)
    with open(os.path.join(out_dir, f"{stem}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["panel", "series", "kind", "path", "x", "y"])
        for s in result.get("series", []):
            name = s.get("name") or s["id"]
            for k, path in enumerate(s["paths"]):
                for x, y in path:
                    w.writerow([s["panel"], name, s["kind"], k, x, y])
