"""Confirm-or-fix calibration labelling for raster figures (the "red dots", stored as data).

The window shows the pipeline's proposed calibration on the figure: a red dot at the lowest and
highest tick of every axis, and a thin line at every tick position the fit predicts. If the lines
sit on the printed ticks, press Enter. If not, fix only what is wrong.

Keys
  Enter   accept this figure (proposal plus any points you added) and go to the next one
  x / y   the next click adds a reference point on the X / Y axis of the current panel;
          type its value in the box at the bottom and press Enter there
  l       toggle log scale for the axis of the current mode (x or y)
  u       undo the last point you added
  n / p   next / previous panel (multi-panel figures)
  s       skip this figure (nothing saved)
  q       quit (everything already accepted is saved)

Click the tick MARK (the little line on the axis), not the middle of the label. Two points per
axis are enough (lowest and highest are best); the origin is never required. Once you add 2+
points to an axis, your points replace the proposal for that axis.

Usage (from Code/):
    python -m src.evaluation.annotate --queue             # raster figures, least confident first
    python -m src.evaluation.annotate --queue --limit 15
    python -m src.evaluation.annotate data/figures/2202.13945/curves/fig_p9_1.png

Saves data/ground_truth/<paper>/<figure>.json (schema v2, source "human", _verified true) and
<figure>_calib.png (dots and predicted tick lines) next to it. Existing human labels are skipped
unless --redo is given.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

from src.common import paths

PT_PER_PX = 72.0 / 200.0


# ------------------------------------------------------------------ calibration maths (no GUI)

def fit_axis(points, scale):
    """Least-squares pixel = a * f(value) + b from reference points. Returns (a, b) or None."""
    pts = [(p["pixel"], p["value"]) for p in points if scale != "log" or p["value"] > 0]
    if len(pts) < 2:
        return None
    px = np.array([p for p, _ in pts], dtype=float)
    f = np.array([np.log10(v) if scale == "log" else v for _, v in pts], dtype=float)
    if np.ptp(f) == 0:
        return None
    a, b = np.polyfit(f, px, 1)
    return float(a), float(b)


def predicted_ticks(axis):
    """Pixel positions of the axis' tick values under its fitted calibration."""
    ab = fit_axis(axis["points"], axis["scale"])
    if ab is None:
        return []
    a, b = ab
    out = []
    for v in axis.get("tick_values") or [p["value"] for p in axis["points"]]:
        if axis["scale"] == "log" and v <= 0:
            continue
        out.append(a * (np.log10(v) if axis["scale"] == "log" else v) + b)
    return out


def proposal_from_step2(step2):
    """Schema-v2 panels proposed by Step 2 (points = kept tick anchors)."""
    panels = []
    for p in step2.get("panels", []):
        entry = {"title": p.get("title"), "plot_box": p.get("plot_box")}
        for ax in ("x", "y"):
            a = p.get(ax)
            if not a:
                entry[ax] = None
                continue
            kept = [t for t in a["tick_labels"] if t["kept"]]
            entry[ax] = {
                "label": a.get("label_name") or a.get("label"),
                "unit": a.get("unit"),
                "scale": a["scale"],
                "points": [{"pixel": t["px"], "value": t["value"]} for t in kept],
                "tick_values": [t["value"] for t in kept],
                "label_boxes": [t["box"] for t in kept],
            }
        panels.append(entry)
    return panels


class Session:
    """State of one figure being labelled. The GUI only calls these methods, so they can be
    driven by a script in tests."""

    def __init__(self, figure_path, step2):
        self.figure_path = figure_path
        self.pid = os.path.basename(os.path.dirname(os.path.dirname(figure_path)))
        self.stem = os.path.splitext(os.path.basename(figure_path))[0]
        self.panels = proposal_from_step2(step2) if step2 else []
        if not self.panels:
            self.panels = [{"title": None, "plot_box": None, "x": None, "y": None}]
        self.added = {}                 # (panel, axis) -> list of user points
        self.log_toggled = set()
        self.current = 0
        self.mode = None                # "x" or "y" while waiting for a click
        self.pending = None             # pixel of a click waiting for its value
        self.history = []

    def axis(self, panel, ax):
        p = self.panels[panel]
        if p.get(ax) is None:
            p[ax] = {"label": None, "unit": None, "scale": "linear", "points": [], "tick_values": []}
        return p[ax]

    def click(self, x, y):
        if self.mode is None:
            return False
        self.pending = x if self.mode == "x" else y
        return True

    def set_value(self, value):
        if self.pending is None or self.mode is None:
            return False
        key = (self.current, self.mode)
        self.added.setdefault(key, []).append({"pixel": float(self.pending), "value": float(value)})
        self.history.append(key)
        self.pending = None
        return True

    def undo(self):
        if self.history:
            key = self.history.pop()
            self.added[key].pop()

    def toggle_log(self):
        if self.mode is None:
            return
        a = self.axis(self.current, self.mode)
        a["scale"] = "linear" if a["scale"] == "log" else "log"
        self.log_toggled.add((self.current, self.mode))

    def final_panels(self):
        """Proposal with user corrections applied: 2+ user points replace the proposed points."""
        out = []
        for i, p in enumerate(self.panels):
            q = {"title": p.get("title"), "plot_box": p.get("plot_box")}
            for ax in ("x", "y"):
                a = p.get(ax)
                user = self.added.get((i, ax), [])
                if a is None and len(user) < 2:
                    q[ax] = None
                    continue
                a = dict(a or {"label": None, "unit": None, "scale": "linear", "points": [], "tick_values": []})
                if len(user) >= 2:
                    a["points"] = user
                    a["tick_values"] = sorted({pt["value"] for pt in user} | set(a.get("tick_values") or []))
                a.pop("label_boxes", None)
                q[ax] = a
            out.append(q)
        return out

    def method(self):
        if any(len(v) >= 2 for v in self.added.values()) or self.log_toggled:
            return "corrected"
        return "accepted"

    def ground_truth(self):
        return {
            "_verified": True,
            "_note": "Human-confirmed calibration (annotate.py). Label/unit/legend fields come from the "
                     "pipeline proposal; edit them here if they are wrong.",
            "schema": 2,
            "source": "human",
            "method": self.method(),
            "figure": f"{self.pid}/{self.stem}",
            "panels": self.final_panels(),
        }

    def save(self):
        gt = self.ground_truth()
        out = os.path.join(paths.ground_truth_dir(self.pid), f"{self.stem}.json")
        paths.save_json(out, gt)
        render_calibration(Image.open(self.figure_path), gt["panels"]).save(
            os.path.join(paths.ground_truth_dir(self.pid), f"{self.stem}_calib.png"))
        return out


def render_calibration(img, panels):
    """Red dots at the extreme reference points, thin lines at every predicted tick."""
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    for p in panels:
        for ax in ("x", "y"):
            a = p.get(ax)
            if not a or not a.get("points"):
                continue
            for px in predicted_ticks(a):
                if ax == "x":
                    d.line([(px, 0), (px, H)], fill=(255, 120, 120), width=1)
                else:
                    d.line([(0, px), (W, px)], fill=(255, 120, 120), width=1)
            pts = sorted(a["points"], key=lambda t: t["pixel"])
            for t in (pts[0], pts[-1]):
                if ax == "x":
                    x, y = t["pixel"], H - 8
                else:
                    x, y = 8, t["pixel"]
                d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(220, 0, 0))
    return im


# ------------------------------------------------------------------ queue

def raster_queue(include_vector=False, redo=False):
    """Raster curve figures with a Step 2 result, least confident first, papers interleaved."""
    per_paper = {}
    for pid in paths.paper_ids():
        for cls, fig in paths.find_figures(pid, classes=["curves"]):
            stem = os.path.splitext(os.path.basename(fig))[0]
            s2 = paths.load_json(os.path.join(paths.step2_dir(pid), f"{stem}.json"))
            if s2 is None:
                continue
            gt = paths.load_json(os.path.join(paths.ground_truth_dir(pid), f"{stem}.json"))
            if gt and gt.get("_verified") and gt.get("source") in ("human", "vector") and not redo:
                continue
            s3 = paths.load_json(os.path.join(paths.step3_dir(pid), f"{stem}.json"))
            if s3 and s3.get("tier", "").startswith(("A", "B")) and not include_vector:
                continue                       # exact from the vector layer: already ground truth
            per_paper.setdefault(pid, []).append((s2.get("confidence", 0.0), fig))
    for pid in per_paper:
        per_paper[pid].sort()
    out, i = [], 0
    while any(per_paper.values()):
        for pid in list(per_paper):
            if per_paper[pid]:
                out.append(per_paper[pid].pop(0)[1])
    return out


# ------------------------------------------------------------------ GUI

def run_gui(figures, backend="TkAgg", show=True):
    """Open the labelling window. With show=False (tests) nothing is displayed and the event
    handlers are returned so scripted key presses and clicks can drive them."""
    import matplotlib
    matplotlib.use(backend)
    import matplotlib.pyplot as plt
    from matplotlib.widgets import TextBox

    state = {"i": 0, "quit": False}

    def load(i):
        fig_path = figures[i]
        pid = os.path.basename(os.path.dirname(os.path.dirname(fig_path)))
        stem = os.path.splitext(os.path.basename(fig_path))[0]
        s2 = paths.load_json(os.path.join(paths.step2_dir(pid), f"{stem}.json"))
        return Session(fig_path, s2), Image.open(fig_path).convert("RGB")

    plt.rcParams["keymap.save"] = []            # free 's', 'l', 'p', 'q' etc. for our keys
    plt.rcParams["keymap.yscale"] = []
    plt.rcParams["keymap.xscale"] = []
    plt.rcParams["keymap.pan"] = []
    plt.rcParams["keymap.quit"] = []
    plt.rcParams["keymap.back"] = []
    plt.rcParams["keymap.forward"] = []
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_axes([0.02, 0.12, 0.96, 0.82])
    tb_ax = fig.add_axes([0.25, 0.02, 0.3, 0.05])
    box = TextBox(tb_ax, "value: ")
    sess, img = load(0)

    def draw():
        ax.clear()
        ax.imshow(np.asarray(img))
        ax.set_axis_off()
        W, H = img.size
        for pi, p in enumerate(sess.final_panels()):
            for a_name in ("x", "y"):
                a = p.get(a_name)
                if not a or not a.get("points"):
                    continue
                col = "red" if pi == sess.current else "salmon"
                for px in predicted_ticks(a):
                    if a_name == "x":
                        ax.axvline(px, color=col, lw=0.6, alpha=0.7)
                    else:
                        ax.axhline(px, color=col, lw=0.6, alpha=0.7)
                pts = sorted(a["points"], key=lambda t: t["pixel"])
                for t in (pts[0], pts[-1]):
                    xy = (t["pixel"], H - 8) if a_name == "x" else (8, t["pixel"])
                    ax.plot(*xy, "o", color="red", ms=8)
        mode = {"x": "click an X tick mark", "y": "click a Y tick mark"}.get(sess.mode, "Enter=accept  x/y=add point  l=log  u=undo  n/p=panel  s=skip  q=quit")
        pend = "  -> type the value below and press Enter" if sess.pending is not None else ""
        ax.set_title(f"[{state['i'] + 1}/{len(figures)}] {sess.pid}/{sess.stem}   panel {sess.current + 1}/{len(sess.panels)}   {mode}{pend}",
                     fontsize=9)
        fig.canvas.draw_idle()

    def next_figure():
        state["i"] += 1
        if state["i"] >= len(figures):
            plt.close(fig)
            return
        nonlocal_set(*load(state["i"]))
        draw()

    def nonlocal_set(s, im):
        nonlocal sess, img
        sess, img = s, im

    def on_key(ev):
        if ev.inaxes is tb_ax:
            return
        k = (ev.key or "").lower()
        if k == "enter":
            out = sess.save()
            print(f"saved {os.path.relpath(out, paths.ROOT)} ({sess.method()})")
            next_figure()
            return
        if k in ("x", "y"):
            sess.mode = k
        elif k == "l":
            sess.toggle_log()
        elif k == "u":
            sess.undo()
        elif k == "n":
            sess.current = min(sess.current + 1, len(sess.panels) - 1)
        elif k == "p":
            sess.current = max(sess.current - 1, 0)
        elif k == "s":
            print(f"skipped {sess.pid}/{sess.stem}")
            next_figure()
            return
        elif k == "q":
            plt.close(fig)
            return
        draw()

    def on_click(ev):
        if ev.inaxes is ax and ev.xdata is not None and sess.click(ev.xdata, ev.ydata):
            draw()

    def on_submit(text):
        try:
            v = float(text.replace(",", "."))
        except ValueError:
            return
        if sess.set_value(v):
            box.set_val("")
            draw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_click)
    box.on_submit(on_submit)
    draw()
    if show:
        plt.show()
        return None
    return {"key": on_key, "click": on_click, "submit": on_submit, "axes": ax, "state": state,
            "session": lambda: sess}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", help="figure PNG paths")
    parser.add_argument("--queue", action="store_true", help="work through raster figures, least confident first")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-vector", action="store_true", help="also queue vector figures (normally automatic)")
    parser.add_argument("--redo", action="store_true", help="also queue figures you already labelled")
    args = parser.parse_args()
    figures = [os.path.abspath(f) for f in args.figures]
    if args.queue:
        figures += raster_queue(args.include_vector, args.redo)
    if args.limit:
        figures = figures[:args.limit]
    if not figures:
        parser.error("nothing to label: give figure paths or --queue")
    print(f"{len(figures)} figure(s) to review")
    run_gui(figures)


if __name__ == "__main__":
    main()
