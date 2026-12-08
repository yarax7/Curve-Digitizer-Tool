"""Synthetic stress tests: plots generated from known data, with exact ground truth.

Each plot is saved as a vector PDF and a 200 DPI PNG of the same figure, plus a schema-v2 ground
truth whose tick pixel positions come from matplotlib's own transforms. The set deliberately covers
what real papers break on: log/semilog axes, sub-decade log axes, multi-panel figures, 2–12 series,
legends inside and outside, markers, dashed lines, negative ranges, Greek and unit labels.

These are NOT real papers: they are reported separately and only show where each tier breaks.

Usage (from Code/):
    python -m src.evaluation.synth_plots --make            # writes data/synthetic/
    python -m src.evaluation.synth_plots --eval            # Tier A on the PDFs, Tier C on the PNGs
"""
import argparse
import math
import os

import numpy as np

from src.common import paths

DPI = 200
FIGSIZE = (6.0, 4.0)
NAMES = ["Specimen A", "Specimen B", "T = 300 K", "T = 450 K", "γ = 0.1", "γ = 0.5", "Run 1", "Run 2",
         "Model", "Experiment", "Cycle 10", "Cycle 100"]
COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf",
           "#bcbd22", "#7f7f7f", "#000000", "#aec7e8"]
MARKERS = ["o", "s", "^", "v", "D", "x", "*", "p"]


def _curves(kind, rng, n_series, n_pts):
    x = np.linspace(0, 10, n_pts)
    out = []
    for k in range(n_series):
        a, b, c = rng.uniform(0.5, 2.0), rng.uniform(0.1, 1.0), rng.uniform(-1, 1)
        if kind == "stress_strain":
            x = np.linspace(0, 0.2, n_pts)
            E, sy = rng.uniform(1500, 3000), rng.uniform(150, 400)
            y = np.minimum(E * x, sy + 400 * (x - sy / E).clip(0)) * (1 - 2 * (x - 0.15).clip(0))
        elif kind == "decay":
            y = a * np.exp(-b * x) + 0.01 * k
        elif kind == "power":
            x = np.logspace(-2, 3, n_pts)
            y = a * x ** (0.3 + 0.2 * k) + 1e-3
        elif kind == "negative":
            y = a * np.sin(x * b + c) - 0.5 * k
        else:
            y = a * np.sin(x * b + c) + k * 0.8
        out.append((x.copy(), y))
    return out


CASES = [
    # name, curve kind, xscale, yscale, n_series, n_panels, markers, dashed, legend loc, labels
    ("lin_basic", "sine", "linear", "linear", 2, 1, False, False, "upper right", ("Time (s)", "Voltage (V)")),
    ("lin_dense", "sine", "linear", "linear", 10, 1, False, False, "center left", ("Strain (%)", "Stress (MPa)")),
    ("lin_markers", "sine", "linear", "linear", 4, 1, True, False, "lower right", ("h", "M")),
    ("lin_dashed", "decay", "linear", "linear", 5, 1, False, True, "upper right", ("t / h", "Load / kN")),
    ("lin_negative", "negative", "linear", "linear", 3, 1, False, False, "lower left", ("x [mm]", "σ [MPa]")),
    ("stress_strain", "stress_strain", "linear", "linear", 3, 1, True, False, "lower right", ("Strain", "Stress (MPa)")),
    ("semilogy", "decay", "linear", "log", 3, 1, False, False, "upper right", ("N [Cycle]", "Error")),
    ("loglog", "power", "log", "log", 4, 1, True, False, "upper left", ("f [Hz]", "|Z| (Ω)")),
    ("sublog_y", "decay", "linear", "sublog", 3, 1, False, False, "upper right", ("Time (s)", "Fraction")),
    ("two_panel", "sine", "linear", "linear", 3, 2, False, False, "upper right", ("Capacity (mAh/g)", "E (V)")),
    ("three_panel_log", "power", "log", "log", 2, 3, True, False, "upper left", ("f [Hz]", "ε'")),
    ("outside_legend", "sine", "linear", "linear", 6, 1, False, False, "outside", ("Position (μm)", "Intensity (a.u.)")),
]


def make_case(case, out_dir, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name, kind, xs, ys, n_series, n_panels, markers, dashed, loc, (xl, yl) = case
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, n_panels, figsize=FIGSIZE, dpi=DPI, squeeze=False)
    axes = axes[0]
    truth_panels, truth_series = [], []
    W, H = FIGSIZE[0] * DPI, FIGSIZE[1] * DPI
    for pi, ax in enumerate(axes):
        curves = _curves(kind, rng, n_series, 60 if markers else 150)
        for k, (x, y) in enumerate(curves):
            if ys == "sublog":
                y = 0.1 + 0.4 * (np.abs(y) / (np.abs(y).max() + 1e-9))       # 0.1 .. 0.5
            if ys in ("log", "sublog"):
                y = np.abs(y) + 1e-3
            style = dict(color=COLOURS[k % len(COLOURS)], label=NAMES[k % len(NAMES)], lw=1.3)
            if markers:
                style.update(marker=MARKERS[k % len(MARKERS)], ms=4, ls="-" if k % 2 else "none")
            if dashed:
                style["ls"] = ["-", "--", ":", "-."][k % 4]
            ax.plot(x, y, **style)
            truth_series.append({"panel": pi + 1, "name": style["label"], "points": [[float(a), float(b)] for a, b in zip(x, y)]})
        ax.set_xscale("log" if xs == "log" else "linear")
        ax.set_yscale("log" if ys in ("log", "sublog") else "linear")
        ax.set_xlabel(xl)
        if pi == 0:
            ax.set_ylabel(yl)
        if ys == "sublog":
            ax.set_ylim(0.09, 0.6)
            ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
            ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.minorticks_off()
        if n_panels > 1:
            ax.set_title(f"({'abc'[pi]})")
        if loc == "outside":
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
        elif pi == 0:
            ax.legend(loc=loc, fontsize=7)
    fig.tight_layout()
    fig.canvas.draw()

    for pi, ax in enumerate(axes):
        entry = {"title": ax.get_title() or None}
        for a_name, getter, lim, scale in (("x", ax.get_xticks, ax.get_xlim(), ax.get_xscale()),
                                           ("y", ax.get_yticks, ax.get_ylim(), ax.get_yscale())):
            ticks = [t for t in getter() if min(lim) - 1e-12 <= t <= max(lim) + 1e-12]
            pts = []
            for t in ticks:
                # figure pixels at 200 DPI, origin top-left (matplotlib display origin is bottom-left)
                if a_name == "x":
                    px = ax.transData.transform((t, ax.get_ylim()[0]))[0]
                else:
                    px = H - ax.transData.transform((ax.get_xlim()[0], t))[1]
                pts.append({"pixel": float(px), "value": float(t)})
            label = ax.get_xlabel() if a_name == "x" else (ax.get_ylabel() or None)
            entry[a_name] = {"label": label, "unit": None, "scale": scale, "points": pts,
                             "tick_values": [p["value"] for p in pts]}
        truth_panels.append(entry)

    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=DPI)
    plt.close(fig)
    paths.save_json(os.path.join(out_dir, f"{name}.json"), {
        "_verified": True, "schema": 2, "source": "synthetic", "figure": f"synthetic/{name}",
        "panels": truth_panels, "series": truth_series,
        "legend": {"present": True, "entries": [s["name"] for s in truth_series if s["panel"] == 1]},
    })


def _norm(scale, v, lo, hi):
    if scale == "log":
        if v <= 0 or lo <= 0:
            return None
        return (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return (v - lo) / (hi - lo)


def score_against_truth(res, truth):
    """Calibration error at the true tick pixels, and trace error vs the true data (% of span)."""
    from src.step3_extraction.series import to_value
    cal, tr = [], []
    pred_panels = [p for p in res["panels"] if p.get("x") and p.get("y")]
    for ti, tp in enumerate(truth["panels"]):
        if not pred_panels:
            break
        # truth panels are left to right; so are complete predicted panels
        pp = sorted(pred_panels, key=lambda p: p["plot_box"][0])[min(ti, len(pred_panels) - 1)]
        spans = {}
        for ax in ("x", "y"):
            vals = [p["value"] for p in tp[ax]["points"]]
            lo, hi = min(vals), max(vals)
            spans[ax] = (lo, hi, tp[ax]["scale"])
            for p in tp[ax]["points"]:
                v = to_value(pp[ax], p["pixel"])
                a, b = _norm(tp[ax]["scale"], v, lo, hi), _norm(tp[ax]["scale"], p["value"], lo, hi)
                if a is not None and b is not None:
                    cal.append(min(abs(a - b) * 100, 100.0))
        idx = res["panels"].index(pp) + 1
        T = [(_norm(spans["x"][2], x, *spans["x"][:2]), _norm(spans["y"][2], y, *spans["y"][:2]))
             for s in truth["series"] if s["panel"] == ti + 1 for x, y in s["points"]]
        P = [(_norm(spans["x"][2], x, *spans["x"][:2]), _norm(spans["y"][2], y, *spans["y"][:2]))
             for s in res["series"] if s["panel"] == idx and s["kind"] != "area" for path in s["paths"] for x, y in path]
        T = np.array([t for t in T if None not in t])
        P = np.array([p for p in P if None not in p])
        if len(T) and len(P):
            P = P[:: max(1, len(P) // 3000)]
            d = np.sqrt(((P[:, None, :] - T[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
            tr += list(np.minimum(d * 100, 100.0))
    return cal, tr


def evaluate(out_dir):
    from PIL import Image

    from src.step2_context.analysis import analyze_figure
    from src.step2_context.ocr import OcrEngine
    from src.step3_extraction.raster import extract_raster
    from src.step3_extraction.vector import extract_vector

    ocr = None
    rows = []
    for case in CASES:
        name = case[0]
        truth = paths.load_json(os.path.join(out_dir, f"{name}.json"))
        if truth is None:
            continue
        row = {"case": name}
        res_a, _ = extract_vector(os.path.join(out_dir, f"{name}.pdf"), 1, None, name=f"synthetic/{name}")
        if res_a is not None and res_a["series"]:
            cal, tr = score_against_truth(res_a, truth)
            row["A"] = (np.median(cal) if cal else None, np.median(tr) if tr else None, len(res_a["series"]))
        img = Image.open(os.path.join(out_dir, f"{name}.png")).convert("RGB")
        if ocr is None:
            ocr = OcrEngine()
        s2 = analyze_figure(img, ocr, name=f"synthetic/{name}")
        res_c, _, why = extract_raster("synthetic", name, step2=s2, img=img)
        if res_c is not None:
            cal, tr = score_against_truth(res_c, truth)
            row["C"] = (np.median(cal) if cal else None, np.median(tr) if tr else None, len(res_c["series"]))
        rows.append(row)

    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"{'case':18} {'A calib%':>9} {'A trace%':>9} {'A n':>4}   {'C calib%':>9} {'C trace%':>9} {'C n':>4}")
    for r in rows:
        a = r.get("A", (None, None, 0))
        c = r.get("C", (None, None, 0))
        print(f"{r['case']:18} {fmt(a[0]):>9} {fmt(a[1]):>9} {a[2]:>4}   {fmt(c[0]):>9} {fmt(c[1]):>9} {c[2]:>4}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not (args.make or args.eval):
        parser.error("give --make and/or --eval")
    if args.make:
        for i, case in enumerate(CASES):
            make_case(case, paths.SYNTH, args.seed + i)
        print(f"{len(CASES)} synthetic plots written to {paths.SYNTH}")
    if args.eval:
        evaluate(paths.SYNTH)


if __name__ == "__main__":
    main()
