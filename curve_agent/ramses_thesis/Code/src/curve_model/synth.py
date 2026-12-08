"""Random scientific plots with exact curve masks, for training the curve network.

Each sample is a figure image plus an instance map of the same size:
    0      background (axes, ticks, text, gridlines, legend, error bars, reference lines)
    k>=1   pixels of data curve k (line and markers of one series)
    255    ignore (pixels where two curves overlap)

The mask of curve k comes from rendering the figure again with only that curve visible, so it
is exact for dashes, markers and line widths. Pixels hidden under the legend box are background.

Styles are drawn at random to cover what papers use: 1-3 panels, 1-10 curves, colour or black and
white, dashed/dotted lines, filled and hollow markers, gridlines, legends inside the data, log axes,
error bars, text annotations, dpi 90-220 (so line widths in pixels vary).

Usage (from Code/):
    python -m src.curve_model.synth --n 3000          # writes data/curve_train/synth/
"""
import argparse
import os

import numpy as np
from PIL import Image

from src.common import paths

OUT = os.path.join(paths.DATA, "curve_train", "synth")
MARKERS = ["o", "s", "^", "v", "D", "x", "+", "*", "p", "<", ">", "h", "d", "."]
LINESTYLES = ["-", "-", "-", "--", ":", "-."]
WORDS = ["Stress", "Strain", "Voltage", "Capacity", "Temperature", "Time", "Current density", "Potential",
         "Intensity", "Energy", "Frequency", "Hardness", "Load", "Displacement", "Conductivity", "Magnetization"]
UNITS = ["(MPa)", "(%)", "(V)", "(mAh g$^{-1}$)", "(K)", "(s)", "(mA cm$^{-2}$)", "(a.u.)", "(eV)", "(Hz)", "[GPa]",
         "/ N", "(mm)", "(S/cm)", "(emu/g)", ""]
LEGEND = ["Sample A", "Sample B", "T = 300 K", "T = 450 K", "Exp.", "Model", "Fit", "Run 1", "Run 2", "x = 0.1",
          "x = 0.2", "as-built", "aged 8 h", "HT", "1st cycle", "100th cycle", "LiFePO$_4$", "Ti-6Al-4V", "Ref."]


def _shape(rng, x):
    """One random smooth or experimental-looking curve over x (values roughly O(1))."""
    t = (x - x.min()) / (np.ptp(x) + 1e-12)
    kind = rng.integers(0, 9)
    a = rng.uniform(0.3, 2.0)
    if kind == 0:
        y = a * np.sin(rng.uniform(1, 12) * t + rng.uniform(0, 6))
    elif kind == 1:
        y = a * np.exp(-rng.uniform(0.5, 6) * t)
    elif kind == 2:
        y = a / (1 + np.exp(-rng.uniform(5, 40) * (t - rng.uniform(0.2, 0.8))))
    elif kind == 3:
        y = np.polyval(rng.normal(0, 1, rng.integers(2, 5)), t)
    elif kind == 4:                                   # peaks (spectra, XRD)
        y = sum(rng.uniform(0.2, 1.5) * np.exp(-((t - c) / rng.uniform(0.005, 0.05)) ** 2)
                for c in rng.uniform(0, 1, rng.integers(1, 7)))
    elif kind == 5:                                   # stress-strain
        e, sy = rng.uniform(5, 30), rng.uniform(0.3, 1.0)
        y = np.minimum(e * t, sy + 0.4 * (t - sy / e).clip(0)) * (1 - 3 * (t - rng.uniform(0.6, 0.95)).clip(0))
    elif kind == 6:                                   # noisy measurement
        y = a * t + rng.normal(0, rng.uniform(0.01, 0.15), len(t)).cumsum() * 0.2
    elif kind == 7:                                   # steps
        y = a * np.floor(t * rng.integers(2, 6)) / 4 + rng.normal(0, 0.01, len(t))
    else:
        y = a * np.log1p(rng.uniform(1, 50) * t)
    return y + rng.uniform(-1, 1)


def _colours(rng, n):
    mode = rng.choice(["tab10", "random", "black", "gray", "viridis"], p=[0.35, 0.2, 0.25, 0.1, 0.1])
    if mode == "tab10":
        base = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
                "#17becf"]
        start = rng.integers(0, 10)
        return [base[(start + i) % 10] for i in range(n)], False
    if mode == "random":
        return [tuple(rng.uniform(0, 0.9, 3)) for _ in range(n)], False
    if mode == "black":
        return ["black"] * n, True
    if mode == "gray":
        return [str(round(v, 2)) for v in np.linspace(0, 0.6, n)], True
    import matplotlib
    cm = matplotlib.colormaps["viridis" if rng.random() < 0.5 else "plasma"]
    return [cm(v) for v in np.linspace(0, 0.9, n)], False


def make_sample(rng):
    """(RGB image, instance map) for one random figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": float(rng.uniform(6, 12)),
                         "font.family": rng.choice(["DejaVu Sans", "DejaVu Serif", "STIXGeneral"]),
                         "xtick.direction": rng.choice(["in", "out"]), "ytick.direction": rng.choice(["in", "out"]),
                         "axes.linewidth": float(rng.uniform(0.5, 1.8)), "mathtext.fontset": "dejavusans"})
    layout = [(1, 1)] * 6 + [(1, 2), (2, 1), (2, 2), (1, 3)]
    nr, nc = layout[rng.integers(0, len(layout))]
    dpi = int(rng.uniform(90, 220))
    w = rng.uniform(3.0, 4.5) * nc ** 0.8
    h = rng.uniform(2.3, 3.6) * nr ** 0.8
    fig, axes = plt.subplots(nr, nc, figsize=(w, h), dpi=dpi, squeeze=False)
    curves = []                                       # list of artists per curve
    for ax in axes.ravel():
        n = int(rng.integers(1, 11))
        cols, mono = _colours(rng, n)
        xlog, ylog = rng.random() < 0.15, rng.random() < 0.2
        n_pts = int(rng.integers(8, 40)) if rng.random() < 0.4 else int(rng.integers(60, 400))
        x = np.logspace(rng.uniform(-3, 0), rng.uniform(1, 5), n_pts) if xlog else \
            np.sort(rng.uniform(0, 1, n_pts)) * rng.uniform(1, 1000) + rng.uniform(-100, 100)
        marker_mode = rng.choice(["none", "line+markers", "markers"], p=[0.5, 0.3, 0.2])
        if mono and marker_mode == "none" and rng.random() < 0.5:
            marker_mode = "line+markers"
        for k in range(n):
            y = _shape(rng, x)
            if ylog:
                y = 10 ** (y * rng.uniform(0.5, 3))
            st = {"color": cols[k], "lw": float(rng.uniform(0.6, 2.8)), "label": rng.choice(LEGEND)}
            st["ls"] = LINESTYLES[k % len(LINESTYLES)] if mono or rng.random() < 0.25 else "-"
            if marker_mode != "none":
                st["marker"] = MARKERS[(k + rng.integers(0, 3)) % len(MARKERS)]
                st["ms"] = float(rng.uniform(2.5, 8))
                st["markevery"] = max(1, n_pts // int(rng.integers(8, 30)))
                if rng.random() < 0.4:
                    st["mfc"] = "none"
                if marker_mode == "markers":
                    st["ls"] = "none"
                    st["markevery"] = 1 if n_pts < 60 else st["markevery"]
            arts = list(ax.plot(x, y, **st))
            if rng.random() < 0.08:                   # error bars are not curve pixels
                ax.errorbar(x[::max(1, n_pts // 10)], y[::max(1, n_pts // 10)],
                            yerr=np.abs(y[::max(1, n_pts // 10)]) * 0.05 + 0.02, fmt="none", ecolor=st["color"],
                            elinewidth=0.6, capsize=2)
            curves.append(arts)
        ax.set_xscale("log" if xlog else "linear")
        ax.set_yscale("log" if ylog else "linear")
        ax.set_xlabel(f"{rng.choice(WORDS)} {rng.choice(UNITS)}")
        ax.set_ylabel(f"{rng.choice(WORDS)} {rng.choice(UNITS)}")
        if rng.random() < 0.3:
            ax.grid(True, ls=rng.choice(["-", "--", ":"]), color=str(rng.uniform(0.6, 0.9)), lw=0.6)
        if rng.random() < 0.15:
            ax.axhline(np.median(ax.get_ylim()), color="gray", ls="--", lw=0.8)
        if rng.random() < 0.25:
            ax.text(rng.uniform(0.05, 0.6), rng.uniform(0.1, 0.9), rng.choice(LEGEND + ["(a)", "(b)", "fcc", "bcc"]),
                    transform=ax.transAxes, fontsize=float(rng.uniform(7, 12)))
        if nr * nc > 1 and rng.random() < 0.6:
            ax.set_title(f"({'abcdefgh'[list(axes.ravel()).index(ax)]})", loc=rng.choice(["left", "center"]))
        if n > 1 and rng.random() < 0.8:
            ax.legend(loc=rng.choice(["best", "upper right", "lower right", "upper left", "center right"]),
                      frameon=bool(rng.random() < 0.6), fontsize=float(rng.uniform(5, 9)))
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    # legend boxes hide what lies under them
    hidden = np.zeros(img.shape[:2], bool)
    H = img.shape[0]
    for ax in axes.ravel():
        leg = ax.get_legend()
        if leg is not None and leg.get_frame_on():
            b = leg.get_window_extent()
            hidden[max(0, int(H - b.y1)):int(H - b.y0) + 1, max(0, int(b.x0)):int(b.x1) + 1] = True

    # render each curve alone on a transparent canvas
    everything = [a for a in fig.findobj() if hasattr(a, "set_visible") and a is not fig]
    state = {a: a.get_visible() for a in everything}
    fig.patch.set_alpha(0)
    inst = np.zeros(img.shape[:2], np.uint8)
    for k, arts in enumerate(curves, 1):
        for a in everything:
            a.set_visible(False)
        keep = set(arts)
        for a in arts:                                # parents must be visible for children to draw
            p = a.axes
            p.set_visible(True)
            p.patch.set_visible(False)
            for child in p.get_children():
                if child not in keep:
                    child.set_visible(False)
            a.set_visible(True)
        fig.canvas.draw()
        alpha = np.asarray(fig.canvas.buffer_rgba())[..., 3]
        m = (alpha > 90) & ~hidden
        inst[m & (inst > 0)] = 255
        inst[m & (inst == 0)] = k
    for a, v in state.items():
        a.set_visible(v)
    plt.close(fig)
    return img, inst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    import warnings
    warnings.filterwarnings("ignore")
    for i in range(a.n):
        img, inst = make_sample(rng)
        Image.fromarray(img).save(os.path.join(a.out, f"s{i:05d}.png"))
        Image.fromarray(inst).save(os.path.join(a.out, f"s{i:05d}_inst.png"))
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{a.n}")
    print(f"{a.n} synthetic samples in {a.out}")


if __name__ == "__main__":
    main()
