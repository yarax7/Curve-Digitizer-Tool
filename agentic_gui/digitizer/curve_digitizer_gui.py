#!/usr/bin/env python3
"""
curve_digitizer_gui.py
----------------------
Window for digitizing curve figures and saving them in the calibration layout
(min-x / min-y / max-x / max-y, physical units, pixel units, groups, conversions).

  Open…            a PDF (any page) or an image (PNG/JPG/TIF…)
  Auto-digitize    runs the rthesis pipeline (Tesis/Code, through agent_bridge.py and gui_worker.py).
                   PDF: his figure finder lists the figures when the file opens; his agents read the chosen
                   figure from the PDF's vector layer (exact) or, for pictures in the PDF, with his trained
                   curve model / colour tracing, then check every curve (accept / review / drop).
                   PNG/JPG: the same agents on the picture itself (no PDF is made).
                   The result is shown as calibration crosses + points you can edit, as before.
  Manual           1. click "Pick" next to min-x / max-x / min-y / max-y, click that tick on the figure,
                      type its value
                   2. "New group", then click data points (right-click removes the nearest point)
  Save .xlsx…      Excel sheet with live formulas for pixel units and conversions
  Save .csv…       same table with numbers
  Save .json…      same data in the storage_example.json layout (pixel + converted points per group)
  Open results…    reload a saved .xlsx/.csv, change min/max values or pixel positions, save again
  Auto vs edited   Auto-digitize keeps the result in memory only (nothing is written). If you then edit it and save,
                   the file holds both versions: .xlsx an 'annotated' + an 'auto' sheet, .json an auto_digitized
                   section, .csv a second file <name>_auto.csv. Every point is marked auto / moved / added / deleted
                   and calibration values you changed are marked edited. Reopening such a file keeps both.
  Calibration      value, x (px) and y (px) of min-x / min-y / max-x / max-y are all editable;
                   a red cross can also be dragged on the figure
  Edit points      click any data point (from any group) to select it (ringed); drag it to move it;
                   Delete / Backspace or "Delete point" removes the selected point; right-click removes
                   the point under the cursor; Esc deselects. The cursor position (px) is shown next to the
                   cursor, in the side panel and in the status bar.

Zoom: Ctrl/⌘ + mouse wheel (zooms at the cursor), + / − keys, 0 = fit, 1 = 100%, or the − + Fit 100% buttons.
Pan: Shift + drag, arrow keys, plain wheel (vertical), scrollbars. The Magnifier panel shows the real pixels around the cursor.
Figure list      for a PDF, filled with the thesis figures (fig_p3_1 = page 3, figure 1) once his figure
                 finder has run. Extract figures (optional) replaces them with your DocLayout-YOLO figures
                 (figure_extractor.py); Auto-digitize then uses his figure that covers the chosen one, or reads
                 the chosen crop as a picture if he has none there.
Pixel origin (0,0) = top-left corner of the page, or of the figure when one is selected (its box on the page is
saved with the results); PDF pages are rendered at 144 dpi.
Run on its own:  python curve_digitizer_gui.py [file]   or from the main app ("Curve digitizer…").
"""
import copy, queue, sys, threading, time, traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curve_digitizer as cd                         # noqa: E402
import agent_bridge as ab                            # noqa: E402  the thesis pipeline 
try:
    import figure_extractor as fx                    # DocLayout-YOLO figure finder 
except ImportError:
    fx = None

TITLE = "Curve digitizer"
COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
HELP = {None: "Click a data point to select it, drag it to move it, press Delete to remove it. "
              "Pick a calibration point or a group to add new points.",
        "group": "Click empty space to add a point to the selected group. Click an existing point to select / drag it; "
                 "Delete removes the selected point, right-click removes the point under the cursor.",
        **{k: f"Click the {k} tick on the figure, then type its value." for k in cd.AXIS_KEYS}}


ZOOM_MIN, ZOOM_MAX = 0.05, 32.0
PAGE_EDGE_TICKS = 3                                     # wheel steps past a page's edge before the next page opens
PAGE_FLIP_PAUSE = 0.45                                  # s: wheel steps right after a page turn are ignored
HIT_RADIUS = 8                                          # screen pixels: how close a click must be to grab a point
LOUPE_HALF, LOUPE_SCALE = 15, 6                         # magnifier: 31 x 31 image pixels shown at 6x


def view_box(x0, y0, cw, ch, z, W, H):
    """What to draw for a canvas whose top-left is at (x0, y0) in zoomed coordinates, size cw x ch, zoom z, image W x H
    (image pixels). Returns (source box in whole image pixels, output size, canvas position of the piece) or None.
    Only the visible part is resized, so high zoom never builds a huge bitmap."""
    vx0, vy0 = max(0.0, x0), max(0.0, y0)
    vx1, vy1 = min(W * z, x0 + cw), min(H * z, y0 + ch)
    if vx1 <= vx0 or vy1 <= vy0:
        return None
    ix0, iy0 = max(0, int(vx0 // z)), max(0, int(vy0 // z))
    ix1, iy1 = min(W, int(-(-vx1 // z)) + 1), min(H, int(-(-vy1 // z)) + 1)
    return (ix0, iy0, ix1, iy1), (max(1, round((ix1 - ix0) * z)), max(1, round((iy1 - iy0) * z))), (ix0 * z, iy0 * z)


def anchored_origin(ix, iy, ax, ay, z):
    """Top-left of the view (zoomed coordinates) that keeps image point (ix, iy) under widget position (ax, ay)."""
    return ix * z - ax, iy * z - ay


def loupe_image(img, x, y, half=LOUPE_HALF, scale=LOUPE_SCALE):
    """Magnified patch around image position (x, y) (floats): returns (PIL image, cursor position inside it, patch origin).
    Pixels are enlarged without smoothing so the real pixels can be seen; areas outside the image are grey."""
    from PIL import Image
    cx, cy = int(round(x)), int(round(y))
    box = (cx - half, cy - half, cx + half + 1, cy + half + 1)
    patch = Image.new("RGB", (2 * half + 1, 2 * half + 1), (200, 200, 200))
    sx0, sy0 = max(0, box[0]), max(0, box[1])
    sx1, sy1 = min(img.width, box[2]), min(img.height, box[3])
    if sx1 > sx0 and sy1 > sy0:
        patch.paste(img.crop((sx0, sy0, sx1, sy1)), (sx0 - box[0], sy0 - box[1]))
    big = patch.resize((patch.width * scale, patch.height * scale), Image.NEAREST)
    return big, ((x - box[0] + 0.0) * scale, (y - box[1] + 0.0) * scale), (box[0], box[1])


class CropFigure:
    """A figure on a page (same fields as figure_extractor.Figure), e.g. one reopened from saved results.
    agent_figure: the thesis name for it (fig_p3_1) when it comes from his figure finder."""
    def __init__(self, name, page, box, label="figure", conf=1.0, agent_figure=None):
        self.name, self.page, self.box, self.label, self.conf = name, page, tuple(box), label, conf
        self.agent_figure = agent_figure


def agent_crop_figures(figures):
    """The thesis figures (agent_bridge.find_figures) as CropFigures in GUI pixels, curve figures first."""
    out = [CropFigure(f["figure"], f["page"] - 1, tuple(max(0, int(v * cd.K)) for v in f["box_pt"]),
                      f.get("class") or "figure", f.get("confidence") or 1.0, agent_figure=f["figure"]) for f in figures]
    return sorted(out, key=lambda f: (f.label != "curves", f.page, f.box[1], f.box[0]))


def digitize_crop(pdf_path, fig, crop_img, agent_figures, label):
    """Auto-digitize the figure shown (a crop of a PDF page): the thesis agents on his figure that covers it
    (read from the PDF, exact for vector plots; positions moved into the crop's coordinates), or, if he has no
    figure there, on the crop as a picture."""
    name = getattr(fig, "agent_figure", None) or ab.match_figure(agent_figures, fig.page, fig.box)
    if name:
        ds = ab.digitize_pdf_figure(pdf_path, name, label, offset=fig.box[:2])
    else:
        ds = ab.digitize_image(crop_img, label, Path(pdf_path).name, fig.page + 1)
    for d in ds:
        d.crop, d.figure = tuple(fig.box), fig.name
    return ds


def digitize_page(pdf_path, page_index, page_img, agent_figures, label):
    """Auto-digitize a whole page: the thesis main curve figure of that page, else the page as a picture."""
    name = ab.page_figure(agent_figures, page_index)
    if name:
        return ab.digitize_pdf_figure(pdf_path, name, label if label != "Figure" else name)
    try:
        return ab.digitize_image(page_img, label, Path(pdf_path).name, page_index + 1)
    except ValueError as e:
        raise ValueError(f"{e}\n\nThe thesis figure finder found no figure on this page, and the whole page "
                         "(text and all) could not be read as one plot. Press Extract figures, choose the figure "
                         "in the Figure list, then press Auto-digitize.") from None


class DigitizerWindow(tk.Toplevel):
    def __init__(self, master, path=None):
        super().__init__(master)
        self.title(TITLE)
        self.geometry("1280x900")
        self.minsize(900, 700)
        self.path, self.page, self.n_pages = None, 0, 1
        self.img, self.photo, self.zoom = None, None, 1.0
        self.calib, self.groups, self.mode = cd.Calibration(), [], None
        self.label, self.notes = "", ""
        self.q = queue.Queue()
        self.val = {k: tk.StringVar() for k in cd.AXIS_KEYS}
        self.px = {k: tk.StringVar() for k in cd.AXIS_KEYS}          # editable pixel x of each calibration point
        self.py = {k: tk.StringVar() for k in cd.AXIS_KEYS}          # editable pixel y
        self.drag = None                 # calibration key being dragged, or "point" while a data point is dragged
        self.sel = None                  # selected data point: (group, index)
        self._colors = {}                # id(group) -> colour, so a group keeps its colour when reordered
        self._hidden = set()             # id(group) of groups not drawn on the figure (still saved)
        self.auto_result = None                 # untouched copy of the last auto-digitized result (kept in memory only)
        self.cursor_px = tk.StringVar(value="x = —     y = —")
        self._render_job, self.loupe_photo, self.zoom_var = None, None, tk.StringVar(value="")
        self.unit_x, self.unit_y = tk.StringVar(), tk.StringVar()
        self.log_x, self.log_y = tk.BooleanVar(), tk.BooleanVar()
        self.page_var, self.fig_var = tk.IntVar(value=1), tk.StringVar()
        self.status, self.cursor = tk.StringVar(value="Open a PDF or an image."), tk.StringVar()
        self.figs, self.fig_names, self.scan_errors = [], [], []
        self.layout_figs, self.layout_err = [], ""    # figures found by Extract figures (layout model)
        self._extracting = False
        self._scanning, self._auto_pending = False, False   # thesis figure finder running / click waiting
        self.crop_fig = None                          # figure being shown (None = whole page)
        self.fig_entries = []                         # what each dropdown entry opens: ("page"|"crop", item)
        self._page_cache, self._gen = {}, 0           # page images; generation number of the open file
        self._jobs, self._polling = 0, False          # background jobs still to report
        self._edge_ticks, self._last_flip = 0, 0.0    # scrolling past a page edge (Entire PDF view)
        self._build()
        if path:
            self.after(100, lambda: self.open_path(path))

    # ------------------------------------------------------------------ layout
    def _build(self):
        top = ttk.Frame(self); top.pack(fill="x", padx=8, pady=6)
        ttk.Button(top, text="Open PDF / image…", command=self.browse).pack(side="left")
        ttk.Button(top, text="Open results…", command=self.open_results).pack(side="left", padx=(4, 0))
        ttk.Label(top, text="  Page").pack(side="left")
        self.page_spin = ttk.Spinbox(top, from_=1, to=1, width=4, textvariable=self.page_var, command=self.change_page)
        self.page_spin.pack(side="left", padx=4)
        self.page_spin.bind("<Return>", lambda e: self.change_page())
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(top, text="Figure:").pack(side="left")
        self.extract_btn = ttk.Button(top, text="Extract figures", command=self.extract_figures)
        self.extract_btn.pack(side="left", padx=(4, 0))
        self.fig_box = ttk.Combobox(top, textvariable=self.fig_var, width=26, height=20, state="readonly")
        self.fig_box.pack(side="left", padx=4)                   # height: rows shown before the list scrolls
        self.fig_box.bind("<<ComboboxSelected>>", lambda e: self.on_fig_selected())
        self.auto_btn = ttk.Button(top, text="Auto-digitize", command=self.auto)
        self.auto_btn.pack(side="left")
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        for t, f in (("−", 1 / 1.25), ("+", 1.25)):
            ttk.Button(top, text=t, width=3, command=lambda f=f: self.set_zoom(self.zoom * f)).pack(side="left")
        ttk.Button(top, text="Fit", width=4, command=self.fit).pack(side="left", padx=(2, 0))
        ttk.Button(top, text="100%", width=5, command=lambda: self.set_zoom(1.0)).pack(side="left", padx=2)
        ttk.Label(top, textvariable=self.zoom_var, width=8).pack(side="left", padx=4)

        body = ttk.PanedWindow(self, orient="horizontal"); body.pack(fill="both", expand=True, padx=8)
        cf = ttk.Frame(body); body.add(cf, weight=3)
        self.canvas = tk.Canvas(cf, background="#e8e8e8", highlightthickness=0, cursor="crosshair")
        xs = ttk.Scrollbar(cf, orient="horizontal", command=self.canvas.xview)
        ys = ttk.Scrollbar(cf, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=lambda *a: (xs.set(*a), self._schedule_render()),
                              yscrollcommand=lambda *a: (ys.set(*a), self._schedule_render()))
        xs.configure(command=self.canvas.xview); ys.configure(command=self.canvas.yview)
        self.canvas.grid(row=0, column=0, sticky="nsew"); ys.grid(row=0, column=1, sticky="ns"); xs.grid(row=1, column=0, sticky="ew")
        cf.rowconfigure(0, weight=1); cf.columnconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.end_drag)
        self.canvas.bind("<Leave>", self.on_leave)
        for k in ("<Delete>", "<BackSpace>", "<KP_Delete>"):
            self.canvas.bind(k, lambda e: self.delete_selected())
        self.canvas.bind("<Escape>", lambda e: self.select_point(None))
        for b in (("<Button-2>", "<Control-Button-1>") if sys.platform == "darwin" else ("<Button-3>",)):
            self.canvas.bind(b, self.right_click)                 # right-click = Button-2 in Tk on macOS
        self.canvas.bind("<Motion>", self.motion)
        self.canvas.bind("<Configure>", lambda e: self._schedule_render())
        self.canvas.bind("<Enter>", self._focus_canvas)
        # zoom: Ctrl/Cmd + wheel (at the cursor), + / - / 0 keys; pan: Shift + drag, arrow keys, wheel, scrollbars
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.on_wheel(e, 1)); self.canvas.bind("<Button-5>", lambda e: self.on_wheel(e, -1))
        self.canvas.bind("<Shift-Button-1>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<Shift-B1-Motion>", lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))
        for k in ("<plus>", "<equal>", "<KP_Add>"):
            self.canvas.bind(k, lambda e: self.set_zoom(self.zoom * 1.25))
        for k in ("<minus>", "<KP_Subtract>"):
            self.canvas.bind(k, lambda e: self.set_zoom(self.zoom / 1.25))
        self.canvas.bind("<Key-0>", lambda e: self.fit()); self.canvas.bind("<Key-1>", lambda e: self.set_zoom(1.0))
        self.canvas.bind("<Next>", lambda e: self.turn_page(1))         # Page Down / Page Up: next / previous page
        self.canvas.bind("<Prior>", lambda e: self.turn_page(-1))
        for k, (dx, dy) in (("<Left>", (-1, 0)), ("<Right>", (1, 0)), ("<Up>", (0, -1)), ("<Down>", (0, 1))):
            self.canvas.bind(k, lambda e, dx=dx, dy=dy: (self.canvas.xview_scroll(dx * 3, "units") if dx else self.canvas.yview_scroll(dy * 3, "units")))

        side = self._scroll_panel(body)                          # right-hand panel, scrolls when taller than the window
        cal = ttk.LabelFrame(side, text="1  Axis calibration"); cal.pack(fill="x", pady=(0, 8))
        for c_, t in enumerate(("", "value", "x (px)", "y (px)")):
            ttk.Label(cal, text=t).grid(row=0, column=c_)
        self.pick_btns = {}
        for r, k in enumerate(cd.AXIS_KEYS, 1):
            b = ttk.Button(cal, text=f"Pick {k}", width=10, command=lambda k=k: self.set_mode(k))
            b.grid(row=r, column=0, padx=4, pady=2); self.pick_btns[k] = b
            for c_, var, w in ((1, self.val[k], 9), (2, self.px[k], 8), (3, self.py[k], 8)):
                e = ttk.Entry(cal, textvariable=var, width=w); e.grid(row=r, column=c_, padx=2)
                e.bind("<KeyRelease>", lambda ev: self.redraw())
        ttk.Label(cal, text="Type to change value or pixel position, or drag a red cross on the figure.",
                  foreground="#555", wraplength=330).grid(row=8, column=0, columnspan=4, sticky="w", padx=4)
        ttk.Label(cal, text="unit x").grid(row=5, column=0, sticky="e", pady=(6, 2))
        ttk.Entry(cal, textvariable=self.unit_x, width=10).grid(row=5, column=1, pady=(6, 2))
        ttk.Checkbutton(cal, text="log x", variable=self.log_x, command=self.redraw).grid(row=5, column=2, columnspan=2, sticky="w")
        ttk.Label(cal, text="unit y").grid(row=6, column=0, sticky="e")
        ttk.Entry(cal, textvariable=self.unit_y, width=10).grid(row=6, column=1)
        ttk.Checkbutton(cal, text="log y", variable=self.log_y, command=self.redraw).grid(row=6, column=2, columnspan=2, sticky="w")
        self.titles = tk.StringVar(value="")                       # axis titles as read, so a blank unit is explained
        ttk.Label(cal, textvariable=self.titles, foreground="#555", wraplength=330, justify="left").grid(
            row=9, column=0, columnspan=4, sticky="w", padx=4, pady=(0, 4))
        self.pu = tk.StringVar(value="pixel units: —")
        ttk.Label(cal, textvariable=self.pu, foreground="#555").grid(row=7, column=0, columnspan=4, sticky="w", padx=4, pady=4)

        grp = ttk.LabelFrame(side, text="2  Data groups"); grp.pack(fill="both", expand=True, pady=(0, 8))
        lf = ttk.Frame(grp); lf.pack(fill="both", expand=True, padx=4, pady=4)
        self.glist = tk.Listbox(lf, height=5, exportselection=False, activestyle="none")
        self.glist.pack(side="left", fill="both", expand=True)
        mv = ttk.Frame(lf); mv.pack(side="right", fill="y", padx=(4, 0))
        ttk.Button(mv, text="▲", width=3, command=lambda: self.move_group(-1)).pack(pady=(0, 2))
        ttk.Button(mv, text="▼", width=3, command=lambda: self.move_group(1)).pack()
        self.glist.bind("<B1-Motion>", self.drag_group)               # drag a group up / down in the list
        self.glist.bind("<Alt-Up>", lambda e: (self.move_group(-1), "break")[1])
        self.glist.bind("<Alt-Down>", lambda e: (self.move_group(1), "break")[1])
        self.glist.bind("<<ListboxSelect>>", lambda e: (self.set_mode("group") if self.groups else None,
                                                        self.redraw(), self.refresh_points(), self._update_hide_btn()))
        self.glist.bind("<Double-Button-1>", lambda e: self.toggle_group())   # double-click: hide / show
        gb = ttk.Frame(grp); gb.pack(fill="x", padx=4, pady=(0, 4))
        for t, f in (("New", self.new_group), ("Rename", self.rename_group), ("Delete", self.delete_group),
                     ("Undo point", self.undo_point)):
            ttk.Button(gb, text=t, command=f).pack(side="left", padx=(0, 4))
        ttk.Button(gb, text="Clear all", command=self.clear).pack(side="right")
        hb = ttk.Frame(grp); hb.pack(fill="x", padx=4, pady=(0, 4))
        self.hide_btn = ttk.Button(hb, text="Hide", width=7, command=self.toggle_group)
        self.hide_btn.pack(side="left", padx=(0, 4))
        ttk.Button(hb, text="Show all", command=lambda: self.show_only(None)).pack(side="left", padx=(0, 4))
        ttk.Button(hb, text="Show only this", command=lambda: self.show_only(self.current_group())).pack(side="left")
        ttk.Label(hb, text="(hidden groups are still saved)", foreground="#555").pack(side="left", padx=6)
        pb = ttk.Frame(grp); pb.pack(fill="x", padx=4, pady=(0, 4))
        self.del_btn = ttk.Button(pb, text="Delete point", command=self.delete_selected)
        self.del_btn.pack(side="left"); self.del_btn.state(["disabled"])
        self.sel_info = tk.StringVar(value="No point selected.")
        ttk.Label(pb, textvariable=self.sel_info, foreground="#555").pack(side="left", padx=6)
        # points of the selected group (pixel positions); click a row to select / enlarge that point on the figure
        tf = ttk.Frame(grp); tf.pack(fill="both", expand=True, padx=4, pady=(0, 4))
        self.pts_title = tk.StringVar(value="Points: no group selected")
        ttk.Label(tf, textvariable=self.pts_title, foreground="#555").pack(anchor="w")
        self.ptree = ttk.Treeview(tf, columns=("n", "x", "y"), show="headings", height=6, selectmode="browse")
        for c_, t, w in (("n", "#", 50), ("x", "x (px)", 110), ("y", "y (px)", 110)):
            self.ptree.heading(c_, text=t); self.ptree.column(c_, width=w, anchor="e", stretch=True)
        psb = ttk.Scrollbar(tf, orient="vertical", command=self.ptree.yview)
        self.ptree.configure(yscrollcommand=psb.set)
        self.ptree.pack(side="left", fill="both", expand=True); psb.pack(side="right", fill="y")
        self.ptree.bind("<<TreeviewSelect>>", self.on_point_row)
        for k in ("<Delete>", "<BackSpace>"):
            self.ptree.bind(k, lambda e: self.delete_selected())
        self._pts_group = None

        sv = ttk.LabelFrame(side, text="3  Save results"); sv.pack(fill="x")
        ttk.Button(sv, text="Save .xlsx…", command=lambda: self.save("xlsx")).pack(side="left", padx=4, pady=6)
        ttk.Button(sv, text="Save .csv…", command=lambda: self.save("csv")).pack(side="left", padx=4, pady=6)
        ttk.Button(sv, text="Save .json…", command=lambda: self.save("json")).pack(side="left", padx=4, pady=6)

        lp = ttk.LabelFrame(side, text="Magnifier (follows the cursor)"); lp.pack(fill="x", pady=(8, 0))
        ttk.Label(lp, textvariable=self.cursor_px, font=("Consolas", 11, "bold")).pack(anchor="w", padx=4, pady=(4, 0))
        n = (2 * LOUPE_HALF + 1) * LOUPE_SCALE
        self.loupe = tk.Canvas(lp, width=n, height=n, background="#c8c8c8", highlightthickness=0)
        self.loupe.pack(padx=4, pady=4)
        ttk.Label(lp, text="Zoom: Ctrl/⌘ + wheel (at cursor), + / − keys, 0 = fit, 1 = 100%.   "
                           "Pan: Shift + drag, arrow keys, scrollbars.", foreground="#555", wraplength=340).pack(fill="x", padx=4, pady=(0, 4))

        self.help = tk.StringVar(value=HELP[None])
        ttk.Label(side, textvariable=self.help, wraplength=340, foreground="#1f4e79").pack(fill="x", pady=8)

        bot = ttk.Frame(self); bot.pack(fill="x", padx=8, pady=4)
        ttk.Label(bot, textvariable=self.status).pack(side="left")
        ttk.Label(bot, textvariable=self.cursor, font=("Consolas", 9)).pack(side="right")

    def _scroll_panel(self, body):
        """A vertically scrollable side panel: returns the frame to fill. Scroll with its scrollbar, or the mouse wheel
        anywhere over the panel (lists and tables under the cursor still scroll themselves)."""
        outer = ttk.Frame(body, width=380); body.add(outer, weight=1)
        cv = tk.Canvas(outer, highlightthickness=0, borderwidth=0, width=370)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); cv.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(cv, padding=(0, 0, 6, 0))
        win = cv.create_window(0, 0, window=inner, anchor="nw")

        def layout(_=None):
            cv.itemconfigure(win, width=cv.winfo_width())         # panel follows the pane's width
            cv.configure(scrollregion=(0, 0, cv.winfo_width(), max(inner.winfo_reqheight(), cv.winfo_height())))
        inner.bind("<Configure>", layout); cv.bind("<Configure>", layout)

        own_scroll = (tk.Listbox, ttk.Treeview, tk.Text)          # these scroll their own contents

        def inside(w):                                            # is widget w part of this panel?
            while w is not None:
                if w is outer:
                    return True
                w = getattr(w, "master", None)
            return False

        def wheel(e, step=None):
            w = e.widget
            if isinstance(w, str) or not inside(w) or isinstance(w, own_scroll):
                return
            if cv.yview() == (0.0, 1.0):                          # everything fits: nothing to scroll
                return
            if step is None:
                step = -1 if e.delta > 0 else 1
                if sys.platform != "darwin":
                    step *= max(1, abs(e.delta) // 120)
            cv.yview_scroll(step * 3, "units")

        self.bind_all("<MouseWheel>", wheel, add="+")
        self.bind_all("<Button-4>", lambda e: wheel(e, -1), add="+")
        self.bind_all("<Button-5>", lambda e: wheel(e, 1), add="+")
        self.side_canvas = cv
        return inner

    # ------------------------------------------------------------- open / view
    def browse(self):
        f = filedialog.askopenfilename(parent=self, title="Open a figure",
                                       filetypes=[("PDF or image", "*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp"),
                                                  ("All files", "*.*")])
        if f:
            self.open_path(f)

    def open_path(self, path):
        self.path = Path(path)
        try:
            self.n_pages = cd.page_count(self.path)
        except Exception as e:
            messagebox.showerror(TITLE, f"Could not open {self.path.name}:\n{e}", parent=self); return
        self._gen += 1                                   # results of jobs for an earlier file are ignored
        self._page_cache = {}
        self.page_spin.configure(to=self.n_pages)
        self.page_var.set(1)
        self.title(f"{TITLE} — {self.path.name}")
        self.figs, self.fig_names, self.scan_errors = [], [], []
        self.layout_figs, self.layout_err, self.crop_fig = [], "", None
        self._extracting, self._scanning, self._auto_pending = False, False, False
        self.config(cursor="")
        self.extract_btn.state(["!disabled"] if self.path.suffix.lower() == ".pdf" else ["disabled"])
        self.load_page(0)
        self._update_fig_box()
        if self.path.suffix.lower() == ".pdf":
            self.status.set("The thesis figure finder is reading the PDF (slow the first time, and without a "
                            "GPU; progress is printed in the terminal)… You can digitize by clicking meanwhile.")
            self._scanning, self._auto_pending = True, False
            self.config(cursor="watch")
            self._start_job(self._scan, self._gen, self.path)
        else:
            self.status.set("Image opened: press Auto-digitize (the thesis agents read the picture) "
                            "or digitize by clicking.")

    # ------------------------------------------------------- background jobs
    def _start_job(self, target, *args):
        self._jobs += 1
        threading.Thread(target=target, args=args, daemon=True).start()
        if not self._polling:
            self._polling = True
            self.after(150, self._poll)

    def _scan(self, gen, path):
        """The thesis figure finder on the PDF (in the background): his figures for the Figure list."""
        errs = []
        try:
            figs = ab.find_figures(path)
        except Exception as e:
            figs, errs = [], [str(e)]
            print("curve digitizer: the thesis figure finder failed on", path, *errs, sep="\n  ", file=sys.stderr)
        self.q.put(("figs", (gen, figs, errs)))

    def extract_figures(self):
        """Extract figures button: find the PDF's figures with the layout model and list them in the Figure dropdown."""
        if self.path is None or self.path.suffix.lower() != ".pdf":
            messagebox.showinfo(TITLE, "Open a PDF first: figures are extracted from PDF pages.", parent=self); return
        if self._extracting:
            return
        if fx is None:
            messagebox.showerror(TITLE, "figure_extractor.py was not found next to curve_digitizer_gui.py.", parent=self)
            return
        if not fx.available():
            messagebox.showerror(TITLE, fx.missing_message(), parent=self); return
        self._extracting = True
        self.extract_btn.state(["disabled"])
        self.status.set("Extracting figures (the first time, the layout model is downloaded: ~40 MB)…")
        self._start_job(self._detect, self._gen, self.path)

    def _detect(self, gen, path):
        """Find the figures of the PDF with the layout model (in the background; nothing is written to disk)."""
        try:
            figs = fx.detect_figures(path, out_dpi=cd.RENDER_DPI,
                                     progress=lambda k, n: self.q.put(("layout_progress", (gen, k, n))),
                                     cancel=lambda: gen != self._gen)
            self.q.put(("layout", (gen, figs, "")))
        except Exception as e:
            print("curve digitizer: figure detection failed:", traceback.format_exc(limit=3), file=sys.stderr)
            self.q.put(("layout", (gen, [], f"{type(e).__name__}: {e}")))

    def _poll(self):
        while True:
            try:
                kind, data = self.q.get_nowait()
            except queue.Empty:
                break
            if kind != "layout_progress":
                self._jobs = max(0, self._jobs - 1)
            try:
                self._handle(kind, data)
            except Exception:
                traceback.print_exc()
        if self._jobs > 0:
            self.after(150, self._poll)
        else:
            self._polling = False

    def _handle(self, kind, data):
        if kind == "figs":
            gen, figs, errs = data
            if gen != self._gen:
                return
            self._scanning = False
            self.auto_btn.state(["!disabled"]); self.config(cursor="")
            self.figs, self.scan_errors = figs, errs                  # the thesis figures (agent_bridge format)
            self._update_fig_box()
            self._summary()
            if errs:                                                 # his code / environment missing, or it crashed
                self._auto_pending = False
                messagebox.showerror(TITLE, "The thesis figure finder did not run:\n\n" + errs[0], parent=self)
            elif self._auto_pending:                                 # Auto-digitize was pressed while it ran
                self._auto_pending = False
                self.auto()
        elif kind == "layout_progress":
            gen, k, n = data
            if gen == self._gen:
                self.status.set(f"Finding figures with the layout model: page {k} of {n}…")
        elif kind == "layout":
            gen, figs, err = data
            if gen != self._gen:
                return
            self._extracting = False
            self.extract_btn.state(["!disabled"])
            self.layout_figs, self.layout_err = figs, err
            self._update_fig_box()
            self._summary()
            if err:
                messagebox.showerror(TITLE, f"Figure extraction failed:\n\n{err}", parent=self)
            elif not figs:
                messagebox.showinfo(TITLE, "No figures were found in this PDF.", parent=self)
        elif kind == "auto":
            self.auto_btn.state(["!disabled"]); self.config(cursor="")
            ds = data if isinstance(data, list) else [data]
            d = ds[0]
            if len(ds) > 1:                                          # several panels with curves: pick one
                k = simpledialog.askinteger(TITLE, "The thesis pipeline read several panels:\n\n" +
                                            "\n".join(f"  {i}: {getattr(x, 'agent_panel', x.label)} "
                                                      f"({sum(len(g.points) for g in x.groups)} points)"
                                                      for i, x in enumerate(ds, 1)) +
                                            "\n\nPanel to show (press Auto-digitize again for another one):",
                                            parent=self, minvalue=1, maxvalue=len(ds), initialvalue=1)
                d = ds[(k or 1) - 1]
            self.load_digitization(d, fresh_auto=True)
            if getattr(d, "agent_summary", ""):
                self.status.set(self.status.get() + "  " + d.agent_summary)
        elif kind == "error":
            self.auto_btn.state(["!disabled"]); self.config(cursor="")
            self.status.set("Auto-digitize failed.")
            messagebox.showerror(TITLE, data, parent=self)

    def _summary(self):
        """Status line once the PDF scans have reported."""
        if self._extracting:
            return                                       # extraction running: its progress is shown
        parts = []
        if self.layout_figs:
            parts.append(f"{len(self.layout_figs)} figure(s) extracted: choose one in the Figure list, then Auto-digitize")
        elif self.layout_err:
            parts.append(f"figure extraction failed ({self.layout_err})")
        else:
            parts.append("press Extract figures to list the figures")
        n_curves = sum(f.get("class") == "curves" for f in self.figs)
        parts.append(f"the thesis figure finder found {len(self.figs)} figure(s), {n_curves} with curves"
                     if self.figs else ("the thesis figure finder did not run" if self.scan_errors
                                        else "the thesis figure finder found no figures"))
        self.status.set("; ".join(parts) + ".")

    # ------------------------------------------------------------ pages / figures
    def _page_image(self, idx):
        if idx not in self._page_cache:
            if len(self._page_cache) > 6:
                self._page_cache.pop(next(iter(self._page_cache)))
            self._page_cache[idx] = cd.load_page_image(self.path, idx)
        return self._page_cache[idx]

    def load_page(self, idx, keep_view=None):
        """Show a whole page (Entire PDF). keep_view "top" / "bottom": keep the zoom and show that end of the page
        (page turned by scrolling); otherwise fit the page in the window."""
        self.page, self.crop_fig = idx, None
        self.page_var.set(idx + 1)
        self.img = self._page_image(idx) if self.path.suffix.lower() == ".pdf" else cd.load_page_image(self.path, idx)
        self.clear(confirm=False)
        if keep_view:
            self.set_zoom(self.zoom)
            self.canvas.yview_moveto(0.0 if keep_view == "top" else 1.0)
            self._render_view(); self.redraw()
        else:
            self.fit()
        self._mark_fig_entry()
        self.status.set(f"{self.path.name} — page {idx + 1} of {self.n_pages}  ({self.img.width} × {self.img.height} px)")

    def show_figure(self, fig):
        """Show one figure: the page cropped to the figure's box; pixel positions are then relative to the figure."""
        page = self._page_image(fig.page)
        x0, y0, x1, y1 = (max(0, int(fig.box[0])), max(0, int(fig.box[1])),
                          min(page.width, int(fig.box[2])), min(page.height, int(fig.box[3])))
        fig.box = (x0, y0, x1, y1)
        self.page, self.crop_fig = fig.page, fig
        self.page_var.set(fig.page + 1)
        self.img = page.crop((x0, y0, x1, y1))
        self.clear(confirm=False)
        self.fit()
        self._mark_fig_entry()
        self.status.set(f"{self.path.name} — {fig.name} ({fig.label}, page {fig.page + 1})  "
                        f"{self.img.width} × {self.img.height} px: Auto-digitize or click points.")

    def change_page(self):
        if not self.path:
            return
        p = max(1, min(self.n_pages, self.page_var.get())) - 1
        if p != self.page or self.crop_fig is not None:          # a page number always shows the whole page
            self.load_page(p)

    def _update_fig_box(self):
        """Dropdown: Entire PDF + the figures found by the layout model (or, without it, the vector plots)."""
        if self.path is None or self.path.suffix.lower() != ".pdf":
            self.fig_entries = []
        else:
            figs = list(self.layout_figs or [])
            cur = self.crop_fig
            if cur is not None and not any(f.page == cur.page and tuple(f.box) == tuple(cur.box) for f in figs):
                figs.insert(0, cur)                               
            if not self.layout_figs:                             
                figs += [f for f in agent_crop_figures(self.figs)
                         if not any(f.page == g.page and tuple(f.box) == tuple(g.box) for g in figs)]
            self.fig_entries = [("page", None)] + [("crop", f) for f in figs]
        names = []
        for kind, it in self.fig_entries:
            if kind == "page":
                names.append("Entire PDF")
            elif kind == "crop":
                names.append(f"{it.name}  ({it.label}, page {it.page + 1})")
        self.fig_names = names
        self.fig_box.configure(values=names)
        self._mark_fig_entry()

    def _mark_fig_entry(self):
        if not self.fig_entries:
            self.fig_var.set(""); return
        for k, (kind, it) in enumerate(self.fig_entries):
            if kind == "crop" and self.crop_fig is not None and it.page == self.crop_fig.page \
                    and tuple(it.box) == tuple(self.crop_fig.box):
                self.fig_var.set(self.fig_names[k]); return
        if self.crop_fig is None:
            self.fig_var.set(self.fig_names[0])

    def fit(self):
        if self.img is None:
            return
        self.update_idletasks()
        w, h = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        self.set_zoom(min(w / self.img.width, h / self.img.height), fit=True)

    def set_zoom(self, z, anchor=None, fit=False):
        """Zoom to z, keeping the image point under `anchor` (widget x, y; default: the view centre) where it is."""
        if self.img is None:
            return
        cv = self.canvas
        cw, ch = max(cv.winfo_width(), 1), max(cv.winfo_height(), 1)
        ax, ay = anchor if anchor else (cw / 2, ch / 2)
        ix, iy = cv.canvasx(ax) / self.zoom, cv.canvasy(ay) / self.zoom          # image point to keep still
        self.zoom = max(ZOOM_MIN, min(z, ZOOM_MAX))
        W, H = self.img.width * self.zoom, self.img.height * self.zoom
        cv.configure(scrollregion=(0, 0, max(W, 1), max(H, 1)))
        if fit or W <= cw:
            cv.xview_moveto(0)
        else:
            ox, _ = anchored_origin(ix, iy, ax, ay, self.zoom); cv.xview_moveto(max(0.0, ox / W))
        if fit or H <= ch:
            cv.yview_moveto(0)
        else:
            _, oy = anchored_origin(ix, iy, ax, ay, self.zoom); cv.yview_moveto(max(0.0, oy / H))
        self.zoom_var.set(f"{self.zoom * 100:.0f}%")
        self._render_view()
        self.redraw()

    def _schedule_render(self):
        if self._render_job is None and self.img is not None:
            self._render_job = self.after_idle(self._render_view)

    def _render_view(self):
        """Draw only the visible part of the page at the current zoom (sharp, true pixels when zoomed in)."""
        self._render_job = None
        if self.img is None:
            return
        from PIL import Image, ImageTk
        cv, z = self.canvas, self.zoom
        vb = view_box(cv.canvasx(0), cv.canvasy(0), cv.winfo_width(), cv.winfo_height(), z, self.img.width, self.img.height)
        cv.delete("img")
        if vb is None:
            return
        box, size, pos = vb
        method = Image.NEAREST if z >= 3 else (Image.BILINEAR if z >= 1 else Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(self.img.crop(box).resize(size, method))
        cv.create_image(pos[0], pos[1], image=self.photo, anchor="nw", tags="img")
        cv.tag_lower("img")

    def on_wheel(self, e, step=None):
        if self.img is None:
            return
        d = step if step is not None else (1 if e.delta > 0 else -1)
        zoom_key = bool(e.state & 0x4) or (sys.platform == "darwin" and bool(e.state & 0x8))
        if zoom_key:
            self.set_zoom(self.zoom * (1.25 if d > 0 else 0.8), anchor=(e.x, e.y))
        elif e.state & 0x1:
            self.canvas.xview_scroll(-d * 2, "units")
        elif not self._scroll_past_page(d):
            self.canvas.yview_scroll(-d * 2, "units")

    # ---------------------------------------------------------- page turning
    def _can_turn_pages(self):
        return (self.path is not None and self.path.suffix.lower() == ".pdf" and self.crop_fig is None
                and self.n_pages > 1)

    def _has_work(self):
        return any(g.points for g in self.groups) or bool(self.calib.points)

    def turn_page(self, step, keep_view=None):
        """Next (step 1) / previous (-1) page in the Entire PDF view. Not while this page has calibration or points:
        changing page clears them (the Page box still does, on purpose)."""
        if not self._can_turn_pages():
            return False
        target = self.page + step
        if not 0 <= target < self.n_pages:
            return False
        if self._has_work():
            self.status.set(f"This page has points / calibration: save them, or use the Page box to go to page "
                            f"{target + 1} (that clears them).")
            return False
        self.load_page(target, keep_view=keep_view or ("top" if step > 0 else "bottom"))
        self._last_flip = time.monotonic()
        return True

    def _scroll_past_page(self, d):
        """Mouse wheel in the Entire PDF view: scrolling on past the bottom (top) of a page opens the next (previous)
        page, after a few steps so a page is not skipped by accident. Returns True if the step was used for that."""
        if not self._can_turn_pages():
            return False
        top, bottom = self.canvas.yview()
        down = d < 0
        at_edge = bottom >= 0.999 if down else top <= 0.001
        target = self.page + (1 if down else -1)
        if not at_edge or not 0 <= target < self.n_pages:
            self._edge_ticks = 0
            return False
        if time.monotonic() - self._last_flip < PAGE_FLIP_PAUSE:   # one swipe should turn one page
            return True
        self._edge_ticks += 1
        if self._edge_ticks < PAGE_EDGE_TICKS:
            return True
        self._edge_ticks = 0
        self.turn_page(1 if down else -1)
        return True

    def _focus_canvas(self, e=None):
        f = self.focus_get()
        if not isinstance(f, (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox)):       # keys + / - / arrows need focus, but never steal typing
            self.canvas.focus_set()

    def update_loupe(self, x, y):
        from PIL import ImageTk
        im, (cx, cy), (ox, oy) = loupe_image(self.img, x, y)
        self.loupe_photo = ImageTk.PhotoImage(im)
        lc, S = self.loupe, LOUPE_SCALE
        lc.delete("all")
        lc.create_image(0, 0, image=self.loupe_photo, anchor="nw")
        n = im.width
        lc.create_line(cx, 0, cx, n, fill="#e60000"); lc.create_line(0, cy, n, cy, fill="#e60000")
        for k, (v, px, py) in self.calib.points.items():                      # calibration crosses inside the patch
            X, Y = (px - ox) * S, (py - oy) * S
            if -9 <= X <= n + 9 and -9 <= Y <= n + 9:
                lc.create_line(X - 8, Y, X + 8, Y, fill="#ff00ff", width=2); lc.create_line(X, Y - 8, X, Y + 8, fill="#ff00ff", width=2)
        for i, g in enumerate(self.groups):                                   # data points inside the patch
            if self.is_hidden(g):
                continue
            col = self.color_of(g)
            for px, py in g.points:
                X, Y = (px - ox) * S, (py - oy) * S
                if 0 <= X <= n and 0 <= Y <= n:
                    lc.create_oval(X - 5, Y - 5, X + 5, Y + 5, outline=col, width=2)
        s = self.selected()
        if s:
            px, py = s[0].points[s[1]]
            X, Y = (px - ox) * S, (py - oy) * S
            if 0 <= X <= n and 0 <= Y <= n:
                lc.create_oval(X - 9, Y - 9, X + 9, Y + 9, outline="black", width=2)

    # --------------------------------------------------------------- automatic
    def on_fig_selected(self):
        k = self.fig_box.current()
        if not 0 <= k < len(self.fig_entries):
            return
        kind, it = self.fig_entries[k]
        if kind == "page":
            if self.crop_fig is not None:
                self.load_page(self.page)
        elif kind == "crop":
            self.show_figure(it)

    def _run_auto(self, msg, fn, *args):
        self.status.set(msg); self.config(cursor="watch")
        self.auto_btn.state(["disabled"])

        def work():
            try:
                self.q.put(("auto", fn(*args)))
            except ValueError as e:                               # expected: what was not found, no traceback
                self.q.put(("error", str(e)))
            except Exception as e:
                self.q.put(("error", f"{e}\n\n{traceback.format_exc(limit=2)}"))
        self._start_job(work)

    def auto(self):
        if self.img is None:
            messagebox.showinfo(TITLE, "Open a PDF first.", parent=self); return
        is_pdf = self.path.suffix.lower() == ".pdf"
        if is_pdf and self._scanning:                             # his figures are not known yet: start when they are
            self._auto_pending = True
            self.config(cursor="watch")
            self.status.set("Auto-digitize will start as soon as the thesis figure finder has read the PDF "
                            "(first time: models download; without a GPU this can take several minutes; progress is "
                            "printed in the terminal)…")
            return
        if self.crop_fig is not None:                             # one figure
            fig = self.crop_fig
            if is_pdf:
                self._run_auto(f"The thesis agents are reading {fig.name}… (can take minutes without a GPU)",
                               digitize_crop, self.path, fig, self.img.copy(), self.figs, self.label or fig.name)
            else:
                self._run_auto("The thesis agents are reading the figure…", ab.digitize_image, self.img.copy(),
                               self.label or fig.name, self.path.name, self.page + 1)
            return
        if is_pdf:                                                # whole page: his main curve figure of the page
            self._run_auto(f"The thesis agents are reading page {self.page + 1}… (can take minutes without a "
                           "GPU)", digitize_page, self.path, self.page, self.img.copy(), self.figs,
                           self.label or "Figure")
        else:                                                     # picture: his agents read it directly
            self._run_auto("The thesis agents are reading the picture… (can take minutes without a GPU)",
                           ab.digitize_image, self.img.copy(), self.label or "Figure", self.path.name, self.page + 1)

    def load_digitization(self, d, fresh_auto=False):
        """Show a digitization. fresh_auto: it was just auto-digitized, so keep an untouched copy (nothing is written
        to disk) and remember where every point came from, so a later save can mark what was edited."""
        if fresh_auto:
            self.auto_result = copy.deepcopy(d)
            for gi, g in enumerate(d.groups, 1):
                g.src, g.origin = [(gi, pi) for pi in range(1, len(g.points) + 1)], gi
        else:
            self.auto_result = getattr(d, "auto", None)                 # reopened results: auto version from the file
        c = d.calib
        self.calib, self.groups, self.label, self.notes = c, d.groups, d.label, d.notes
        self._colors, self._hidden = {}, set()
        self.sel = None
        for k in cd.AXIS_KEYS:
            v, x, y = c.points[k]
            self.val[k].set("" if v is None else f"{v:g}"); self.set_xy(k, x, y)
        self.unit_x.set(c.unit_x); self.unit_y.set(c.unit_y)
        self.log_x.set(c.log_x); self.log_y.set(c.log_y)
        tx, ty = getattr(c, "title_x", ""), getattr(c, "title_y", "")
        self.titles.set("" if not (tx or ty) else
                        f"Axis titles read:  x: {tx or '(not read)'}   y: {ty or '(not read)'}"
                        + ("" if (c.unit_x or not tx) and (c.unit_y or not ty) else
                           "\n(no unit in a title: type one in if the axis has a unit)"))
        self.refresh_groups(select=0)
        self.set_mode(None)
        self.zoom_to_figure()
        missing = c.missing()
        if d.notes:
            print(f"curve digitizer: {d.label}: {d.notes}", file=sys.stderr)
        if missing:
            self.sync()
            self.status.set(f"{d.label}: {sum(len(g.points) for g in self.groups)} points in {len(self.groups)} group(s). "
                            f"Type the axis values still blank ({', '.join(missing)}), then save.")
            messagebox.showinfo(TITLE, "The plot frame, curves and points were found, but these axis values could not be "
                                       "read automatically:\n\n  " + ", ".join(missing) +
                                       "\n\nType the number at each end of the axes into the calibration fields "
                                       "(the red crosses are already on the axis ends; drag one if it is not on a tick label)."
                                       , parent=self)
        else:
            self.status.set(f"{d.label}: {sum(len(g.points) for g in self.groups)} points in {len(self.groups)} group(s). "
                            "Check the overlay and the axis values/units, then save."
                            + (" Edits are marked against the auto result when you save." if self.auto_result else ""))

    def zoom_to_figure(self, margin=90):
        """Zoom and scroll so the calibrated plot area (plus labels) fills the view."""
        pts = [(x, y) for _, x, y in self.calib.points.values()] + [p for g in self.groups for p in g.points]
        if not pts:
            return self.redraw()
        x0, x1 = min(p[0] for p in pts) - margin, max(p[0] for p in pts) + margin / 2
        y0, y1 = min(p[1] for p in pts) - margin / 2, max(p[1] for p in pts) + margin
        self.update_idletasks()
        w, h = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        self.set_zoom(min(w / (x1 - x0), h / (y1 - y0), 4.0))
        W, H = self.img.width * self.zoom, self.img.height * self.zoom
        self.canvas.xview_moveto(max(0.0, x0 * self.zoom / W)); self.canvas.yview_moveto(max(0.0, y0 * self.zoom / H))

    # ---------------------------------------------------------------- editing
    def set_mode(self, m):
        self.mode = m
        self.help.set(HELP[m])
        for k, b in self.pick_btns.items():
            b.state(["pressed"] if k == m else ["!pressed"])

    def to_px(self, e):
        return self.canvas.canvasx(e.x) / self.zoom, self.canvas.canvasy(e.y) / self.zoom

    def click(self, e):
        if self.img is None:
            return
        x, y = self.to_px(e)
        if self.mode is None or self.mode == "group":           # grab a calibration cross to drag it
            near = [(k, ((p[1] - x) ** 2 + (p[2] - y) ** 2) ** 0.5 * self.zoom) for k, p in self.calib.points.items()]
            near = [kd for kd in near if kd[1] < 9]
            if near:
                self.drag = min(near, key=lambda kd: kd[1])[0]
                return
            hit = self.hit_point(x, y)                           # grab a data point to select / drag it
            if hit:
                self.select_point(*hit)
                self.drag = "point"
                return
            if self.mode is None:                                # click on empty figure: deselect
                self.select_point(None)
                return
        if self.mode in cd.AXIS_KEYS:
            k = self.mode
            self.set_xy(k, x, y)
            self.set_mode(None)
            if not self.val[k].get().strip():
                v = simpledialog.askstring(TITLE, f"Value at {k}:", parent=self)
                if v:
                    self.val[k].set(v.strip())
        elif self.mode == "group":
            g = self.current_group()
            if g:
                if self.is_hidden(g):                           # adding to a hidden group: show it again
                    self._set_hidden(g, False)
                self._src(g).append(None)                       # a point you added (not from the auto result)
                g.points.append((round(x, 2), round(y, 2)))
                self.refresh_groups(select=self.groups.index(g))
                self.select_point(g, len(g.points) - 1, redraw=False)
        self.redraw()

    def set_xy(self, k, x, y):
        self.px[k].set(f"{x:.2f}"); self.py[k].set(f"{y:.2f}")

    def drag_move(self, e):
        if self.drag == "point":
            s = self.selected()
            if s:
                g, i = s
                x, y = self.to_px(e)
                x, y = round(min(max(x, 0.0), self.img.width), 2), round(min(max(y, 0.0), self.img.height), 2)
                ox, oy = g.points[i]
                g.points[i] = (x, y)
                self.canvas.move("selpt", (x - ox) * self.zoom, (y - oy) * self.zoom)   # cheap: no full redraw
                self._show_sel_info()
                if g is self._pts_group and self.ptree.exists(str(i)):
                    self.ptree.item(str(i), values=(i + 1, f"{x:.2f}", f"{y:.2f}"))
            self.motion(e)
        elif self.drag:
            x, y = self.to_px(e)
            self.set_xy(self.drag, x, y)
            self.redraw()
            self.motion(e)

    def end_drag(self, e=None):
        if self.drag == "point":
            s = self.selected()
            if s:
                self.refresh_groups(select=self.groups.index(s[0]))
            self.redraw()
        self.drag = None

    # ------------------------------------------------------- point selection
    def hit_point(self, x, y, radius=HIT_RADIUS):
        """Nearest data point (any group) within `radius` screen pixels of image position (x, y): (group, index) or None."""
        best, best_d = None, (radius / self.zoom) ** 2
        for g in self.groups:
            if self.is_hidden(g):                                # hidden groups cannot be grabbed
                continue
            for i, (px, py) in enumerate(g.points):
                d = (px - x) ** 2 + (py - y) ** 2
                if d <= best_d:
                    best, best_d = (g, i), d
        return best

    def selected(self):
        """The selected point as (group, index), or None if nothing (valid) is selected."""
        if self.sel:
            g, i = self.sel
            if g in self.groups and 0 <= i < len(g.points):
                return self.sel
            self.sel = None
        return None

    def select_point(self, g, i=None, redraw=True):
        self.sel = None if g is None else (g, i)
        if self.selected():
            k = self.groups.index(g)
            self.glist.selection_clear(0, "end"); self.glist.selection_set(k); self.glist.see(k)
        self._show_sel_info()
        if self.selected() and self.sel[0] is not self._pts_group:
            self.refresh_points()                                # another group: show its points
        else:
            self._mark_row()
        if redraw:
            self.redraw()

    # ------------------------------------------------------------ points table
    def refresh_points(self):
        """Fill the table with the numbered points (pixel positions) of the selected group."""
        tree, g = self.ptree, self.current_group()
        tree.delete(*tree.get_children())
        self._pts_group = g
        if g is None:
            self.pts_title.set("Points: no group selected"); return
        for i, (x, y) in enumerate(g.points):
            tree.insert("", "end", iid=str(i), values=(i + 1, f"{x:.2f}", f"{y:.2f}"))
        self.pts_title.set(f"Points in {g.name} ({len(g.points)}): click a row to find the point")
        self._mark_row()

    def _mark_row(self):
        """Highlight the table row of the selected point (or no row)."""
        s, tree = self.selected(), self.ptree
        if s and s[0] is self._pts_group and tree.exists(str(s[1])):
            if tree.selection() != (str(s[1]),):
                tree.selection_set(str(s[1]))
            tree.see(str(s[1]))
        elif tree.selection():
            tree.selection_remove(*tree.selection())

    def on_point_row(self, e=None):
        sel, g = self.ptree.selection(), self._pts_group
        if not sel or g is None or g not in self.groups:
            return
        i = int(sel[0])
        if i >= len(g.points) or self.selected() == (g, i):
            return
        self.select_point(g, i)
        self._scroll_to(*g.points[i])

    def _scroll_to(self, x, y):
        """Scroll the figure so image point (x, y) is visible (centred if it was off screen)."""
        cv, z = self.canvas, self.zoom
        vx0, vy0 = cv.canvasx(0), cv.canvasy(0)
        cw, ch = cv.winfo_width(), cv.winfo_height()
        if vx0 + 20 <= x * z <= vx0 + cw - 20 and vy0 + 20 <= y * z <= vy0 + ch - 20:
            return
        W, H = self.img.width * z, self.img.height * z
        if W > cw:
            cv.xview_moveto(max(0.0, (x * z - cw / 2) / W))
        if H > ch:
            cv.yview_moveto(max(0.0, (y * z - ch / 2) / H))
        self._render_view(); self.redraw()

    def _show_sel_info(self):
        s = self.selected()
        if not s:
            self.sel_info.set("No point selected."); self.del_btn.state(["disabled"]); return
        g, i = s
        x, y = g.points[i]
        txt = f"{g.name} #{i + 1}: ({x:.1f}, {y:.1f}) px"
        c = self.sync()
        if c:
            try:
                vx, vy = c.convert(x, y)
                txt += f" → ({vx:.4g}, {vy:.4g})"
            except Exception:
                pass
        self.sel_info.set(txt); self.del_btn.state(["!disabled"])

    def delete_selected(self):
        s = self.selected()
        if not s:
            return
        g, i = s
        g.points.pop(i)
        self._src(g, len(g.points) + 1).pop(i)
        self.sel = None
        self.refresh_groups(select=self.groups.index(g))
        self._show_sel_info()
        self.redraw()
        self.status.set(f"Deleted point {i + 1} of {g.name} ({len(g.points)} left).")

    def on_leave(self, e=None):
        self.canvas.delete("cur")
        self.cursor_px.set("x = —     y = —")

    def open_results(self):
        f = filedialog.askopenfilename(parent=self, title="Open saved digitizer results",
                                       filetypes=[("Digitizer results", "*.xlsx *.csv *.json"), ("All files", "*.*")])
        if not f:
            return
        panel = 1
        panels = cd.json_panels(f) if f.lower().endswith(".json") else []
        if len(panels) > 1:                                           # figure description with several panels
            panel = simpledialog.askinteger(TITLE, "This figure has several panels:\n\n" +
                                            "\n".join(f"  {k}: {t}" for k, t in enumerate(panels, 1)) +
                                            "\n\nPanel to load:", parent=self, minvalue=1, maxvalue=len(panels),
                                            initialvalue=1)
            if panel is None:
                return
        try:
            d = cd.load_results(f, panel=panel)
        except Exception as e:
            messagebox.showerror(TITLE, f"Could not read {Path(f).name}:\n{e}", parent=self); return
        src = self._find_source(Path(f), d.source)
        if src is None:
            messagebox.showinfo(TITLE, f"Locate the original figure file: {d.source or Path(f).stem}", parent=self)
            g = filedialog.askopenfilename(parent=self, title=f"Locate {d.source or 'the figure'}",
                                           initialdir=str(Path(f).parent),
                                           filetypes=[("PDF or image", "*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp")])
            if not g:
                return
            src = Path(g)
        self.open_path(src)
        if d.page > 1 and d.page <= self.n_pages:
            self.page_var.set(d.page); self.load_page(d.page - 1)
        if d.crop and src.suffix.lower() == ".pdf":                   # results of one figure: show that figure
            self.show_figure(CropFigure(d.figure or "figure", d.page - 1, tuple(d.crop), "figure"))
            self._update_fig_box()
        self.load_digitization(d)
        self.status.set(f"Loaded {Path(f).name}: edit the calibration or points, then save again.")

    def _find_source(self, results, source):
        """The figure file next to a results file: the name it records (with or without an extension), else a file
        with the results file's own name (lin_basic.json -> lin_basic.png). None if not found."""
        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pdf")
        names = []
        if source:
            names.append(Path(source).name)
            if not Path(source).suffix:
                names += [Path(source).name + e for e in exts]
        names += [results.stem + e for e in exts]
        for n in names:
            p = results.parent / n
            if p.is_file():
                return p
        if self.path and self.path.is_file() and (self.path.name == source or self.path.stem == Path(source).stem
                                                  or self.path.stem == results.stem):
            return self.path                                             # the figure already open
        return None

    def right_click(self, e):
        """Remove the data point under the cursor (any group)."""
        if self.img is None:
            return
        hit = self.hit_point(*self.to_px(e), radius=HIT_RADIUS + 2)
        if hit:
            self.sel = hit
            self.delete_selected()

    def draw_cursor_label(self, e, x, y):
        """Small "x, y px" tag that follows the cursor on the figure."""
        cv = self.canvas
        cv.delete("cur")
        if not (0 <= x <= self.img.width and 0 <= y <= self.img.height):
            return
        cx, cy = cv.canvasx(e.x), cv.canvasy(e.y)
        left = e.x > cv.winfo_width() - 150                      # flip near the right / bottom edge
        up = e.y > cv.winfo_height() - 40
        t = cv.create_text(cx + (-14 if left else 14), cy + (-14 if up else 16), text=f"{x:.1f}, {y:.1f} px",
                           anchor=("s" if up else "n") + ("e" if left else "w"),
                           font=("Consolas", 9), fill="#000", tags="cur")
        b = cv.bbox(t)
        if b:
            r = cv.create_rectangle(b[0] - 3, b[1] - 1, b[2] + 3, b[3] + 1, fill="#ffffe0", outline="#888", tags="cur")
            cv.tag_lower(r, t)
        cv.tag_raise("cur")

    def motion(self, e):
        if self.img is None:
            return
        x, y = self.to_px(e)
        self.update_loupe(x, y)
        self.draw_cursor_label(e, x, y)
        self.cursor_px.set(f"x = {x:8.1f} px   y = {y:8.1f} px")
        grab = self.drag or (self.mode in (None, "group") and self.hit_point(x, y))   # hint: a point can be grabbed
        self.canvas.configure(cursor="fleur" if grab else "crosshair")
        txt = f"pixel ({x:7.1f}, {y:7.1f})"
        c = self.sync()
        if c:
            try:
                vx, vy = c.convert(x, y)
                txt += f"   →   x = {vx:.5g} {c.unit_x}   y = {vy:.5g} {c.unit_y}"
            except Exception:
                pass
        self.cursor.set(txt)

    def current_group(self):
        s = self.glist.curselection()
        return self.groups[s[0]] if s and s[0] < len(self.groups) else None

    def refresh_groups(self, select=None):
        self.glist.delete(0, "end")
        for i, g in enumerate(self.groups):
            hid = self.is_hidden(g)
            self.glist.insert("end", f"{'○' if hid else '●'} group{i + 1}: {g.name}  ({len(g.points)} pts)"
                                     + ("  [hidden]" if hid else ""))
            self.glist.itemconfigure(i, foreground="#999999" if hid else self.color_of(g))
        if select is not None and self.groups:
            self.glist.selection_clear(0, "end"); self.glist.selection_set(select); self.glist.see(select)
        self.refresh_points()
        self._update_hide_btn()

    @staticmethod
    def _src(g, n=None):
        """g.src (auto-result origin per point), padded with None to n entries (default: the number of points)."""
        n = len(g.points) if n is None else n
        g.src = list(g.src[:n]) + [None] * max(0, n - len(g.src))
        return g.src

    def is_hidden(self, g):
        return id(g) in self._hidden

    def _set_hidden(self, g, hide):
        (self._hidden.add if hide else self._hidden.discard)(id(g))
        s = self.selected()
        if hide and s and s[0] is g:                              # a hidden point cannot stay selected
            self.sel = None
            self._show_sel_info()

    def toggle_group(self):
        """Hide / show the selected group on the figure (it stays in the list and in saved files)."""
        g = self.current_group()
        if g is None:
            return
        self._set_hidden(g, not self.is_hidden(g))
        self.refresh_groups(select=self.groups.index(g))
        self.redraw()
        self.status.set(f"{g.name} {'hidden' if self.is_hidden(g) else 'shown'}.")

    def show_only(self, keep):
        """Show every group (keep=None) or only `keep`."""
        for g in self.groups:
            self._set_hidden(g, keep is not None and g is not keep)
        sel = self.groups.index(keep) if keep in self.groups else (self.glist.curselection() or [None])[0]
        self.refresh_groups(select=sel)
        self.redraw()

    def _update_hide_btn(self):
        g = self.current_group()
        if g is None:
            self.hide_btn.configure(text="Hide"); self.hide_btn.state(["disabled"])
        else:
            self.hide_btn.configure(text="Show" if self.is_hidden(g) else "Hide"); self.hide_btn.state(["!disabled"])

    def color_of(self, g):
        """A group's colour: given once (next unused colour) and kept when the group is moved in the list."""
        c = self._colors.get(id(g))
        if c is None or not any(h is g for h in self.groups):
            used = {self._colors.get(id(h)) for h in self.groups if h is not g}
            c = next((k for k in COLORS if k not in used), COLORS[len(self._colors) % len(COLORS)])
            self._colors[id(g)] = c
        return c

    def move_group_to(self, i, j):
        """Move group i to position j (order of the list = order in the saved files: group1, group2, ...)."""
        if not (0 <= i < len(self.groups)) or not (0 <= j < len(self.groups)) or i == j:
            return
        g = self.groups.pop(i)
        self.groups.insert(j, g)
        self.refresh_groups(select=j)
        self.redraw()
        self.status.set(f"Moved {g.name} to position {j + 1}.")

    def move_group(self, delta):
        s = self.glist.curselection()
        if s:
            self.move_group_to(s[0], s[0] + delta)

    def drag_group(self, e):
        s = self.glist.curselection()
        if not s:
            return
        j = self.glist.nearest(e.y)
        if j != s[0]:
            self.move_group_to(s[0], j)

    def new_group(self):
        name = simpledialog.askstring(TITLE, "Group name (e.g. legend label):", parent=self,
                                      initialvalue=f"group{len(self.groups) + 1}")
        if name is None:
            return
        self.groups.append(cd.Group(name.strip() or f"group{len(self.groups) + 1}"))
        self.refresh_groups(select=len(self.groups) - 1)
        self.set_mode("group")

    def rename_group(self):
        g = self.current_group()
        if g:
            n = simpledialog.askstring(TITLE, "New name:", initialvalue=g.name, parent=self)
            if n:
                g.name = n.strip(); self.refresh_groups(select=self.groups.index(g))

    def delete_group(self):
        g = self.current_group()
        if g and messagebox.askyesno(TITLE, f"Delete group '{g.name}' ({len(g.points)} points)?", parent=self):
            self.groups.remove(g); self.refresh_groups(select=0 if self.groups else None)
            self._show_sel_info(); self.redraw()

    def undo_point(self):
        g = self.current_group()
        if g and g.points:
            g.points.pop(); self._src(g, len(g.points) + 1).pop(); self.refresh_groups(select=self.groups.index(g)); self._show_sel_info(); self.redraw()

    def clear(self, confirm=True):
        if confirm and (self.groups or self.calib.points) and \
                not messagebox.askyesno(TITLE, "Clear calibration and all groups?", parent=self):
            return
        self.calib, self.groups, self.label, self.notes = cd.Calibration(), [], "", ""
        self._colors, self._hidden = {}, set()
        self.auto_result = None
        self.sel = None
        for k in cd.AXIS_KEYS:
            self.val[k].set(""); self.px[k].set(""); self.py[k].set("")
        self.unit_x.set(""); self.unit_y.set(""); self.log_x.set(False); self.log_y.set(False); self.titles.set("")
        self.refresh_groups(); self.set_mode(None); self._show_sel_info(); self.redraw()

    # ------------------------------------------------------------ calibration
    def sync(self):
        """Copy the entry fields into the calibration; return it if complete and valid, else None."""
        c = self.calib
        c.unit_x, c.unit_y, c.log_x, c.log_y = self.unit_x.get().strip(), self.unit_y.get().strip(), self.log_x.get(), self.log_y.get()
        for k in cd.AXIS_KEYS:
            try:
                x, y = float(self.px[k].get()), float(self.py[k].get())
            except ValueError:
                c.points.pop(k, None)                            # no valid pixel position yet
                continue
            try:
                v = float(self.val[k].get().replace(",", ""))
            except ValueError:
                v = None
            c.points[k] = [v, x, y]
        if c.missing():
            self.pu.set("pixel units: — (set all four calibration points and values)")
            return None
        try:
            self.pu.set(f"pixel_unit_x = {c.pixel_unit_x():.6g}{' (log10)' if c.log_x else ''}    "
                        f"pixel_unit_y = {c.pixel_unit_y():.6g}{' (log10)' if c.log_y else ''}")
            return c
        except ValueError as e:
            self.pu.set(f"pixel units: {e}")
            return None

    def redraw(self):
        cv, z = self.canvas, self.zoom
        cv.delete("ov")
        self.sync()
        for k, (v, x, y) in self.calib.points.items():
            X, Y = x * z, y * z
            cv.create_line(X - 9, Y, X + 9, Y, fill="#e60000", width=2, tags="ov")
            cv.create_line(X, Y - 9, X, Y + 9, fill="#e60000", width=2, tags="ov")
            right = X > self.img.width * z - 60
            cv.create_text(X - 6 if right else X + 6, Y - 12 if k.endswith("x") else Y + 12, text=k, fill="#e60000",
                           anchor="e" if right else "w", font=("Segoe UI", 9, "bold"), tags="ov")
        sel, s = self.current_group(), self.selected()
        for i, g in enumerate(self.groups):
            if self.is_hidden(g):
                continue
            col = self.color_of(g)
            r = (3.5 if g is sel else 2.5) if len(g.points) < 150 else (2 if g is sel else 1.4)
            skip = s[1] if s and s[0] is g else -1               # the selected point is drawn below
            for j, (x, y) in enumerate(g.points):
                if j != skip:
                    cv.create_oval(x * z - r, y * z - r, x * z + r, y * z + r, fill=col, outline=col, tags="ov")
        if s:                                                    # selected point: bigger dot + black/white ring
            g, i = s
            x, y = g.points[i]; X, Y = x * z, y * z
            col = self.color_of(g)
            R = 6                                                # enlarged dot (group dots are 1.4-3.5)
            cv.create_oval(X - R, Y - R, X + R, Y + R, fill=col, outline="white", width=1.5, tags=("ov", "selpt"))
            cv.create_oval(X - R - 4, Y - R - 4, X + R + 4, Y + R + 4, outline="black", width=2, tags=("ov", "selpt"))
            cv.create_oval(X - R - 6, Y - R - 6, X + R + 6, Y + R + 6, outline="white", width=1, tags=("ov", "selpt"))
        cv.tag_raise("cur")

    # ------------------------------------------------------------------- save
    def save(self, kind):
        if self.img is None:
            return
        c = self.sync()
        if c is None:
            messagebox.showwarning(TITLE, "Set all four calibration points (Pick + value) first.", parent=self); return
        if not any(g.points for g in self.groups):
            messagebox.showwarning(TITLE, "Add at least one group with data points.", parent=self); return
        label = self.label or simpledialog.askstring(TITLE, "Figure label (e.g. Fig. 2):", parent=self) or "figure"
        self.label = label
        fig = self.crop_fig
        d = cd.Digitization(source=self.path.name, page=self.page + 1, label=label, calib=c,
                            groups=[g for g in self.groups if g.points], notes=self.notes or "Digitized by clicking.",
                            auto=self.auto_result, crop=tuple(fig.box) if fig else None, figure=fig.name if fig else "")
        if self.auto_result is not None and fig is not None:          # the auto version is in the same figure
            self.auto_result.crop, self.auto_result.figure = tuple(fig.box), fig.name
        safe = "".join(ch if ch.isalnum() else "_" for ch in label).strip("_")
        f = filedialog.asksaveasfilename(parent=self, title=f"Save digitized figure as .{kind}",
                                         initialdir=str(self.path.parent),
                                         initialfile=(f"{self.path.stem}_{fig.name}_digitized.{kind}" if fig else
                                                      f"{self.path.stem}_p{self.page + 1}_{safe}_digitized.{kind}"),
                                         defaultextension=f".{kind}", filetypes=[(kind.upper(), f"*.{kind}")])
        if not f:
            return
        try:
            {"xlsx": cd.export_xlsx, "csv": cd.export_csv, "json": cd.export_json}[kind](d, f)
        except PermissionError:
            messagebox.showerror(TITLE, f"Could not write:\n{f}\n\nClose the file if it is open in Excel and try again.",
                                 parent=self); return
        except ValueError as e:
            messagebox.showerror(TITLE, str(e), parent=self); return
        if self.auto_result is None:
            self.status.set(f"Saved {f}")
        else:
            self.status.set(f"Saved {f}: annotated version" + {"xlsx": " + 'auto' sheet", "json": " + auto_digitized section",
                                                               "csv": f" + {cd.auto_csv_path(f).name}"}[kind])
        if kind != "json" and messagebox.askyesno(TITLE, f"Saved:\n{f}\n\nOpen it now?", parent=self):
            try:
                import extract_zeng2010_gui as main_gui
                main_gui.open_path(f)
            except ImportError:
                import os, subprocess
                (os.startfile(f) if sys.platform == "win32" else subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", f]))


if __name__ == "__main__":
    root = tk.Tk(); root.withdraw()
    w = DigitizerWindow(root, sys.argv[1] if len(sys.argv) > 1 else None)
    w.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
