#!/usr/bin/env python3
"""
curve_digitizer_gui.py
----------------------
Window for digitizing curve figures and saving them in the calibration layout
(min-x / min-y / max-x / max-y, physical units, pixel units, groups, conversions).

  Open…            a PDF (any page) or an image (PNG/JPG/TIF…)
  Auto-digitize    vector plots in a PDF (found by their axis numbers, no caption needed): exact; otherwise
                   (PNG/JPG/scans, or a PDF page whose figure is a picture) the plot frame, log/linear axes
                   and curves/markers are found by image analysis and axis numbers by OCR if installed
                   (pip install rapidocr-onnxruntime, or pytesseract + the tesseract program); any value
                   OCR could not read is left blank for you to type
  Manual           1. click "Pick" next to min-x / max-x / min-y / max-y, click that tick on the figure,
                      type its value
                   2. "New group", then click data points (right-click removes the nearest point)
  Save .xlsx…      Excel sheet with live formulas for pixel units and conversions
  Save .csv…       same table with numbers
  Save .json…      same data in the storage_example.json layout (pixel + converted points per group)
  Open results…    reload a saved .xlsx/.csv, change min/max values or pixel positions, save again
  Calibration      value, x (px) and y (px) of min-x / min-y / max-x / max-y are all editable;
                   a red cross can also be dragged on the figure
  Edit points      click any data point (from any group) to select it (ringed); drag it to move it;
                   Delete / Backspace or "Delete point" removes the selected point; right-click removes
                   the point under the cursor; Esc deselects. The cursor position (px) is shown next to the
                   cursor, in the side panel and in the status bar.

Zoom: Ctrl/⌘ + mouse wheel (zooms at the cursor), + / − keys, 0 = fit, 1 = 100%, or the − + Fit 100% buttons.
Pan: Shift + drag, arrow keys, plain wheel (vertical), scrollbars. The Magnifier panel shows the real pixels around the cursor.
Pixel origin (0,0) = top-left corner; PDF pages are rendered at 144 dpi.
Run on its own:  python curve_digitizer_gui.py [file]   or from the main app ("Curve digitizer…").
"""
import queue, sys, threading, traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curve_digitizer as cd                         # noqa: E402

TITLE = "Curve digitizer"
COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
HELP = {None: "Click a data point to select it, drag it to move it, press Delete to remove it. "
              "Pick a calibration point or a group to add new points.",
        "group": "Click empty space to add a point to the selected group. Click an existing point to select / drag it; "
                 "Delete removes the selected point, right-click removes the point under the cursor.",
        **{k: f"Click the {k} tick on the figure, then type its value." for k in cd.AXIS_KEYS}}


ZOOM_MIN, ZOOM_MAX = 0.05, 32.0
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
        self.cursor_px = tk.StringVar(value="x = —     y = —")
        self._render_job, self.loupe_photo, self.zoom_var = None, None, tk.StringVar(value="")
        self.unit_x, self.unit_y = tk.StringVar(), tk.StringVar()
        self.log_x, self.log_y = tk.BooleanVar(), tk.BooleanVar()
        self.page_var, self.fig_var = tk.IntVar(value=1), tk.StringVar()
        self.status, self.cursor = tk.StringVar(value="Open a PDF or an image."), tk.StringVar()
        self.figs, self.fig_names, self.scan_errors = [], [], []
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
        self.fig_box = ttk.Combobox(top, textvariable=self.fig_var, width=22, state="readonly")
        self.fig_box.pack(side="left", padx=4)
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
        for k, (dx, dy) in (("<Left>", (-1, 0)), ("<Right>", (1, 0)), ("<Up>", (0, -1)), ("<Down>", (0, 1))):
            self.canvas.bind(k, lambda e, dx=dx, dy=dy: (self.canvas.xview_scroll(dx * 3, "units") if dx else self.canvas.yview_scroll(dy * 3, "units")))

        side = ttk.Frame(body, width=360); body.add(side, weight=1)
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
        self.pu = tk.StringVar(value="pixel units: —")
        ttk.Label(cal, textvariable=self.pu, foreground="#555").grid(row=7, column=0, columnspan=4, sticky="w", padx=4, pady=4)

        grp = ttk.LabelFrame(side, text="2  Data groups"); grp.pack(fill="both", expand=True, pady=(0, 8))
        self.glist = tk.Listbox(grp, height=8, exportselection=False, activestyle="none")
        self.glist.pack(fill="both", expand=True, padx=4, pady=4)
        self.glist.bind("<<ListboxSelect>>", lambda e: (self.set_mode("group") if self.groups else None, self.redraw()))
        gb = ttk.Frame(grp); gb.pack(fill="x", padx=4, pady=(0, 4))
        for t, f in (("New", self.new_group), ("Rename", self.rename_group), ("Delete", self.delete_group),
                     ("Undo point", self.undo_point)):
            ttk.Button(gb, text=t, command=f).pack(side="left", padx=(0, 4))
        ttk.Button(gb, text="Clear all", command=self.clear).pack(side="right")
        pb = ttk.Frame(grp); pb.pack(fill="x", padx=4, pady=(0, 4))
        self.del_btn = ttk.Button(pb, text="Delete point", command=self.delete_selected)
        self.del_btn.pack(side="left"); self.del_btn.state(["disabled"])
        self.sel_info = tk.StringVar(value="No point selected.")
        ttk.Label(pb, textvariable=self.sel_info, foreground="#555").pack(side="left", padx=6)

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
        self.page_spin.configure(to=self.n_pages)
        self.page_var.set(1)
        self.title(f"{TITLE} — {self.path.name}")
        self.figs, self.fig_names, self.scan_errors = [], [], []
        self.load_page(0)
        self.fig_box.configure(values=[]); self.fig_var.set("")
        if self.path.suffix.lower() == ".pdf":
            self.status.set("Looking for plots in the PDF…")
            self.auto_btn.state(["disabled"])
            threading.Thread(target=self._scan, daemon=True).start()
            self.after(150, self._poll)
        else:
            self.status.set("Image opened: press Auto-digitize (image analysis" + (" + OCR" if cd.ocr_available() else ", no OCR installed: you will type the axis values") + ") or digitize by clicking.")

    def _scan(self):
        errs = []
        try:
            figs = cd.find_vector_figures(self.path, errors=errs)
        except Exception:
            figs, errs = [], errs + [traceback.format_exc(limit=3)]
        if errs:
            print("curve digitizer: problems while scanning", self.path, *errs, sep="\n  ", file=sys.stderr)
        self.q.put(("figs", (figs, errs)))

    def _poll(self):
        try:
            kind, data = self.q.get_nowait()
        except queue.Empty:
            self.after(150, self._poll); return
        self.auto_btn.state(["!disabled"]); self.config(cursor="")
        if kind == "figs":
            self.figs, self.scan_errors = data
            names = self.fig_names = [f"{cd.figure_label(n)}  (page {i + 1})" for n, i in self.figs]
            self.fig_box.configure(values=names)
            if names:
                self._select_fig_for_page()
                self.status.set(f"{len(names)} plot(s) can be digitized automatically — pick one and press Auto-digitize; "
                                "any other figure can be digitized by clicking.")
            elif self.scan_errors:
                self.status.set("Vector plot search failed (" + self.scan_errors[0] + ") — Auto-digitize will use image analysis.")
            else:
                self.status.set("No vector plots in this PDF — Auto-digitize will analyse the page image instead.")
        elif kind == "auto":
            self.load_digitization(data)
        elif kind == "error":
            self.status.set("Auto-digitize failed.")
            messagebox.showerror(TITLE, data, parent=self)

    def load_page(self, idx):
        self.page = idx
        self.img = cd.load_page_image(self.path, idx)
        self.clear(confirm=False)
        self.fit()
        self.status.set(f"{self.path.name} — page {idx + 1} of {self.n_pages}  ({self.img.width} × {self.img.height} px)")

    def change_page(self):
        if not self.path:
            return
        p = max(1, min(self.n_pages, self.page_var.get())) - 1
        if p != self.page:
            self.load_page(p)
            self._select_fig_for_page()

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
        else:
            self.canvas.yview_scroll(-d * 2, "units")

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
            col = COLORS[i % len(COLORS)]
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
    def _select_fig_for_page(self):
        """Select the first automatically readable figure on the page being shown (else keep the current choice)."""
        names = self.fig_names
        for k, (n, i) in enumerate(self.figs):
            if i == self.page and k < len(names):
                self.fig_var.set(names[k]); return
        if self.figs and self.fig_box.current() < 0 and names:
            self.fig_var.set(names[0])

    def on_fig_selected(self):
        k = self.fig_box.current()
        if 0 <= k < len(self.figs) and self.figs[k][1] != self.page:
            self.page_var.set(self.figs[k][1] + 1); self.load_page(self.figs[k][1])

    def auto(self):
        if self.img is None:
            messagebox.showinfo(TITLE, "Open a PDF first.", parent=self); return
        if self.path.suffix.lower() != ".pdf" or not self.figs:      # picture: analyse the pixels
            self.status.set("Analysing the image…"); self.config(cursor="watch")
            self.auto_btn.state(["disabled"])
            img, label, src, page = self.img.copy(), self.label or "Figure", self.path.name, self.page + 1

            def work_raster():
                try:
                    self.q.put(("auto", cd.auto_digitize_raster(img, label, src, page)))
                except Exception as e:
                    self.q.put(("error", f"{e}\n\n{traceback.format_exc(limit=2)}"))
            threading.Thread(target=work_raster, daemon=True).start()
            self.after(150, self._poll)
            return
        k = self.fig_box.current()
        if not 0 <= k < len(self.figs):                       # nothing chosen: use the first plot on this page
            self._select_fig_for_page(); k = max(self.fig_box.current(), 0)
            self.fig_var.set(self.fig_names[k])
        n, i = self.figs[k]
        if i != self.page:
            self.page_var.set(i + 1); self.load_page(i)
        self.status.set(f"Digitizing {cd.figure_label(n)}…"); self.config(cursor="watch")
        self.auto_btn.state(["disabled"])

        def work():
            try:
                self.q.put(("auto", cd.auto_digitize(self.path, i, n)))
            except Exception as e:
                self.q.put(("error", f"{e}\n\n{traceback.format_exc(limit=2)}"))
        threading.Thread(target=work, daemon=True).start()
        self.after(150, self._poll)

    def load_digitization(self, d):
        c = d.calib
        self.calib, self.groups, self.label, self.notes = c, d.groups, d.label, d.notes
        self.sel = None
        for k in cd.AXIS_KEYS:
            v, x, y = c.points[k]
            self.val[k].set("" if v is None else f"{v:g}"); self.set_xy(k, x, y)
        self.unit_x.set(c.unit_x); self.unit_y.set(c.unit_y)
        self.log_x.set(c.log_x); self.log_y.set(c.log_y)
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
                                       + ("" if cd.ocr_available() else "\n\nInstall an OCR engine to have them read for you: "
                                          "pip install rapidocr-onnxruntime")
                                       + "".join(f"\n\n{n.strip()}" for n in d.notes.split(". ")
                                                 if "OCR" in n or "tick spacing" in n), parent=self)
        else:
            self.status.set(f"{d.label}: {sum(len(g.points) for g in self.groups)} points in {len(self.groups)} group(s). "
                            "Check the overlay and the axis values/units, then save.")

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
        if redraw:
            self.redraw()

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
        try:
            d = cd.load_results(f)
        except Exception as e:
            messagebox.showerror(TITLE, f"Could not read {Path(f).name}:\n{e}", parent=self); return
        src = Path(f).parent / d.source
        if not src.is_file() and self.path and self.path.name == d.source:
            src = self.path
        if not src.is_file():
            messagebox.showinfo(TITLE, f"Locate the original figure file: {d.source}", parent=self)
            g = filedialog.askopenfilename(parent=self, title=f"Locate {d.source}",
                                           filetypes=[("PDF or image", "*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp")])
            if not g:
                return
            src = Path(g)
        self.open_path(src)
        if d.page > 1 and d.page <= self.n_pages:
            self.page_var.set(d.page); self.load_page(d.page - 1)
        self.load_digitization(d)
        self.status.set(f"Loaded {Path(f).name}: edit the calibration or points, then save again.")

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
            self.glist.insert("end", f"group{i + 1}: {g.name}  ({len(g.points)} pts)")
            self.glist.itemconfigure(i, foreground=COLORS[i % len(COLORS)])
        if select is not None and self.groups:
            self.glist.selection_clear(0, "end"); self.glist.selection_set(select); self.glist.see(select)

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
            g.points.pop(); self.refresh_groups(select=self.groups.index(g)); self._show_sel_info(); self.redraw()

    def clear(self, confirm=True):
        if confirm and (self.groups or self.calib.points) and \
                not messagebox.askyesno(TITLE, "Clear calibration and all groups?", parent=self):
            return
        self.calib, self.groups, self.label, self.notes = cd.Calibration(), [], "", ""
        self.sel = None
        for k in cd.AXIS_KEYS:
            self.val[k].set(""); self.px[k].set(""); self.py[k].set("")
        self.unit_x.set(""); self.unit_y.set(""); self.log_x.set(False); self.log_y.set(False)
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
            col = COLORS[i % len(COLORS)]
            r = (3.5 if g is sel else 2.5) if len(g.points) < 150 else (2 if g is sel else 1.4)
            skip = s[1] if s and s[0] is g else -1               # the selected point is drawn below
            for j, (x, y) in enumerate(g.points):
                if j != skip:
                    cv.create_oval(x * z - r, y * z - r, x * z + r, y * z + r, fill=col, outline=col, tags="ov")
        if s:                                                    # selected point: bigger dot + black/white ring
            g, i = s
            x, y = g.points[i]; X, Y = x * z, y * z
            col = COLORS[self.groups.index(g) % len(COLORS)]
            cv.create_oval(X - 4.5, Y - 4.5, X + 4.5, Y + 4.5, fill=col, outline="white", width=1.5, tags=("ov", "selpt"))
            cv.create_oval(X - 9, Y - 9, X + 9, Y + 9, outline="black", width=2, tags=("ov", "selpt"))
            cv.create_oval(X - 11, Y - 11, X + 11, Y + 11, outline="white", width=1, tags=("ov", "selpt"))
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
        d = cd.Digitization(source=self.path.name, page=self.page + 1, label=label, calib=c,
                            groups=[g for g in self.groups if g.points], notes=self.notes or "Digitized by clicking.")
        safe = "".join(ch if ch.isalnum() else "_" for ch in label).strip("_")
        f = filedialog.asksaveasfilename(parent=self, title=f"Save digitized figure as .{kind}",
                                         initialdir=str(self.path.parent),
                                         initialfile=f"{self.path.stem}_p{self.page + 1}_{safe}_digitized.{kind}",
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
        self.status.set(f"Saved {f}")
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
