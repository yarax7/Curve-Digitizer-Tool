#!/usr/bin/env python3
"""
figure_extractor.py
-------------------
Finds figures in a PDF with the DocLayout-YOLO layout model (the "extract kit" script), for the curve digitizer.

  detect_figures(pdf_path)   ->  [Figure(name, page, box, label, conf), ...]   (nothing is written to disk)
      page  = 0-based page index
      box   = (x0, y0, x1, y1) in pixels of the page rendered at out_dpi (default 144 dpi, the digitizer's page
              resolution), with the caption strip below the figure included, as in the original script

Run on its own it does what the original script did (saves the crops as PNGs):
  python figure_extractor.py paper.pdf            -> extracted_figures/paper/paper_p4_fig8.png, ...

Needs:  pip install doclayout-yolo pymupdf torch huggingface_hub
(the model weights, ~40 MB, are downloaded from Hugging Face the first time and cached).
"""
import os
import sys
from dataclasses import dataclass

DETECT_DPI = 200                                  # resolution the layout model sees (as in the original script)
KEEP_LABELS = ("figure", "picture", "table", "illustration")
REPO, WEIGHTS = "juliozhao/DocLayout-YOLO-DocStructBench", "doclayout_yolo_docstructbench_imgsz1024.pt"

_MODEL = None                                     # loaded once per session (slow)


@dataclass
class Figure:
    name: str                                     # "p4_fig8": page 4, 8th figure in the document (0-based, as the script)
    page: int                                     # 0-based page index
    box: tuple                                    # (x0, y0, x1, y1) at out_dpi, caption strip included
    label: str                                    # layout class: figure / table / ...
    conf: float


def available():
    """True if the layout model's packages are installed (does not load anything)."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("doclayout_yolo", "torch", "huggingface_hub"))


def missing_message():
    return ("Figure extraction needs the DocLayout-YOLO packages:\n"
            "  pip install doclayout-yolo pymupdf torch huggingface_hub")


def _device():
    import torch
    if torch.backends.mps.is_available():          # Mac (Metal GPU)
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _model():
    global _MODEL
    if _MODEL is None:
        from huggingface_hub import hf_hub_download
        from doclayout_yolo import YOLOv10
        _MODEL = YOLOv10(hf_hub_download(repo_id=REPO, filename=WEIGHTS))
    return _MODEL


def render_page(pdf_path, page_index, dpi):
    """RGB PIL image of one page (PyMuPDF if installed, else pdfplumber)."""
    from PIL import Image
    try:
        import fitz
        with fitz.open(pdf_path) as doc:
            pix = doc[page_index].get_pixmap(dpi=dpi)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    except ImportError:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            return pdf.pages[page_index].to_image(resolution=dpi).original.convert("RGB")


def page_count(pdf_path):
    try:
        import fitz
        with fitz.open(pdf_path) as doc:
            return len(doc)
    except ImportError:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            return len(pdf.pages)


def _caption_box(x1, y1, x2, y2, img_height):
    """The original script's crop: the detected box plus a strip below it for the caption."""
    pad = max(int((y2 - y1) * 0.2), 80)
    return x1, y1, x2, min(y2 + pad, img_height)


def detect_figures(pdf_path, out_dpi=144, conf=0.25, progress=None, cancel=None, keep=KEEP_LABELS):
    """Figures on every page, in page order. progress(page_no, n_pages) is called after each page; cancel() -> True
    stops early (returns what was found so far)."""
    model, device = _model(), _device()
    n_pages = page_count(pdf_path)
    k = out_dpi / DETECT_DPI
    figs, count = [], 0
    for p in range(n_pages):
        if cancel and cancel():
            break
        img = render_page(pdf_path, p, DETECT_DPI)
        results = model.predict(img, device=device, imgsz=1024, conf=conf, verbose=False)
        found = []
        for result in results:
            for box in result.boxes:
                label = model.names[int(box.cls[0])].lower()
                if label in keep:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    found.append((_caption_box(x1, y1, x2, y2, img.height), label, float(box.conf[0])))
        for (x1, y1, x2, y2), label, c in found:          # same order and numbering as the original script
            figs.append(Figure(f"p{p + 1}_fig{count}", p, (round(x1 * k), round(y1 * k), round(x2 * k), round(y2 * k)),
                               label, c))
            count += 1
        if progress:
            progress(p + 1, n_pages)
    return figs


def main(pdf_path):
    """The original script: save every figure crop (200 dpi, caption strip included) as a PNG."""
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    out_dir = os.path.join("extracted_figures", base)
    os.makedirs(out_dir, exist_ok=True)
    figs = detect_figures(pdf_path, out_dpi=DETECT_DPI)
    pages = {}
    for f in figs:
        img = pages.get(f.page) or pages.setdefault(f.page, render_page(pdf_path, f.page, DETECT_DPI))
        path = os.path.join(out_dir, f"{base}_{f.name}.png")
        img.crop(f.box).save(path)
        print(f"Saved: {path}")
    print(f"\nDone! Saved {len(figs)} figure(s) strictly matching figures.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "zeng2010.pdf")
