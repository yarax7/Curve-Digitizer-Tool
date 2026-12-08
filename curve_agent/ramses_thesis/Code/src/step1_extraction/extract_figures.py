"""Step 1a: detect figures in PDFs, refine their boxes, crop them.

Usage (from Code/):
    python -m src.step1_extraction.extract_figures --all
    python -m src.step1_extraction.extract_figures --paper 2202.13945
"""
import argparse
import os

import pymupdf
from PIL import Image, ImageDraw

from src.common import paths

DPI = 200
FIGURE_LABELS = ["Figure", "Picture", "Diagram"]
FORBIDDEN_LABELS = ["Caption", "Text", "Header", "Footer", "Page-header", "Page-footer"]


def is_valid_figure(box, min_width=50, min_height=50):
    """Filters out tiny artifacts like footer lines."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    return w >= min_width and h >= min_height


def get_overlap_ratio(inner_box, outer_box):
    """Calculates how much of a text line sits inside a layout block."""
    ix1 = max(inner_box[0], outer_box[0])
    iy1 = max(inner_box[1], outer_box[1])
    ix2 = min(inner_box[2], outer_box[2])
    iy2 = min(inner_box[3], outer_box[3])

    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0

    overlap_area = (ix2 - ix1) * (iy2 - iy1)
    inner_area = (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1])

    if inner_area == 0:
        return 0.0
    return overlap_area / inner_area


def intersects(box1, box2, margin=5):
    """Checks if two boxes overlap or touch (with a tiny dynamic margin)."""
    x1 = max(box1[0] - margin, box2[0])
    y1 = max(box1[1] - margin, box2[1])
    x2 = min(box1[2] + margin, box2[2])
    y2 = min(box1[3] + margin, box2[3])
    return x1 < x2 and y1 < y2


def refine_figure_box(fig_box, text_lines, layout_bboxes):
    """
    Dynamically expands the figure box to consume cut-off text,
    WHILE avoiding Captions and Paragraph Text.
    """
    # 1. Define the "forbidden zones" we are not allowed to eat
    forbidden_boxes = [b.bbox for b in layout_bboxes if b.label in FORBIDDEN_LABELS]

    expanded = True
    current_fig_box = list(fig_box)

    # 2. Keep expanding until we've safely swallowed all attached text
    while expanded:
        expanded = False
        for t_line in text_lines:
            t_box = t_line.bbox

            # If the text line is inside a caption/paragraph, ignore it
            in_forbidden = any(get_overlap_ratio(t_box, fb) > 0.5 for fb in forbidden_boxes)
            if in_forbidden:
                continue

            # If the text line is being cut off by the figure box, expand to absorb it!
            if intersects(current_fig_box, t_box, margin=5):
                new_box = [
                    min(current_fig_box[0], t_box[0]),
                    min(current_fig_box[1], t_box[1]),
                    max(current_fig_box[2], t_box[2]),
                    max(current_fig_box[3], t_box[3]),
                ]
                if new_box != current_fig_box:
                    current_fig_box = new_box
                    expanded = True  # We grew, so loop again to see if we now touch more text

    return current_fig_box


def load_layout_models():
    # Imported lazily so `--help` and the other modules work without loading surya
    from surya.model.detection.model import load_model, load_processor
    from surya.settings import settings

    print("Loading Layout Models...")
    return {
        "det_model": load_model(),
        "det_processor": load_processor(),
        "layout_model": load_model(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT),
        "layout_processor": load_processor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT),
    }


def extract_and_crop_figures(paper_id, models):
    from surya.detection import batch_text_detection
    from surya.layout import batch_layout_detection

    pdf_file = paths.pdf_path(paper_id)
    if not os.path.exists(pdf_file):
        print(f"'{pdf_file}' not found, skipping.")
        return []

    fig_dir = paths.figures_dir(paper_id)
    ann_dir = paths.annotated_dir(paper_id)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)

    print(f"\n=== {paper_id} ===")
    doc = pymupdf.open(pdf_file)
    records = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=DPI)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        line_predictions = batch_text_detection([img], models["det_model"], models["det_processor"])
        layout_predictions = batch_layout_detection(
            [img], models["layout_model"], models["layout_processor"], line_predictions)[0]

        text_lines = line_predictions[0].bboxes
        layout_bboxes = layout_predictions.bboxes

        page_fig_count = 0
        draw = ImageDraw.Draw(img)

        for bbox_info in layout_bboxes:
            if bbox_info.label not in FIGURE_LABELS:
                continue
            raw_box = bbox_info.bbox
            if not is_valid_figure(raw_box):
                continue

            refined_box = refine_figure_box(raw_box, text_lines, layout_bboxes)

            # Clamp coordinates so we never crop outside the image
            safe_box = [
                max(0, refined_box[0]),
                max(0, refined_box[1]),
                min(img.width, refined_box[2]),
                min(img.height, refined_box[3]),
            ]

            page_fig_count += 1
            name = f"fig_p{page_num + 1}_{page_fig_count}.png"
            img.crop(safe_box).save(os.path.join(fig_dir, name))
            draw.rectangle(safe_box, outline="red", width=5)
            records.append({
                "file": name,
                "page": page_num + 1,
                "box_px": [round(v, 1) for v in safe_box],
                "raw_box_px": [round(v, 1) for v in raw_box],
                "dpi": DPI,
                "layout_label": bbox_info.label,
                "class": None,  # filled in by classify_figures.py
            })

        if page_fig_count > 0:
            img.save(os.path.join(ann_dir, f"page_{page_num + 1}.png"))
            print(f"  page {page_num + 1}: {page_fig_count} figure(s)")

    paths.save_json(os.path.join(fig_dir, "figures.json"), records)
    print(f"  -> {len(records)} figures extracted from {paper_id}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="append", help="paper id (PDF filename without .pdf); repeatable")
    parser.add_argument("--all", action="store_true", help="process every PDF in data/pdfs")
    parser.add_argument("--skip-done", action="store_true", help="skip papers that already have figures.json")
    args = parser.parse_args()

    ids = paths.paper_ids() if args.all else (args.paper or [])
    if not ids:
        parser.error("give --all or at least one --paper")
    if args.skip_done:
        ids = [i for i in ids if not os.path.exists(os.path.join(paths.figures_dir(i), "figures.json"))]

    models = load_layout_models()
    total = 0
    for paper_id in ids:
        total += len(extract_and_crop_figures(paper_id, models))
    print(f"\nDone! Extracted {total} figures from {len(ids)} paper(s).")


if __name__ == "__main__":
    main()
