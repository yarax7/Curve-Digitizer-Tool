"""Contact sheets for labelling: many numbered tiles per image, plus an index from tile to item id.

Kinds
  pages    page thumbnails with the detected figure boxes (numbered) and a 10% grid: figure detection
  boxes    one figure per tile, the page region around it with a fine 2% grid: box IoU labels
  crops    figure crops without the classifier's answer: classification labels (blind)
  overlays Step 3 overlays (dots, predicted ticks, traced curves) with series ids: axes, curves, names
  micro    micrographs (images class) for scale-bar labels

Usage (from Code/):
    python -m src.evaluation.contact_sheets pages --split dev
    python -m src.evaluation.contact_sheets crops --split all
Writes data/labels/sheets/<kind>_<split>_<n>.png and <kind>_<split>_index.json.
"""
import argparse
import json
import math
import os
import random

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.common import paths
from src.evaluation import labels

SEED = 16102026


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def figure_records(pid):
    return paths.load_json(os.path.join(paths.figures_dir(pid), "figures.json"), default=[])


def grid(draw, box, step, color, label_size=0):
    x0, y0, x1, y1 = box
    n = int(round(1 / step))
    f = font(label_size) if label_size else None
    for i in range(n + 1):
        major = (i * step * 10) % 1 < 1e-6 or abs((i * step * 10) % 1 - 1) < 1e-6
        x = x0 + (x1 - x0) * i * step
        y = y0 + (y1 - y0) * i * step
        w = 2 if major else 1
        c = color if major else tuple(min(255, v + 70) for v in color)
        draw.line([(x, y0), (x, y1)], fill=c, width=w)
        draw.line([(x0, y), (x1, y)], fill=c, width=w)
        if f and major and 0 < i < n:
            draw.text((x + 2, y0 + 2), f"{i * step:.1f}", fill=color, font=f)
            draw.text((x0 + 2, y + 2), f"{i * step:.1f}", fill=color, font=f)


def tile_pages(pid, pages, height=520):
    """Page thumbnails with detected boxes. Returns [(item_id, image)]."""
    doc = pymupdf.open(paths.pdf_path(pid))
    recs = figure_records(pid)
    out = []
    for pno in pages:
        page = doc[pno - 1]
        zoom = height / page.rect.height
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        d = ImageDraw.Draw(img)
        grid(d, (0, 0, img.width - 1, img.height - 1), 0.1, (120, 170, 230), 11)
        for k, r in enumerate([r for r in recs if r["page"] == pno]):
            s = zoom * 72.0 / r.get("dpi", 200)
            b = [v * s for v in r["box_px"]]
            d.rectangle(b, outline=(220, 30, 30), width=3)
            d.text((b[0] + 4, b[1] + 4), f"D{k + 1}", fill=(220, 30, 30), font=font(16))
        out.append((f"{pid}/p{pno}", img))
    return out


def tile_box(pid, rec, size=560):
    """The page region around one detected figure, 2% grid in page fractions."""
    doc = pymupdf.open(paths.pdf_path(pid))
    page = doc[rec["page"] - 1]
    zoom = size / max(page.rect.width, page.rect.height) * 1.6
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    d = ImageDraw.Draw(img)
    grid(d, (0, 0, img.width - 1, img.height - 1), 0.02, (120, 170, 230), 12)
    s = zoom * 72.0 / rec.get("dpi", 200)
    b = [v * s for v in rec["box_px"]]
    d.rectangle(b, outline=(220, 30, 30), width=2)
    pad = 0.08
    cx0 = max(0, b[0] - pad * img.width); cy0 = max(0, b[1] - pad * img.height)
    cx1 = min(img.width, b[2] + pad * img.width); cy1 = min(img.height, b[3] + pad * img.height)
    return img.crop((int(cx0), int(cy0), int(cx1), int(cy1)))


def card(pid, rec, width=1100):
    """Review card for one extracted figure: original crop | overlay, then the series table
    (id, name, kind, points, axis labels and units) so names and units can be judged."""
    stem = os.path.splitext(rec["file"])[0]
    res = paths.load_json(os.path.join(paths.step3_dir(pid), stem + ".json"))
    hit = [q for c, q in paths.find_figures(pid) if os.path.basename(q) == rec["file"]]
    crop = Image.open(hit[0]).convert("RGB")
    over = Image.open(os.path.join(paths.step3_dir(pid), stem + "_replot.png")).convert("RGB")
    half = width // 2 - 6
    crop = crop.resize((half, int(crop.height * half / crop.width)))
    over = over.resize((half, int(over.height * half / over.width)))
    lines = [f"tier {res.get('tier')} · {len(res['series'])} series · review {res.get('verification', {}).get('needs_review')}"]
    for pi, p in enumerate(res.get("panels", [])):
        ax = lambda a: (f"'{(p.get(a) or {}).get('label') or ''}' [{(p.get(a) or {}).get('unit') or '-'}]"
                        f"{' log' if (p.get(a) or {}).get('scale') == 'log' else ''}") if p.get(a) else "none"
        lines.append(f"panel {pi + 1}: x {ax('x')}   y {ax('y')}")
    for s in res["series"][:28]:
        lines.append(f"  {s['id']:<9} {str(s.get('name'))[:38]:<38} {s['kind']:<8} {s['n_points']:>5} pts")
    if len(res["series"]) > 28:
        lines.append(f"  ... {len(res['series']) - 28} more")
    f = font(15)
    text_h = 20 * len(lines) + 10
    out = Image.new("RGB", (width, max(crop.height, over.height) + text_h + 8), "white")
    out.paste(crop, (0, 0))
    out.paste(over, (half + 12, 0))
    d = ImageDraw.Draw(out)
    y = max(crop.height, over.height) + 8
    for l in lines:
        d.text((4, y), l, fill="black", font=f)
        y += 20
    return out


def tile_table(pid, t, width=620):
    """A table candidate: its page region (with margin) and the detected box in red, plus status."""
    doc = pymupdf.open(paths.pdf_path(pid))
    page = doc[t["page"] - 1]
    b = t["bbox_pt"]
    clip = pymupdf.Rect(max(0, b[0] - 30), max(0, b[1] - 40), min(page.rect.width, b[2] + 30), min(page.rect.height, b[3] + 30))
    zoom = width / max(clip.width, 1)
    zoom = min(zoom, 3.0)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    d = ImageDraw.Draw(img)
    d.rectangle([(b[0] - clip.x0) * zoom, (b[1] - clip.y0) * zoom, (b[2] - clip.x0) * zoom, (b[3] - clip.y0) * zoom],
                outline=(220, 30, 30), width=2)
    out = Image.new("RGB", (img.width, img.height + 22), "white")
    out.paste(img, (0, 22))
    ImageDraw.Draw(out).text((2, 2), f"{t['status']}: {'; '.join(t['reasons'])[:80]}", fill=(90, 90, 90), font=font(14))
    return out


def sheet(tiles, cols, path, tile_w=None, title=None):
    """Lay tiles out in a grid with their numbers; returns the index list."""
    if not tiles:
        return []
    tw = tile_w or max(t.width for _, t in tiles)
    scaled = []
    for item, t in tiles:
        r = tw / t.width
        scaled.append((item, t.resize((tw, max(1, int(t.height * r))))))
    rows = math.ceil(len(scaled) / cols)
    row_h = [max(t.height for _, t in scaled[i * cols:(i + 1) * cols]) + 30 for i in range(rows)]
    top = 34 if title else 0
    W, H = cols * (tw + 12) + 12, sum(row_h) + 12 + top
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)
    if title:
        d.text((12, 8), title, fill="black", font=font(20))
    y, idx = 12 + top, []
    for i in range(rows):
        x = 12
        for j, (item, t) in enumerate(scaled[i * cols:(i + 1) * cols]):
            n = i * cols + j + 1
            d.text((x, y), f"#{n}  {item}", fill="black", font=font(16))
            out.paste(t, (x, y + 24))
            d.rectangle([x - 1, y + 23, x + t.width, y + 24 + t.height], outline=(150, 150, 150))
            idx.append({"n": n, "item": item})
            x += tw + 12
        y += row_h[i]
    out.save(path)
    return idx


def write_sheets(kind, split, tiles, per_sheet, cols, tile_w=None):
    os.makedirs(labels.SHEETS, exist_ok=True)
    index = {}
    for s in range(math.ceil(len(tiles) / per_sheet)):
        name = f"{kind}_{split}_{s + 1:03d}.png"
        idx = sheet(tiles[s * per_sheet:(s + 1) * per_sheet], cols, os.path.join(labels.SHEETS, name), tile_w,
                    title=f"{kind} · {split} · sheet {s + 1}")
        index[name] = idx
    with open(os.path.join(labels.SHEETS, f"{kind}_{split}_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print(f"{kind}/{split}: {len(tiles)} tiles in {len(index)} sheet(s)")
    return index


def papers_for(split):
    return paths.paper_ids() if split == "all" else labels.papers(split)


def sample_pages(split, max_pages):
    """All pages of the split's papers, or a seeded sample of them when there are more than max_pages."""
    pages = []
    for pid in papers_for(split):
        n = pymupdf.open(paths.pdf_path(pid)).page_count
        pages += [(pid, p) for p in range(1, n + 1)]
    if max_pages and len(pages) > max_pages:
        pages = sorted(random.Random(SEED).sample(pages, max_pages))
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["pages", "boxes", "crops", "overlays", "cards", "tables", "micro"])
    ap.add_argument("--split", default="dev", choices=["dev", "new", "test", "all"])
    ap.add_argument("--max", type=int, default=0, help="sample at most this many items (seeded)")
    ap.add_argument("--rest", type=int, default=0, help="tables: sample at most this many candidates outside figures")
    a = ap.parse_args()

    tiles = []
    if a.kind == "pages":
        by_paper = {}
        for pid, p in sample_pages(a.split, a.max):
            by_paper.setdefault(pid, []).append(p)
        for pid, ps in by_paper.items():
            tiles += tile_pages(pid, ps)
        write_sheets("pages", a.split, tiles, 9, 3)
        return
    if a.kind == "tables":
        from src.context.tables import extract_tables
        cands = [t for pid in papers_for(a.split) for t in extract_tables(pid)]
        inside = [t for t in cands if t["reasons"] and t["reasons"][0].startswith("inside a figure")]
        rest = [t for t in cands if t not in inside]
        sample = random.Random(SEED).sample(inside, min(len(inside), a.max or 20))
        if a.rest and len(rest) > a.rest:
            rest = random.Random(SEED).sample(rest, a.rest)
        print(f"{len(cands)} candidates: {len(rest)} outside figures (all labelled), {len(sample)} of {len(inside)} inside")
        for t in rest + sample:
            tiles.append((f"{t['paper']}/{t['table_id']}", tile_table(t["paper"], t)))
        write_sheets("tables", a.split, tiles, 6, 2, 620)
        return
    items = []
    for pid in papers_for(a.split):
        for r in figure_records(pid):
            items.append((pid, r))
    if a.kind == "micro":
        items = [(p, r) for p, r in items if r.get("class") == "images"]
    if a.kind in ("overlays", "cards"):
        items = [(p, r) for p, r in items
                 if os.path.exists(os.path.join(paths.step3_dir(p), r["file"].replace(".png", "_replot.png")))]
    if a.max and len(items) > a.max:
        items = sorted(random.Random(SEED).sample(items, a.max), key=lambda x: (x[0], x[1]["file"]))
    for pid, r in items:
        item = f"{pid}/{os.path.splitext(r['file'])[0]}"
        if a.kind == "cards":
            tiles.append((item, card(pid, r)))
        elif a.kind == "boxes":
            tiles.append((item, tile_box(pid, r)))
        elif a.kind == "overlays":
            tiles.append((item, Image.open(os.path.join(paths.step3_dir(pid), r["file"].replace(".png", "_replot.png"))).convert("RGB")))
        else:
            hit = [q for c, q in paths.find_figures(pid) if os.path.basename(q) == r["file"]]
            if hit:
                tiles.append((item, Image.open(hit[0]).convert("RGB")))
    per, cols, tw = {"boxes": (4, 2, 620), "crops": (20, 5, 300), "overlays": (2, 1, 1300), "cards": (2, 1, 1100),
                     "micro": (6, 3, 420)}[a.kind]
    write_sheets(a.kind, a.split, tiles, per, cols, tw)


if __name__ == "__main__":
    main()
