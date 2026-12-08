"""Baseline: an existing pretrained chart-reading model, DePlot (Liu et al. 2023, google/deplot,
a Pix2Struct image-to-text model that writes the data table behind a chart).

It reads the whole figure image and returns a table; no OCR, no calibration of ours. It is used
only for comparison (python -m src.curve_model.evaluate --deplot), never inside the pipeline.
The model is about 1.1 GB and runs on the GPU when available; offline once downloaded.
"""
import re

import torch

MODEL_ID = "google/deplot"
PROMPT = "Generate underlying data table of the figure below:"
_M = {}


def load():
    if "m" not in _M:
        from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _M["p"] = Pix2StructProcessor.from_pretrained(MODEL_ID)
        _M["m"] = Pix2StructForConditionalGeneration.from_pretrained(MODEL_ID).to(dev).eval()
        _M["dev"] = dev
    return _M["p"], _M["m"], _M["dev"]


@torch.no_grad()
def read_table(img):
    p, m, dev = load()
    inputs = p(images=img.convert("RGB"), text=PROMPT, return_tensors="pt").to(dev)
    out = m.generate(**inputs, max_new_tokens=768)
    return p.decode(out[0], skip_special_tokens=True)


def _num(s):
    s = s.strip().replace("−", "-").replace(",", "")
    m = re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?%?", s)
    return float(s.rstrip("%")) if m else None


def parse_table(text):
    """DePlot text -> {series name: [(x, y), ...]} (numeric cells only)."""
    rows = [[c.strip() for c in r.split("|")] for r in text.replace("<0x0A>", "\n").split("\n") if r.strip()]
    rows = [r for r in rows if not (r and r[0].upper().startswith("TITLE"))]
    body = [r for r in rows if len(r) >= 2 and _num(r[0]) is not None]
    if not body:
        return {}
    # header cells may wrap over several lines: take all non-numeric leading rows, then use the names
    # only if their number matches the number of value columns
    head = []
    for r in rows:
        if r in body:
            break
        head += [c for c in (r[1:] if not head else r) if c]
    ncol = max(set(len(r) - 1 for r in body), key=[len(r) - 1 for r in body].count)
    names = head if len(head) == ncol else [f"series {j}" for j in range(1, ncol + 1)]
    series = {}
    for j, name in enumerate(names, 1):
        pts = []
        for r in body:
            if len(r) > j:
                x, y = _num(r[0]), _num(r[j])
                if x is not None and y is not None:
                    pts.append((x, y))
        if pts:
            series[name if name not in series else f"{name} ({j})"] = pts
    return series
