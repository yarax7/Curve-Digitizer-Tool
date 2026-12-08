"""Legend detection: a text line is a legend entry when a short line/marker swatch sits to its left."""
import numpy as np

BG_DIFF = 60          # a pixel is "ink" if it differs from the background by more than this
MIN_RUN_FACTOR = 0.5  # swatch must be at least this many text-heights wide
MAX_RUN_FACTOR = 6.0  # ...and no wider than this (longer runs are axes, gridlines or box borders)
WINDOW_FACTOR = 8.0   # how far left of the text to look, in text-heights


def _background(arr):
    """Most common color of the image (the plot background)."""
    flat = arr.reshape(-1, 3)[:: max(1, arr.shape[0] * arr.shape[1] // 20000)]
    vals, counts = np.unique(flat, axis=0, return_counts=True)
    return vals[counts.argmax()].astype(int)


def find_swatch(arr, item, bg=None):
    """Look left of a text item for a short horizontal colored run at the text's vertical center.
    Returns {"bbox": [x0,y0,x1,y1], "color": [r,g,b]} or None."""
    H, W, _ = arr.shape
    bg = _background(arr) if bg is None else bg
    h = max(item.h, 4.0)
    x_end = int(max(0, item.box[0] - 2))
    x_start = int(max(0, item.box[0] - WINDOW_FACTOR * h))
    if x_end - x_start < 4:
        return None
    cy = int(round(item.cy))
    band_half = max(1, int(h * 0.15))
    y0, y1 = max(0, cy - band_half), min(H, cy + band_half + 1)

    window = arr[y0:y1, x_start:x_end].astype(int)
    ink = (np.abs(window - bg).max(axis=2) > BG_DIFF)      # rows x cols
    col_ink = ink.any(axis=0)

    # longest run of consecutive ink columns
    best, run_start, best_span = None, None, (0, 0)
    for i, on in enumerate(list(col_ink) + [False]):
        if on and run_start is None:
            run_start = i
        elif not on and run_start is not None:
            span = (run_start, i)
            if span[1] - span[0] > best_span[1] - best_span[0]:
                best_span = span
            run_start = None
    width = best_span[1] - best_span[0]
    if width < MIN_RUN_FACTOR * h or width > MAX_RUN_FACTOR * h:
        return None
    if best_span[0] == 0 and best_span[1] == len(col_ink):
        return None  # ink across the whole window: an axis or border, not a swatch
    # The swatch must be closer to the text than to the window's far edge, otherwise it is unrelated ink
    if (x_end - x_start) - best_span[1] > 3 * h:
        return None

    sx0, sx1 = x_start + best_span[0], x_start + best_span[1]
    # marker+line swatches can be taller than the thin band: measure the vertical extent,
    # but stay within this text line so neighbouring legend rows are not included
    top = max(0, cy - int(0.6 * h))
    col_block = arr[top:min(H, cy + int(0.6 * h) + 1), sx0:sx1].astype(int)
    mask = (np.abs(col_block - bg).max(axis=2) > BG_DIFF)
    rows = np.flatnonzero(mask.any(axis=1))
    sy0 = top + (int(rows.min()) if len(rows) else 0)
    sy1 = top + (int(rows.max()) + 1 if len(rows) else 1)
    px = col_block[mask]
    color = [int(v) for v in np.median(px, axis=0)] if len(px) else [0, 0, 0]
    return {"bbox": [sx0, sy0, sx1, sy1], "color": color}


def find_legend(arr, candidates):
    """candidates: TextItems that are not numbers/titles/axis labels.
    Returns a list of {"text","box","swatch"} for those with a swatch."""
    bg = _background(arr)
    entries = []
    for it in candidates:
        # Single characters are almost always OCR noise next to a curve, not series names
        if sum(c.isalnum() for c in it.text) < 2:
            continue
        sw = find_swatch(arr, it, bg)
        if sw is not None:
            entries.append({"text": it.text, "box": [round(v, 1) for v in it.box], "swatch": sw})
    return entries
