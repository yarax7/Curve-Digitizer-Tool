"""Tick-label parsing, grouping into axis candidates, and pixel->value calibration."""
import math
import re
import statistics

import numpy as np

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

# Ablation switch (src/evaluation/run_eval.py): False = plain least squares on every tick, no outlier
# rejection, to measure what the consensus fit contributes. Always True in normal runs.
USE_CONSENSUS = True
_SUFFIX = {"k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}


def parse_number(text):
    """Numeric value of a tick label, or None if the text is not a number.
    Handles unicode minus, thousands separators, decimal commas, 1.2k / 3M suffixes,
    1e-3, 10^3 / 10³, trailing %, and common OCR letter/digit confusions (O, l, I)."""
    s = text.strip().replace("−", "-").replace("–", "-").replace("—", "-").replace(" ", "")
    # OCR often glues a neighbouring axis line / tick mark onto the label ("0 -", "200|")
    s = s.rstrip("-|'’`_.:;")
    if not s:
        return None
    s = s.rstrip("%")

    # powers of ten written as 10^3, 10^-2 or 10³ (a bare "103" is ambiguous, so it is a plain number)
    m = re.fullmatch(r"(-?)10(?:\^(-?\d+)|([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+))", s)
    if m:
        exp = m.group(2) if m.group(2) is not None else m.group(3).translate(_SUPERSCRIPT)
        return (-1.0 if m.group(1) else 1.0) * 10.0 ** int(exp)

    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", s):
        s = s.replace(",", ".")

    mult = 1.0
    if len(s) > 1 and s[-1] in _SUFFIX and re.fullmatch(r"-?[\d.]+", s[:-1] or "x"):
        mult, s = _SUFFIX[s[-1]], s[:-1]

    # OCR often reads 0 as O/o and 1 as l/I inside otherwise numeric strings
    if re.fullmatch(r"-?[0-9OolI.]+", s) and re.search(r"\d", s):
        s = s.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")

    if re.fullmatch(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", s):
        try:
            return float(s) * mult
        except ValueError:
            return None
    return None


_POW10 = re.compile(r"10([-−–]?\d{1,2})?")


def split_merged_lines(items):
    """OCR sometimes reads a whole row of tick labels as one line ("0 20 40 60"). Split such a line
    into one item per token, dividing the box in proportion to character positions. Only lines whose
    every token is a number or power of ten are split, so legends and labels are left alone."""
    out = []
    for it in items:
        toks = [(m.group(), m.start()) for m in re.finditer(r"\S+", it.text)]
        ok = len(toks) >= 2 and all(parse_number(t) is not None or _POW10.fullmatch(t) for t, _ in toks)
        if not ok:
            out.append(it)
            continue
        cw = (it.box[2] - it.box[0]) / max(len(it.text), 1)
        for t, start in toks:
            out.append(type(it)(text=t, conf=it.conf,
                                box=[it.box[0] + start * cw, it.box[1], it.box[0] + (start + len(t)) * cw, it.box[3]]))
    return out


def power_of_ten_values(items):
    """Values for labels like 10-3 10-2 10-1 1 10 102, where OCR lost the superscripts. The exponent
    is the trailing digits ("10" alone is 10^1, "1" is 10^0). Tick labels are evenly spaced, so a set
    of >= 3 labels in one row or column is accepted when their exponents agree with a constant number
    of pixels per decade; labels that disagree (OCR misreads such as 108 for 105) are left out.
    Returns {id(item): 10**exponent}."""
    def clean(it):
        return it.text.replace(" ", "").replace("−", "-").replace("–", "-")

    def exponent(it):
        c = clean(it)
        if c == "1":
            return 0
        rest = c[2:]
        return 1 if rest == "" else int(rest)

    cand = [it for it in items if _POW10.fullmatch(clean(it)) or clean(it) == "1"]
    if len(cand) < 3:
        return {}
    med_h = statistics.median(i.h for i in cand) or 10.0
    out = {}
    for key, tol, along in ((lambda i: i.cy, 0.6 * med_h, lambda i: i.cx),
                            (lambda i: i.box[2], 0.8 * med_h, lambda i: i.cy)):
        for grp in _cluster(cand, key=key, tol=tol):
            if len(grp) < 3:
                continue
            pos = [along(i) for i in grp]
            exps = [exponent(i) for i in grp]
            best = []
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    if exps[i] == exps[j]:
                        continue
                    k = (pos[j] - pos[i]) / (exps[j] - exps[i])      # pixels per decade
                    inl = [n for n in range(len(grp))
                           if abs(pos[n] - (pos[i] + k * (exps[n] - exps[i]))) <= 0.15 * abs(k)]
                    if len({exps[n] for n in inl}) >= 3 and len(inl) > len(best):
                        best = inl
            for n in best:
                out[id(grp[n])] = 10.0 ** exps[n]
    return out


def _split_sorted(items, key, values, increasing, gap_factor=2.2):
    """Split items (already sorted along `key`) into runs with monotonic values and no big gaps."""
    if len(items) < 2:
        return [items]
    pos = [key(i) for i in items]
    gaps = [b - a for a, b in zip(pos, pos[1:])]
    med = statistics.median(gaps) or 1.0

    # Pixels per value step, in log space when the values span decades. A big pixel gap only starts a
    # new panel if the scale across it differs from the scale inside the run; if it matches, a label
    # between the two was simply not read (e.g. -0.3 ... [-0.2 -0.1 unread] ... 0).
    f = list(values)
    if all(v > 0 for v in f) and max(f) / min(f) >= 10:
        f = [math.log10(v) for v in f]
    inner = [(pos[i] - pos[i - 1]) / (f[i] - f[i - 1]) for i in range(1, len(pos))
             if gaps[i - 1] <= gap_factor * med and f[i] != f[i - 1]]
    s_ref = statistics.median(inner) if inner else None

    def same_scale(i):
        if not s_ref or f[i] == f[i - 1]:
            return False
        return abs((pos[i] - pos[i - 1]) / (f[i] - f[i - 1]) - s_ref) <= 0.25 * abs(s_ref)

    runs, cur = [], [items[0]]
    for i in range(1, len(items)):
        broke_order = values[i] <= values[i - 1] if increasing else values[i] >= values[i - 1]
        if broke_order or (gaps[i - 1] > gap_factor * med and not same_scale(i)):
            runs.append(cur)
            cur = []
        cur.append(items[i])
    runs.append(cur)
    return runs


def _cluster(seq, key, tol):
    seq = sorted(seq, key=key)
    groups, cur = [], []
    for it in seq:
        if cur and key(it) - key(cur[-1]) > tol:
            groups.append(cur)
            cur = []
        cur.append(it)
    if cur:
        groups.append(cur)
    return groups


def find_axis_candidates(nums, min_ticks=3):
    """nums: list of (TextItem, value). Returns (x_runs, y_runs), each a list of
    lists of (item, value): x runs are horizontal rows of tick labels, y runs are columns."""
    if not nums:
        return [], []
    med_h = statistics.median(i.h for i, _ in nums) or 10.0

    x_runs = []
    for row in _cluster(nums, key=lambda t: t[0].cy, tol=0.6 * med_h):
        if len(row) < min_ticks:
            continue
        row = sorted(row, key=lambda t: t[0].cx)
        vals = [v for _, v in row]
        increasing = vals[-1] >= vals[0]
        for run in _split_sorted(row, lambda t: t[0].cx, vals, increasing):
            if len(run) >= min_ticks:
                x_runs.append(run)

    y_runs = []
    for col in _cluster(nums, key=lambda t: t[0].box[2], tol=0.8 * med_h):
        if len(col) < min_ticks:
            continue
        col = sorted(col, key=lambda t: t[0].cy)
        vals = [v for _, v in col]
        increasing = vals[-1] >= vals[0]
        for run in _split_sorted(col, lambda t: t[0].cy, vals, increasing):
            if len(run) >= min_ticks:
                y_runs.append(run)
    return x_runs, y_runs


def _fit(px, f):
    """Least squares px = a*f + b. Returns a, b, residuals (px)."""
    A = np.vstack([f, np.ones_like(f)]).T
    (a, b), *_ = np.linalg.lstsq(A, px, rcond=None)
    return a, b, px - (a * f + b)


def calibrate(run, axis):
    """Fit tick pixel positions to values. axis is 'x' (uses cx) or 'y' (uses cy).
    Drops ticks that disagree with the fit (likely OCR misreads). Returns a dict or None."""
    pos = np.array([(it.cx if axis == "x" else it.cy) for it, _ in run], dtype=float)
    val = np.array([v for _, v in run], dtype=float)
    keep = np.ones(len(run), dtype=bool)
    span_px = pos.max() - pos.min()
    if span_px <= 0:
        return None

    tol = max(4.0, 0.02 * span_px)

    def consensus(f, valid):
        """RANSAC over point pairs: the line that the most ticks agree with (within tol px).
        A greedy 'drop the worst residual' fails when a stray label such as the corner 0 sits
        at the end of the run: its leverage makes the good ticks look like the outliers."""
        best = None
        idx = np.flatnonzero(valid)
        for i in idx:
            for j in idx:
                if j <= i or f[j] == f[i]:
                    continue
                a = (pos[j] - pos[i]) / (f[j] - f[i])
                b = pos[i] - a * f[i]
                inl = valid & (np.abs(pos - (a * f + b)) <= tol)
                score = (int(inl.sum()), -float(np.sum((pos[inl] - (a * f[inl] + b)) ** 2)))
                if best is None or score > best[0]:
                    best = (score, inl)
        if best is None:
            return None
        inl = best[1]
        a, b, _ = _fit(pos[inl], f[inl])
        resid = pos - (a * f + b)
        return int(inl.sum()), a, b, inl, float(np.sum(resid[inl] ** 2))

    def plain(f, valid):
        """Ablation only: least squares on every tick, no outlier rejection."""
        idx = np.flatnonzero(valid)
        if len(idx) < 2 or np.ptp(f[idx]) == 0:
            return None
        a, b, _ = _fit(pos[idx], f[idx])
        resid = pos - (a * f + b)
        return int(valid.sum()), a, b, valid.copy(), float(np.sum(resid[valid] ** 2))

    if not USE_CONSENSUS:
        consensus = plain

    cands = []
    lin = consensus(val, np.ones(len(val), dtype=bool))
    if lin:
        cands.append(("linear", lin, val))
    pos_vals = val > 0
    # Try a log model whenever it is possible, not only for axes spanning a decade: sub-decade log
    # axes (0.1..0.5, 500..2000) exist and a linear fit silently misreads them. Linear still wins
    # unless log agrees with more ticks, or with as many ticks at a 3x tighter fit.
    n_pos = int(pos_vals.sum())
    ratio = val[pos_vals].max() / val[pos_vals].min() if n_pos else 1.0
    if (n_pos >= 3 and ratio >= 10) or (n_pos >= 4 and ratio >= 1.5):
        logf = np.log10(np.where(pos_vals, val, 1.0))
        lg = consensus(logf, pos_vals)
        if lg:
            cands.append(("log", lg, logf))
    if not cands:
        return None
    # More agreeing ticks wins; on a tie prefer linear unless log fits more than 3x tighter
    scale, (n_in, a, b, keep, ss), f = max(
        cands, key=lambda c: (c[1][0], -(c[1][4] * (3.0 if c[0] == "log" else 1.0))))
    if n_in < 3:                       # no consistent axis: keep everything, let R2 and warnings flag it
        keep = np.ones(len(val), dtype=bool)
        a, b, _ = _fit(pos, f)
    resid = (pos - (a * f + b))[keep]

    p = pos[keep]
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((p - p.mean()) ** 2)) or 1.0
    kept_vals = sorted(val[keep])
    diffs = np.diff(kept_vals)
    diffs = diffs[diffs > 0]
    step, uniform, missing = None, False, 0
    if scale == "linear" and len(diffs):
        # A label the OCR missed leaves a gap of 2x, 3x... the step. So the step is the smallest gap
        # (median of the gaps close to it), and the axis is uniform if every gap is a whole multiple.
        base = diffs[diffs <= 1.02 * diffs.min()]
        step = float(f"{float(np.median(base)):.10g}")
        mult = diffs / step
        uniform = bool(np.all(np.abs(mult - np.round(mult)) <= 0.02 * np.maximum(mult, 1)))
        missing = int(sum(max(int(round(m)) - 1, 0) for m in mult)) if uniform else 0

    return {
        "scale": scale,
        "a": float(a), "b": float(b),
        "r2": round(1 - ss_res / ss_tot, 5),
        "rmse_px": round(math.sqrt(ss_res / len(p)), 3),
        "step": step,
        "step_uniform": uniform,
        "missing_ticks": missing,
        "kept": [bool(k) for k in keep],
    }
