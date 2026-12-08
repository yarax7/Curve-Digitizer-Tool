"""Small metric helpers for the statistics report: P/R/F1, confusion matrices, bootstrap intervals."""
import random

SEED = 16102026


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f


def bootstrap(units, stat, n=2000, alpha=0.05):
    """95% interval of stat(sample) by resampling units (papers, pages, figures) with replacement.
    Resampling whole papers keeps correlated items together, so the interval is not too narrow."""
    if not units:
        return float("nan"), float("nan")
    rng = random.Random(SEED)
    vals = []
    for _ in range(n):
        s = [units[rng.randrange(len(units))] for _ in units]
        v = stat(s)
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    return vals[int(alpha / 2 * len(vals))], vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]


def confusion(pairs, classes):
    """pairs: [(truth, predicted)] -> {truth: {pred: count}}"""
    m = {t: {p: 0 for p in classes} for t in classes}
    for t, p in pairs:
        if t in m and p in m[t]:
            m[t][p] += 1
    return m


def per_class(pairs, classes):
    out = {}
    for c in classes:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        out[c] = (*prf(tp, fp, fn), tp + fn)
    return out


def pct(x, digits=1):
    return "–" if x != x else f"{100 * x:.{digits}f}%"


def fmt_ci(v, lo, hi, digits=1):
    if v != v:
        return "–"
    return f"{100 * v:.{digits}f}% ({100 * lo:.0f}–{100 * hi:.0f})"
