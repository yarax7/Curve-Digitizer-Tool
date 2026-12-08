"""Regression tests for tick parsing and axis calibration.

Run from Code/:  python -m tests.test_ticks      (or: python -m pytest tests)
"""
from src.step2_context.ocr import TextItem
from src.step2_context.ticks import calibrate, parse_number


def _cal(vals, poss, axis):
    items = []
    for v, p in zip(vals, poss):
        box = [p - 10, 0, p + 10, 20] if axis == "x" else [0, p - 10, 30, p + 10]
        items.append((TextItem(text=str(v), box=box), float(v)))
    c = calibrate(items, axis)
    kept = [v for (_, v), k in zip(items, c["kept"]) if k]
    return c, kept


def test_parse_number():
    cases = {"1k": 1000, "1.2k": 1200, "-5": -5, "−5": -5, "10^3": 1000, "10³": 1000, "10^-2": 0.01,
             "1e-3": 0.001, "1,000": 1000, "0,5": 0.5, "O.5": 0.5, "50%": 50, "103": 103, "0 -": 0}
    for text, want in cases.items():
        assert abs(parse_number(text) - want) < 1e-12, text
    for text in ("abc", "Loss", "(a)"):
        assert parse_number(text) is None, text


def test_corner_zero_outlier_is_dropped():
    c, kept = _cal([4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 0], [35, 152, 270, 388, 505, 622, 650], "y")
    assert c["scale"] == "linear" and kept == [4.0, 3.8, 3.6, 3.4, 3.2, 3.0] and c["step"] == 0.2


def test_decade_log_axis():
    c, _ = _cal([1, 10, 100, 1000, 10000], [50, 150, 250, 350, 450], "x")
    assert c["scale"] == "log" and c["r2"] >= 0.999


def test_one_misread_tick_is_dropped():
    c, kept = _cal([100, 200, 300, 400, 500, 900, 700], [100, 200, 300, 400, 500, 600, 700], "x")
    assert 900.0 not in kept and c["step"] == 100


def test_sub_decade_log_axes_from_corpus():
    # 2302.01930 fig_p18_1 and fig_p23_2: once misread as linear (18.6% error)
    for vals, poss in (([0.5, 0.4, 0.3, 0.2, 0.1], [32.4, 93.4, 172.7, 284.3, 478.9]),
                       ([2000, 1500, 1000, 500], [28.4, 106.0, 215.6, 402.9])):
        c, kept = _cal(vals, poss, "y")
        assert c["scale"] == "log", (vals, c["scale"], c["r2"])
        assert c["r2"] >= 0.999 and len(kept) == len(vals)


def test_positive_linear_axes_stay_linear():
    for vals, poss in (([0, 200, 400, 600, 800], [50, 150, 250, 350, 450]),
                       ([1, 5, 10, 15, 20], [110, 150, 200, 250, 300]),
                       ([200, 400, 600, 800, 1000], [100, 200, 300, 400, 500]),
                       ([2, 4, 6, 8, 10], [400, 300, 200, 100, 0])):
        c, _ = _cal(vals, poss, "x")
        assert c["scale"] == "linear", vals


def test_axis_multiplier():
    # "1e22" printed above a y axis (2610.05436 fig_p30_1) scales the printed ticks
    from src.step2_context.analysis import multiplier_exponent
    from src.step3_extraction.series import to_pixel, to_value
    assert [multiplier_exponent(t) for t in ("1e22", "1e-3", "×10^3", "x10-3", "0.5", "1e2a")] == [22, -3, 3, -3, None, None]
    axis = {"scale": "linear", "calibration": {"a": -37.4, "b": 260.0}, "multiplier": 1e22}
    v = to_value(axis, 35.6)                      # the "6" tick
    assert abs(v - 6e22) < 1e19 and abs(to_pixel(axis, v) - 35.6) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
