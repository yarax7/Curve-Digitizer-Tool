"""Tests for units and condition parsing. Strings in REAL are legend entries found in the corpus.

Run from Code/:  python -m tests.test_context
"""
from src.context.conditions import parse_conditions
from src.context.units import convert, dimension_name, parse_unit, reference_electrode

REAL = {  # legend text from corpus figures -> expected (name, value, unit) triples
    "10 min": [("time", 10.0, "min")],
    "90 min": [("time", 90.0, "min")],
    "Vdc = 490V": [("Vdc", 490.0, "V")],
    "Vrms = 0.5V": [("Vrms", 0.5, "V")],
    "Applied Vdc = 490 V & Vrms = 0.5V": [("Vdc", 490.0, "V"), ("Vrms", 0.5, "V")],
    "Sample thickness d = 0.75mm": [("d", 0.75, "mm")],
    "Unpoled (Vrms = 0.5V)": [("Vrms", 0.5, "V")],
    "at 513 K": [("temperature", 513.0, "K")],
    "d = 0.72mm": [("d", 0.72, "mm")],
    "Tp=513 K; Vp = 250V; d = 0.90mm": [("Tp", 513.0, "K"), ("Vp", 250.0, "V"), ("d", 0.9, "mm")],
    "Tp=473 K": [("Tp", 473.0, "K")],
    "tp=45 min": [("tp", 45.0, "min")],
    "Vp = 25 V; d = 0.63mm": [("Vp", 25.0, "V"), ("d", 0.63, "mm")],
    "V = 750V (46S4)": [("V", 750.0, "V")],
    "γ = 0.02": [("γ", 0.02, None)],
    "y = 0.1": [("y", 0.1, None)],
    "εs2": [],
    "ON": [],
    "HHHH": [],
    "Ca30": [],
}
INVENTED = {  # typical engineering legends/captions not yet in the corpus
    "T = 300 K": [("T", 300.0, "K")],
    "450 °C": [("temperature", 450.0, "°C")],
    "aged 8 h": [("time", 8.0, "h")],
    "100th": [("cycle", 100.0, None)],
    "Cycle 10": [("cycle", 10.0, None)],
    "Ti-6Al-4V": [("material", "Ti-6Al-4V", None)],
    "6061-T6 aluminium": [("material", "6061-T6", None)],
    "LiFePO4 cathode, 0.1 C": [("material", "LiFePO4", None)],
}


def _triples(text):
    return [(c["name"], c["value"], c["unit"]) for c in parse_conditions(text)]


def test_real_legends():
    for text, want in REAL.items():
        assert _triples(text) == want, (text, _triples(text))


def test_invented_cases():
    for text, want in INVENTED.items():
        got = _triples(text)
        for w in want:
            assert w in got, (text, got)


def test_units_and_dimensions():
    for u, name in {"MPa": "stress", "GPa": "stress", "psi": "stress", "°C": "temperature", "K": "temperature",
                    "mA cm-2": "current density", "mA/cm2": "current density", "S/cm": "conductivity",
                    "mAh/g": "specific capacity", "%": "fraction", "wt%": "composition", "a.u.": "intensity",
                    "kV/cm": "electric field", "μm": "length", "nm": "length", "h": "time", "dpa": "dose",
                    "V vs SCE": "potential", "V x SCE": "potential"}.items():
        assert dimension_name(u) == name, (u, dimension_name(u))
    assert reference_electrode("V vs SCE") == "SCE"
    assert parse_unit("banana") is None


def test_conversions_round_trip():
    cases = [(450, "°C", "K", 723.15), (1, "ksi", "MPa", 6.894757), (2, "h", "min", 120.0), (5, "%", "-", 0.05),
             (1, "GPa", "MPa", 1000.0), (100, "°F", "°C", 37.7778), (1, "mA/cm2", "A/m2", 10.0)]
    for v, a, b, want in cases:
        got = convert(v, a, b)
        assert abs(got - want) < 1e-3 * max(1, abs(want)), (v, a, b, got)
        back = convert(got, b, a)
        assert abs(back - v) < 1e-6 * max(1, abs(v))
    assert convert(1, "MPa", "%") is None               # incompatible dimensions refuse


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
