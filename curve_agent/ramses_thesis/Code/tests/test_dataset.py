"""Tests for the data-definition builder and the Excel export (hand-made records, no PDFs).

Run from Code/:  python -m tests.test_dataset
"""
import os
import tempfile

from src.context.units import dimension_name
from src.dataset.build import build, load_definition, match_axis
from src.dataset.export import write_excel
from src.dataset.records import axis_info, fix_per_area

DEF = os.path.join(os.path.dirname(__file__), "..", "definitions", "stress_strain.json")


def _series(sid, y, x, conds=(), status="accept", pts=((0.0, 0.0), (1.0, 100.0), (2.0, 200.0))):
    return {"series_id": sid, "panel": 1, "name": sid, "kind": "line", "x": x, "y": y,
            "conditions": list(conds), "n_points": len(pts), "points": [list(p) for p in pts],
            "confidence": 0.95, "status": status, "notes": []}


def _records():
    gpa = {"label": "Stress", "unit": "GPa", "quantity": "stress"}
    mpa = {"label": "True stress", "unit": "MPa", "quantity": "stress"}
    strain_pct = {"label": "Strain", "unit": "%", "quantity": "fraction"}
    strain_none = {"label": "Strain", "unit": None, "quantity": None}
    volts = {"label": "E", "unit": "V", "quantity": "potential"}
    t450 = {"name": "temperature", "value": 450.0, "unit": "°C", "quantity": "temperature", "source": "legend"}
    t300k = {"name": "T", "value": 300.0, "unit": "K", "quantity": "temperature", "source": "caption"}
    series = [
        _series("gpa", gpa, strain_pct, [t450]),                       # converted GPa -> MPa
        _series("mpa_no_strain_unit", mpa, strain_none, [t300k]),      # unit assumed, K -> °C
        _series("voltage", volts, strain_pct),                         # wrong quantity: rejected
        _series("dropped", mpa, strain_pct, status="drop"),            # low confidence: rejected
    ]
    return [{"paper": {"id": "test"}, "figures": [{"figure": "fig_p1_1", "page": 1, "class": "curves", "tier": "A_vector",
                                                   "caption": {"text": ""}, "series": series, "needs_review": False,
                                                   "review_reasons": []}], "tables": []}]


def test_build_converts_and_explains():
    d = load_definition(DEF)
    ds = build(_records(), d)
    by = {}
    for r in ds["rows"]:
        by.setdefault(r["series"], []).append(r)
    assert set(by) == {"gpa", "mpa_no_strain_unit"}
    g = by["gpa"][1]
    assert abs(g["stress [MPa]"] - 100000.0) < 1e-6 and g["temperature [°C]"] == 450.0      # 100 GPa = 1e5 MPa
    m = by["mpa_no_strain_unit"][0]
    assert abs(m["temperature [°C]"] - 26.85) < 1e-6 and "unit" in m["notes"]
    reasons = {r["series"]: r["reason"] for r in ds["rejected"]}
    assert "axes do not match" in reasons["voltage"] and "dropped" in reasons["dropped"]


def test_excel_written():
    d = load_definition(DEF)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.xlsx")
        c = write_excel(_records(), path, build(_records(), d))
        assert os.path.exists(path) and c["series"] == 4 and c["points"] == 9      # dropped series not in Points
        import openpyxl
        wb = openpyxl.load_workbook(path)
        assert {"Papers", "Figures", "Series", "Points", "Review", "Dataset", "Dataset - not used"} <= set(wb.sheetnames)


def test_per_area_unit_fix():
    assert fix_per_area("Current density, i", "mA cm2") == "mA cm-2"
    assert fix_per_area("Area", "cm2") == "cm2"
    assert fix_per_area("Current density", "mA/cm2") == "mA/cm2"


def test_no_false_matches():
    """Found on the corpus: one-letter synonyms inside longer labels, and a reference electrode read as the unit."""
    d = load_definition(os.path.join(os.path.dirname(__file__), "..", "definitions", "battery_voltage_capacity.json"))
    volt = d["target"]
    assert match_axis({"label": "bias V", "unit": None}, volt)[0] == 0
    assert match_axis({"label": "V", "unit": None}, volt)[0] > 0
    cap = next(v for v in d["inputs"] if v["name"] == "specific capacity")
    assert match_axis({"label": "∆γ = γ+q -γ-q", "unit": None}, cap)[0] == 0
    ax = axis_info({"label": "Potential [V] vs. Na+", "unit": "Na"})
    assert ax["unit"] == "V" and ax["quantity"] == dimension_name("V")
    assert axis_info({"label": "(d)", "unit": None})["unit"] is None          # a panel label, not days


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
