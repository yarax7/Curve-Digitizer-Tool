"""Ask: request parsing, table header matching, a real property table, and the label-verification API.

Run from Code/:  python -m tests.test_ask
"""
import os
import shutil
import tempfile

from src.ask.parse import parse
from src.ask.sources import column_headers, header_levels, match_property, number

ALL = ["yield strength", "ultimate tensile strength", "elongation", "young's modulus", "hardness", "voltage"]


def test_parse_requests():
    q = parse("extract the mechanical properties of Ti-6Al-4V")
    assert {"yield strength", "ultimate tensile strength", "hardness"} <= set(q["properties"])
    assert q["materials"] == ["Ti-6Al-4V"]
    q = parse("YS and UTS of AA6061-T6 from the tables")
    assert q["properties"] == ["yield strength", "ultimate tensile strength"] and q["sources"] == ["tables"]
    assert "AA6061-T6" in q["materials"]
    assert parse("hardness versus aging time")["versus"] == ["aging time"]
    assert parse("how strong is it")["properties"] == []


def test_headers_and_cells():
    rows = [["Alloy Name", "Tension Test Properties", "", "", "", "Objective", ""],
            ["", "E (GPa)", "YS (MPa)", "UTS (MPa)", "EL (%)", "UTS/YS (ul.)", "H (GPa)"],
            ["A01", "229", "487", "839", "25.7", "1.67", "2.62"]]
    n = header_levels(rows)
    assert n == 2
    heads = column_headers(rows, n)
    got = {h: (match_property(h, ALL) or [None])[0] for h in heads}
    assert got["Tension Test Properties E (GPa)"] == "young's modulus"       # symbol + stress unit, not voltage
    assert got["Tension Test Properties YS (MPa)"] == "yield strength"
    assert got["Tension Test Properties EL (%)"] == "elongation"
    assert got["Objective H (GPa)"] == "hardness"
    assert got["Objective UTS/YS (ul.)"] is None                              # a ratio is not a strength
    assert match_property("Elongation (MPa)", ALL) is None                   # wrong dimension
    assert number("487 ± 12") == (487.0, 12.0) and number("1,038") == (1038.0, None) and number("N/A") is None


def test_real_table():
    """2405.08900 (test split): Supplementary Table 6, checked against the page image."""
    from src.ask.sources import from_tables
    rows = from_tables("2405.08900", {"properties": ALL})
    a01 = {r["property"]: r["value"] for r in rows if r["sample"] == "A01" and r["location"].startswith("t_p29_1")}
    assert a01 == {"young's modulus": 229, "yield strength": 487, "ultimate tensile strength": 839,
                   "elongation": 25.7, "hardness": 2.62}, a01
    assert all(r["status"] == "accept" for r in rows if r["location"].startswith("t_p29_1"))


def test_label_api():
    from starlette.testclient import TestClient
    from src.app.web import create_app
    from src.evaluation import labels
    tmp = tempfile.mkdtemp()
    old = labels.LABELS
    try:
        shutil.copy(os.path.join(old, "classification.json"), tmp)
        labels.LABELS = tmp
        c = TestClient(create_app(start_worker=False))
        q = c.get("/api/labels/classification/queue").json()
        assert q["total"] > 100 and q["queue"]
        item = q["queue"][0]["item"]
        assert c.get(f"/api/labels/classification/image?item={item}").headers["content-type"] == "image/png"
        r = c.post("/api/labels/classification", json={"item": item, "agree": False, "label": "diagrams"}).json()
        assert r["label"]["source"] == "human" and r["label"]["model_label"] == q["queue"][0]["label"]
        assert labels.items("classification")[item]["label"] == "diagrams"
        assert c.get("/labels").status_code == 200
    finally:
        labels.LABELS = old
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
