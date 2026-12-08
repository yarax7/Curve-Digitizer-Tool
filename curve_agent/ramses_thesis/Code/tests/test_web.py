"""End-to-end test of the web app through its HTTP API (Starlette TestClient; no browser).

Uploads a corpus PDF, waits for the run, reviews one curve, downloads Excel and JSON.
Run from Code/:  python -m tests.test_web
"""
import io
import shutil
import time

from starlette.testclient import TestClient

from src.app import runner
from src.app.web import create_app
from src.common import paths

PAPER = "1305.2876"          # vector figures, already through Steps 1-3: quick


def test_web_end_to_end():
    client = TestClient(create_app())
    before = set(runner.os.listdir(runner.RUNS_DIR)) if runner.os.path.isdir(runner.RUNS_DIR) else set()
    # validation errors are explained, and leave no run folder behind
    r = client.post("/api/runs", files={"files": ("x.pdf", io.BytesIO(b"not a pdf"), "application/pdf")})
    assert r.status_code == 400 and "not a PDF" in r.json()["error"]
    r = client.post("/api/runs", data={"arxiv": "hello"})
    assert r.status_code == 400 and "arXiv id" in r.json()["error"]
    after = set(runner.os.listdir(runner.RUNS_DIR)) if runner.os.path.isdir(runner.RUNS_DIR) else set()
    assert after == before

    defs = client.get("/api/definitions").json()
    assert {"stress_strain", "battery_voltage_capacity", "corrosion_polarization"} <= {d["name"] for d in defs}

    with open(paths.pdf_path(PAPER), "rb") as f:
        r = client.post("/api/runs", files={"files": (f"{PAPER}.pdf", f, "application/pdf")},
                        data={"definition": "corrosion_polarization", "prompt": "current density versus potential",
                              "ask_llm": "none"})
    assert r.status_code == 200, r.text
    run_id = r.json()["run_id"]
    for _ in range(600):
        st = client.get(f"/api/runs/{run_id}").json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(1)
    assert st["state"] == "done", st.get("error")
    assert st["counts"]["series"] > 0 and st["counts"]["points"] > 0

    ans = client.get(f"/api/runs/{run_id}/answer").json()
    assert ans["query"]["prompt"] == "current density versus potential" and "rows" in ans
    assert ans["query"]["versus"] == ["potential"]

    ag = client.get(f"/api/runs/{run_id}/agent").json()          # the run went through the pipeline agent
    skills_used = {s["skill"] for s in ag["steps"]}
    assert {"figure-finding", "curve-extraction", "property-request", "dataset-builder"} <= skills_used

    figs = client.get(f"/api/runs/{run_id}/figures").json()
    fig = next(f for f in figs if f["series"])
    assert fig["trace"] and fig["trace"][0]["kind"] == "extract"
    assert client.get(f"/api/runs/{run_id}/overlay/{fig['paper']}/{fig['figure']}").headers["content-type"] == "image/png"

    s = fig["series"][0]
    r = client.post(f"/api/runs/{run_id}/review", json={"paper": fig["paper"], "figure": fig["figure"],
                                                         "series_id": s["series_id"], "action": "rename",
                                                         "name": "T = 25 °C"})
    assert r.status_code == 200
    assert ("temperature", 25.0) in [(c["name"], c["value"]) for c in r.json()["series"]["conditions"]] or \
           ("T", 25.0) in [(c["name"], c["value"]) for c in r.json()["series"]["conditions"]]
    r = client.post(f"/api/runs/{run_id}/review", json={"paper": fig["paper"], "figure": fig["figure"],
                                                         "series_id": s["series_id"], "action": "approve"})
    assert r.json()["series"]["status"] == "accept"

    x = client.get(f"/api/runs/{run_id}/download/xlsx")
    assert x.status_code == 200 and x.content[:2] == b"PK"            # xlsx is a zip
    j = client.get(f"/api/runs/{run_id}/download/json")
    assert j.status_code == 200 and j.json()[0]["paper"]["id"] == PAPER
    shutil.rmtree(runner.os.path.join(runner.RUNS_DIR, run_id), ignore_errors=True)
    print("web run ok:", st["counts"])


if __name__ == "__main__":
    test_web_end_to_end()
    print("1 passed")
