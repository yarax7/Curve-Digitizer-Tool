"""Tests for the optional AI backend (mocked, no API calls, no cost) and the annotation tool
(driven by scripted actions, no window).

Run from Code/:  python -m tests.test_tools
"""
import json
import os
import tempfile
import types

from PIL import Image

from src.common import paths


# ------------------------------------------------------------------ vlm.py with a fake client

class _FakeMessages:
    def __init__(self, reply, stop="end_turn"):
        self.reply, self.stop, self.calls = reply, stop, []

    def create(self, **kw):
        self.calls.append(kw)
        return types.SimpleNamespace(
            stop_reason=self.stop, model=kw["model"],
            content=[types.SimpleNamespace(type="text", text=json.dumps(self.reply))],
            usage=types.SimpleNamespace(input_tokens=1500, output_tokens=300))


class _FakeClient:
    def __init__(self, reply, stop="end_turn"):
        self.messages = _FakeMessages(reply, stop)
        self.beta = types.SimpleNamespace(messages=self.messages)


REPLY = {"panels": [{"title": None,
                     "x": {"label": "Time", "unit": "s", "scale": "linear", "min_tick": 0, "max_tick": 10},
                     "y": {"label": "V", "unit": None, "scale": "linear", "min_tick": 0, "max_tick": 1},
                     "series": [{"name": "A", "points": [[0, 0], [10, 1]]}]}]}


def test_vlm_request_shape_and_parsing():
    from src.step3_extraction import vlm
    client = _FakeClient(REPLY)
    out = vlm.extract_with_vlm(Image.new("RGB", (40, 30), "white"), model="claude-opus-5-5", client=client)
    assert out["status"] == "ok" and out["data"]["panels"][0]["series"][0]["name"] == "A"
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"]["format"]["type"] == "json_schema"
    img_block = call["messages"][0]["content"][0]
    assert img_block["type"] == "image" and img_block["source"]["media_type"] == "image/png"


def test_vlm_refusal_and_other_models():
    from src.step3_extraction import vlm
    out = vlm.extract_with_vlm(Image.new("RGB", (10, 10)), model="claude-opus-5-5", client=_FakeClient(REPLY, "refusal"))
    assert out["status"] == "refused"
    client = _FakeClient(REPLY)
    vlm.extract_with_vlm(Image.new("RGB", (10, 10)), model="claude-haiku-4-5", client=client)
    assert "fallbacks" not in client.messages.calls[0]           # fallback form only on supported models


# ------------------------------------------------------------------ annotate.py, scripted

def _session():
    from src.evaluation.annotate import Session
    step2 = {"panels": [{"title": None, "plot_box": [50, 10, 390, 250],
                         "x": {"scale": "linear", "label": "h", "unit": None, "label_name": None,
                               "tick_labels": [{"px": 100.0 + 50 * i, "value": float(i), "kept": True, "box": [0, 0, 1, 1]} for i in range(5)]},
                         "y": {"scale": "linear", "label": "M", "unit": None, "label_name": None,
                               "tick_labels": [{"px": 250.0 - 40 * i, "value": float(i), "kept": True, "box": [0, 0, 1, 1]} for i in range(5)]}}]}
    d = tempfile.mkdtemp()
    fig = os.path.join(d, "testpaper", "curves", "fig_p1_1.png")
    os.makedirs(os.path.dirname(fig))
    Image.new("RGB", (400, 300), "white").save(fig)
    return Session(fig, step2)


def test_annotate_accept_path():
    from src.evaluation.annotate import fit_axis
    s = _session()
    gt = s.ground_truth()
    assert gt["method"] == "accepted" and gt["source"] == "human" and gt["_verified"]
    a, b = fit_axis(gt["panels"][0]["x"]["points"], "linear")
    assert abs(a - 50) < 1e-9 and abs(b - 100) < 1e-9


def test_annotate_fix_path_and_log_toggle():
    from src.evaluation.annotate import fit_axis
    s = _session()
    s.mode = "x"                       # user pressed x
    assert s.click(80, 290)            # clicked a tick mark ...
    assert s.set_value(0.0)            # ... and typed 0
    s.click(330, 290)
    s.set_value(10.0)
    s.mode = "y"
    s.toggle_log()                     # pressed l on the y axis
    gt = s.ground_truth()
    x = gt["panels"][0]["x"]
    assert gt["method"] == "corrected" and [p["pixel"] for p in x["points"]] == [80.0, 330.0]
    a, b = fit_axis(x["points"], "linear")
    assert abs(a - 25) < 1e-9 and abs(b - 80) < 1e-9
    assert gt["panels"][0]["y"]["scale"] == "log"
    s.undo()                           # undo keeps only one user point -> proposal is used again
    assert s.ground_truth()["panels"][0]["x"]["points"][0]["pixel"] == 100.0


def test_annotate_gui_key_handlers_headless():
    """The real window's key/click/text handlers, driven by scripted events on the Agg backend.
    Saves into data/ground_truth/<test paper> and removes it afterwards."""
    import shutil
    from src.evaluation import annotate
    s0 = _session()
    fig_path = s0.figure_path
    pid = "_test_annotate_"
    real_dir = os.path.join(paths.FIGURES, pid, "curves")
    os.makedirs(real_dir, exist_ok=True)
    real_fig = os.path.join(real_dir, "fig_p1_1.png")
    shutil.copyfile(fig_path, real_fig)
    step2 = {"panels": [{"title": None, "plot_box": [50, 10, 390, 250],
                         "x": {"scale": "linear", "label": "h", "unit": None,
                               "tick_labels": [{"px": 100.0 + 50 * i, "value": float(i), "kept": True, "box": [0, 0, 1, 1]} for i in range(5)]},
                         "y": {"scale": "linear", "label": "M", "unit": None,
                               "tick_labels": [{"px": 250.0 - 40 * i, "value": float(i), "kept": True, "box": [0, 0, 1, 1]} for i in range(5)]}}]}
    paths.save_json(os.path.join(paths.step2_dir(pid), "fig_p1_1.json"), step2)
    try:
        h = annotate.run_gui([real_fig, real_fig], backend="Agg", show=False)
        ax = h["axes"]
        ev = lambda **k: types.SimpleNamespace(inaxes=k.pop("inaxes", None), **k)
        # figure 1: accept as proposed
        h["key"](ev(key="enter"))
        gt = paths.load_json(os.path.join(paths.ground_truth_dir(pid), "fig_p1_1.json"))
        assert gt["method"] == "accepted"
        assert os.path.exists(os.path.join(paths.ground_truth_dir(pid), "fig_p1_1_calib.png"))
        # figure 2: press x, click a tick, type 0; press x, click, type 10; press l on y; Enter
        h["key"](ev(key="x"))
        h["click"](ev(inaxes=ax, xdata=80.0, ydata=290.0))
        h["submit"]("0")
        h["key"](ev(key="x"))
        h["click"](ev(inaxes=ax, xdata=330.0, ydata=290.0))
        h["submit"]("10")
        h["key"](ev(key="y"))
        h["key"](ev(key="l"))
        h["key"](ev(key="enter"))
        gt = paths.load_json(os.path.join(paths.ground_truth_dir(pid), "fig_p1_1.json"))
        assert gt["method"] == "corrected"
        assert [p["value"] for p in gt["panels"][0]["x"]["points"]] == [0.0, 10.0]
        assert gt["panels"][0]["y"]["scale"] == "log"
    finally:
        for d in (paths.figures_dir(pid), paths.step2_dir(pid), paths.ground_truth_dir(pid)):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
