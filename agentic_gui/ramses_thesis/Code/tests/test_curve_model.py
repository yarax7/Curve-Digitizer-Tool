"""Curve model, offline mode and dataset package: synthetic masks, clustering, marker detection,
the network guard, and the package files.

Run from Code/:  python -m tests.test_curve_model
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

from src.common import paths
from src.curve_model.infer import _marker_points, cluster
from src.curve_model.net import CurveNet, discriminative_loss
from src.curve_model.synth import make_sample


def test_synthetic_sample_has_exact_masks():
    img, inst = make_sample(np.random.default_rng(3))
    assert img.shape[:2] == inst.shape and img.dtype == np.uint8
    ids = set(np.unique(inst).tolist()) - {0, 255}
    assert ids, "at least one curve"
    for k in ids:                              # curve pixels are ink, never the white background
        assert (img[inst == k].min(axis=1) < 250).mean() > 0.9


def test_network_shapes_and_loss():
    net = CurveNet()
    logit, emb = net(torch.zeros(1, 3, 64, 96))
    assert logit.shape == (1, 1, 64, 96) and emb.shape[2:] == (64, 96)
    inst = torch.zeros(1, 8, 8, dtype=torch.long)
    inst[0, :4], inst[0, 4:] = 1, 2
    apart = torch.zeros(1, 8, 8, 8)
    apart[0, 0, 4:] = 5.0                      # two curves far apart in embedding space
    together = torch.zeros(1, 8, 8, 8)
    assert discriminative_loss(apart, inst) < discriminative_loss(together, inst)


def test_cluster_separates_curves():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, (300, 8))
    b = rng.normal(0, 0.1, (200, 8)) + 3.0
    lab = cluster(np.vstack([a, b]).astype(np.float32))
    assert len(set(lab[:300])) == 1 and len(set(lab[300:])) == 1 and lab[0] != lab[-1]


def test_markers_vs_line():
    m = np.zeros((100, 200), bool)
    for x in range(10, 190, 20):               # round markers
        yy, xx = np.ogrid[:100, :200]
        m |= (yy - 50) ** 2 + (xx - x) ** 2 <= 9
    pts = _marker_points(m)
    assert pts is not None and len(pts) == 9
    line = np.zeros((100, 200), bool)
    line[50:52, 10:190] = True
    assert _marker_points(line) is None
    dashed = np.zeros((100, 200), bool)
    for x in range(10, 190, 12):               # dashes are elongated: a line, not markers
        dashed[50:52, x:x + 8] = True
    assert _marker_points(dashed) is None


def test_offline_guard_blocks_network():
    code = ("from src.app.offline import go_offline, OfflineError\n"
            "go_offline()\n"
            "import socket\n"
            "try:\n"
            "    socket.create_connection(('huggingface.co', 443), timeout=2)\n"
            "    print('CONNECTED')\n"
            "except OfflineError:\n"
            "    print('BLOCKED')\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=paths.ROOT, capture_output=True, text=True, timeout=120)
    assert "BLOCKED" in out.stdout, out.stdout + out.stderr


def test_dataset_package():
    from src.dataset.package import FORMAT, write_package
    rec = {"paper": {"id": "stub"}, "tables": [], "figures": [{
        "figure": "fig_p1_1", "page": 1, "tier": "C_model", "series": [
            {"series_id": "p1_s1", "panel": 1, "name": "T = 300 K", "kind": "trace",
             "x": {"label": "Strain", "unit": "%", "quantity": "dimensionless", "scale": "linear"},
             "y": {"label": "Stress", "unit": "MPa", "quantity": "stress", "scale": "linear"},
             "conditions": [{"name": "T", "value": 300, "unit": "K", "source": "legend"}],
             "n_points": 3, "points": [[0, 0], [1, 200], [2, 310]], "confidence": 0.8, "status": "accept", "notes": []},
            {"series_id": "p1_s2", "panel": 1, "name": None, "kind": "trace", "x": None, "y": None, "conditions": [],
             "n_points": 2, "points": [[0, 1], [1, 2]], "confidence": 0.2, "status": "drop", "notes": ["fragment"]}]}]}
    with tempfile.TemporaryDirectory() as d:
        man = write_package([rec], d, inputs=[])
        assert man["format"] == FORMAT and man["counts"]["points"] == 3
        assert man["counts"]["series_by_status"] == {"accept": 1, "review": 0, "drop": 1}
        with open(os.path.join(d, "points.csv"), encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3 and rows[1]["y"] == "200" and rows[0]["y_unit"] == "MPa"
        with open(os.path.join(d, "series.csv"), encoding="utf-8-sig") as f:
            s = list(csv.DictReader(f))
        assert json.loads(s[0]["conditions"])[0]["value"] == 300 and s[1]["status"] == "drop"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
