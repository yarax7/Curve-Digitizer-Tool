"""Tests for the agent conversation (stub FigureAgent, no PDFs, no models, no API).

Run from Code/:  python -m tests.test_agents
"""
import copy
import json
import types

from src.agents.base import Agent
from src.agents.checker_agent import MAX_ROUNDS
from src.agents.llm_agent import LLMAgent, consensus
from src.agents.orchestrator import make_agents, process_figure

REC = {"file": "fig_p1_1.png", "page": 1, "class": "curves", "box_px": [0, 0, 100, 100]}


def _result(jump, n_series=1, tier="C_raster", needs_review=None):
    series = [{"id": f"p1_s{i + 1}", "panel": 1, "name": "10 min", "kind": "trace", "paths": [[[0.0, 1.0], [1.0, 2.0]]]}
              for i in range(n_series)]
    v = {"series_support": {s["id"]: 1.0 for s in series}, "trace_jump_rate": {s["id"]: jump for s in series},
         "needs_review": bool(needs_review if needs_review is not None else jump > 0.05)}
    return {"tier": tier, "series": series, "warnings": [], "verification": v,
            "panels": [{"x": {"label": "time", "unit": "s", "scale": "linear"},
                        "y": {"label": "stress", "unit": "MPa", "scale": "linear"}, "title": None}]}


class StubFigure(Agent):
    """Returns `first` on extract and the next item of `retries` on each re-trace."""
    name = "figure"

    def __init__(self, first, retries=(), alternative=None):
        self.first, self.retries, self.alternative, self.calls = first, list(retries), alternative, []

    def handle(self, msg, board):
        self.calls.append(msg.kind)
        if msg.kind == "extract":
            board.state["result"] = copy.deepcopy(self.first)
            board.state["caption"] = {"text": "Fig. 1. Stress at 450 °C", "source": "page"}
            return [self.say("context", "extracted", "stub", tier=self.first["tier"], round=0)]
        if msg.kind == "retry_raster":
            nxt = self.retries.pop(0) if self.retries else self.first
            return [self.say("checker", "extracted_retry", "stub", result=copy.deepcopy(nxt))]
        if msg.kind == "alternative":
            return [self.say("checker", "alternative_result", "stub", result=self.alternative)]
        return []


def _run(stub, **kw):
    agents = make_agents()
    agents["figure"] = stub
    rec = process_figure("stub", REC, agents=agents, **kw)
    return rec, [m["kind"] for m in rec["trace"]], [m["note"] for m in rec["trace"]]


def test_retry_that_helps_is_adopted():
    rec, kinds, notes = _run(StubFigure(_result(0.30), retries=[_result(0.01)]))
    assert "retry_raster" in kinds and any("adopted stricter trace" in n for n in notes)
    assert kinds[-1] == "done"
    s = rec["series"][0]
    assert ("time", 10.0, "min") in [(c["name"], c["value"], c["unit"]) for c in s["conditions"]]
    assert ("temperature", 450.0, "°C") in [(c["name"], c["value"], c["unit"]) for c in s["conditions"]]


def test_retries_are_bounded():
    stub = StubFigure(_result(0.30), retries=[_result(0.30)] * 10)
    rec, kinds, notes = _run(stub)
    assert stub.calls.count("retry_raster") == MAX_ROUNDS
    assert kinds[-1] == "done" and len(rec["trace"]) < 25


def test_retry_that_loses_curves_is_refused():
    rec, kinds, notes = _run(StubFigure(_result(0.30, n_series=4), retries=[_result(0.0, n_series=2)] * 3))
    assert any("lost curves" in n for n in notes)
    assert len(rec["series"]) == 4


def test_doubtful_vector_result_is_cross_checked_once():
    first = _result(0.0, tier="A_vector", needs_review=True)
    stub = StubFigure(first, alternative=None)
    rec, kinds, notes = _run(stub)
    assert stub.calls.count("alternative") == 1
    assert any("could not trace" in n for n in notes)


def test_trace_is_json_serialisable():
    rec, kinds, _ = _run(StubFigure(_result(0.0)))
    json.dumps(rec["trace"])
    assert kinds[0] == "extract" and kinds[-1] == "done"


def test_llm_consensus_and_agent():
    a = {"items": [{"text": "aged 8h", "conditions": [{"name": "time", "value": 8, "unit": "h"}]}]}
    b = {"items": [{"text": "aged 8h", "conditions": [{"name": "time", "value": 8, "unit": "h"},
                                                       {"name": "temperature", "value": 9, "unit": "K"}]}]}
    out = consensus([a, b, a], agree=2)
    assert [(c["name"], c["value"]) for c in out["aged 8h"]] == [("time", 8.0)]       # hallucinated 9 K dropped

    class Client:
        def __init__(self):
            self.messages = types.SimpleNamespace(create=self.create)
            self.n = 0

        def create(self, **kw):
            self.n += 1
            return types.SimpleNamespace(stop_reason="end_turn",
                                         content=[types.SimpleNamespace(type="text", text=json.dumps(a))])
    agents = make_agents(LLMAgent(client=Client(), model="claude-opus-5-5", k=3))
    first = _result(0.0)
    first["series"][0]["name"] = "sample A"           # a legend entry the rules cannot read
    stub = StubFigure(first)
    agents["figure"] = stub
    rec = process_figure("stub", REC, use_llm=True, agents=agents)
    kinds = [m["kind"] for m in rec["trace"]]
    assert "ask_conditions" in kinds and "conditions_suggested" in kinds


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
