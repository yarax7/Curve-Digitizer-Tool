"""DatasetAgent: says, per curve, whether it fits the researcher's data definition and why not.

The run-level table itself is built once at the end (src/dataset/build.py); this agent annotates
each curve so the review screen can show "used in the dataset" or the reason it is not.
"""
from src.agents.base import Agent
from src.dataset.build import build


class DatasetAgent(Agent):
    name = "dataset"

    def handle(self, msg, board):
        if msg.kind != "checked":
            return []
        rec = board.state["record"]
        if board.definition is None:
            return [self.say("orchestrator", "done", f"{len(rec['series'])} series ready (no data definition)",
                             n_series=len(rec["series"]))]
        one = {"paper": {"id": board.paper_id}, "figures": [rec]}
        ds = build([one], board.definition)
        rejected = {r["series"]: r["reason"] for r in ds["rejected"]}
        for s in rec["series"]:
            s["dataset"] = "not used: " + rejected[s["series_id"]] if s["series_id"] in rejected else "used"
        used = sum(1 for s in rec["series"] if s.get("dataset") == "used")
        return [self.say("orchestrator", "done",
                         f"{used} of {len(rec['series'])} series fit the definition '{board.definition['name']}'",
                         n_series=len(rec["series"]))]
