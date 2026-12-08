"""Message passing between agents, per figure.

Agents never call each other directly. Each one reads the messages addressed to it from a shared
blackboard and answers with new messages. The orchestrator delivers them in order, so the whole
conversation is a list that ends up in the figure's JSON (`trace`): who asked what, who answered,
and what was decided. A human can read why a value was accepted, retried or flagged.
"""
import time
from dataclasses import asdict, dataclass, field


@dataclass
class Message:
    sender: str
    to: str
    kind: str                       # e.g. "extract", "extracted", "retry_raster", "checked"
    content: dict = field(default_factory=dict)
    note: str = ""                  # one human-readable line for the trace
    t: float = field(default_factory=time.time)

    def summary(self):
        d = asdict(self)
        d["content"] = {k: v for k, v in self.content.items() if k in SUMMARY_KEYS}
        return d


SUMMARY_KEYS = {"tier", "tiers", "tol_scale", "round", "series", "decision", "reason", "agreement", "found",
                "unit", "axis", "suggested", "status", "n_series", "checks"}


class Blackboard:
    """Shared state for one figure: the agents' working data plus the message log."""

    def __init__(self, paper_id, figure_rec, definition=None, use_llm=False):
        self.paper_id = paper_id
        self.rec = figure_rec
        self.figure = figure_rec["file"][:-4]
        self.definition = definition
        self.use_llm = use_llm
        self.state = {}                 # result, image, record, counters ...
        self.log = []

    def count(self, key):
        self.state.setdefault("counts", {})
        self.state["counts"][key] = self.state["counts"].get(key, 0) + 1
        return self.state["counts"][key]


class Agent:
    name = "agent"

    def handle(self, msg, board):
        """Return a list of new messages (may be empty)."""
        raise NotImplementedError

    def say(self, to, kind, note="", **content):
        return Message(self.name, to, kind, content, note)
