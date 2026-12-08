"""ContextAgent: caption, conditions and units for the figure's curves.

Builds the figure's record (src/dataset/records.py) from the extraction plus the caption, and
answers the checker's questions ("this axis has no unit, does the caption give one?"). When an
LLM agent is enabled and a legend says something the rules could not parse, it asks the LLM agent.
"""
import re

from src.agents.base import Agent
from src.context.captions import figure_caption
from src.context.conditions import merge
from src.context.units import dimension_name, parse_unit
from src.dataset.records import figure_record


def unit_from_caption(caption, label):
    """'... stress (MPa) ...' in a caption gives the unit for an axis labelled 'stress'."""
    if not caption or not label:
        return None
    word = re.escape(label.strip().split()[0])
    m = re.search(word + r"[^()\[\]]{0,25}[(\[]\s*([^()\[\]]{1,12}?)\s*[)\]]", caption, re.I)
    if m and parse_unit(m.group(1)):
        return m.group(1)
    return None


class ContextAgent(Agent):
    name = "context"

    def handle(self, msg, board):
        if msg.kind == "extracted":
            res = board.state["result"]
            if "caption" not in board.state:
                board.state["caption"] = figure_caption(board.paper_id, board.rec)
            cap = board.state["caption"]
            board.state["record"] = figure_record(board.paper_id, board.rec, res, cap)
            n_cond = sum(1 for s in board.state["record"]["series"] if s["conditions"])
            out = [self.say("checker", "context_ready",
                            f"caption from {cap.get('source') or 'nowhere'}; conditions found for {n_cond} of "
                            f"{len(board.state['record']['series'])} series", n_series=len(board.state["record"]["series"]))]
            # legend entries the rules got nothing from (caption conditions don't count: they are shared)
            unread = [s for s in board.state["record"]["series"]
                      if s.get("name") and not any(c["source"] == "legend" for c in s["conditions"])]
            if board.use_llm and unread and board.count("ask_llm") <= 1:
                out.append(self.say("llm", "ask_conditions", f"{len(unread)} legend entr(ies) the rules could not read",
                                    texts=[s["name"] for s in unread], caption=cap.get("text", "")))
            return out

        if msg.kind == "find_unit":
            rec = board.state["record"]
            cap = (board.state.get("caption") or {}).get("text", "")
            found = []
            for s in rec["series"]:
                for ax in ("x", "y"):
                    a = s.get(ax)
                    if a and a.get("label") and not a.get("unit"):
                        u = unit_from_caption(cap, a["label"])
                        if u:
                            a["unit"], a["quantity"] = u, dimension_name(u)
                            s["notes"].append(f"{ax} unit '{u}' taken from the caption")
                            found.append(f"{ax}:{u}")
            return [self.say("checker", "unit_answer",
                             "units found in caption: " + ", ".join(sorted(set(found))) if found else "caption gives no unit",
                             found=sorted(set(found)))]

        if msg.kind == "conditions_suggested":
            rec = board.state["record"]
            sug = msg.content.get("suggested", {})
            for s in rec["series"]:
                extra = sug.get(s.get("name") or "", [])
                if extra:
                    s["conditions"] = merge(s["conditions"], extra)
                    s["notes"].append(f"conditions from the LLM agent (consensus {extra[0].get('consensus')})")
            return [self.say("checker", "context_ready", f"added LLM conditions for {len(sug)} legend entr(ies)",
                             n_series=len(rec["series"]))]
        return []
