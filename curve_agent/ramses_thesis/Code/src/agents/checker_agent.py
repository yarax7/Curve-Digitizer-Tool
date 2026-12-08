"""CheckerAgent: checks every result and sends work back when something looks wrong.

Checks
  * curve hopping on image traces (verifier jump rate)      -> ask FigureAgent to re-trace stricter
  * vector result the verifier doubts                       -> ask FigureAgent for the image method
                                                               and compare (agreement raises confidence)
  * axis without a unit                                     -> ask ContextAgent to look in the caption
  * physically impossible values (negative absolute temperature, negative values on a log axis)
Each kind of request is sent at most MAX_ROUNDS times per figure, so the conversation always ends.
"""
import numpy as np

from src.agents.base import Agent
from src.context.units import convert, parse_unit
from src.dataset.records import status_for

MAX_ROUNDS = 2
JUMP_LIMIT = 0.05


def jump_rates(res):
    return ((res or {}).get("verification") or {}).get("trace_jump_rate") or {}


def agreement_pct(a_res, c_res):
    """Median distance (% of axis span) from image-traced points to the vector curves."""
    from src.evaluation.vector_as_gt import compare
    _, trace, _, _ = compare(a_res, c_res)
    return float(np.median(trace)) if trace else None


class CheckerAgent(Agent):
    name = "checker"

    def _plausibility(self, rec):
        notes = 0
        for s in rec["series"]:
            for ax, idx in (("x", 0), ("y", 1)):
                a = s.get(ax) or {}
                vals = [p[idx] for p in s["points"]]
                if not vals:
                    continue
                if a.get("quantity") == "temperature" and parse_unit(a.get("unit") or ""):
                    lo = convert(min(vals), a["unit"], "K")
                    if lo is not None and lo < -1e-6:
                        s["notes"].append(f"{ax}: below absolute zero ({min(vals)} {a['unit']})")
                        s["confidence"] = min(s["confidence"], 0.3)
                        notes += 1
                if a.get("scale") == "log" and min(vals) <= 0:
                    s["notes"].append(f"{ax}: non-positive value on a log axis")
                    s["confidence"] = min(s["confidence"], 0.4)
                    notes += 1
            s["status"] = status_for(s["confidence"])
        return notes

    def handle(self, msg, board):
        res = board.state.get("result")
        rec = board.state.get("record")

        if msg.kind == "context_ready":
            out = []
            hopping = [sid for sid, r in jump_rates(res).items() if r > JUMP_LIMIT]
            # stricter colour re-tracing only applies to the colour rules, not to the curve model
            if res and res["tier"] == "C_raster" and hopping and board.count("retry_raster") <= MAX_ROUNDS:
                scale = 0.6 ** board.state["counts"]["retry_raster"]
                return [self.say("figure", "retry_raster",
                                 f"{len(hopping)} trace(s) jump between curves: re-trace with stricter colours (x{scale:.2f})",
                                 tol_scale=scale, series=hopping)]
            if res and res["tier"].startswith(("A", "B")) and (res.get("verification") or {}).get("needs_review") \
                    and board.count("alternative") <= 1:
                return [self.say("figure", "alternative", "vector result doubtful: cross-check with the image method")]
            no_unit = [1 for s in rec["series"] for ax in ("x", "y") if (s.get(ax) or {}).get("label") and not (s.get(ax) or {}).get("unit")]
            if no_unit and board.count("find_unit") <= 1:
                return [self.say("context", "find_unit", f"{len(no_unit)} axis label(s) without a unit")]
            n = self._plausibility(rec)
            out.append(self.say("dataset", "checked", f"checks done ({n} plausibility issue(s))",
                                checks={"plausibility_issues": n}))
            return out

        if msg.kind == "extracted_retry":
            new = msg.content.get("result")
            old_max = max(jump_rates(res).values(), default=0.0)
            new_max = max(jump_rates(new).values(), default=1.0) if new else 1.0
            # adopt only a trace that hops less AND keeps every curve (fewer curves = lost data)
            if new and len(new["series"]) >= len(res["series"]) and new_max < old_max:
                board.state["result"] = new
                board.state["result_changed"] = True      # orchestrator saves the new data + overlay
                decision = f"adopted stricter trace: worst jump rate {old_max:.3f} -> {new_max:.3f}"
                return [self.say("context", "extracted", decision, decision="adopted", tier=new["tier"],
                                 n_series=len(new["series"]), round=board.state["counts"]["retry_raster"])]
            lost = new is not None and len(new["series"]) < len(res["series"])
            decision = ("kept the first trace (stricter one lost curves: "
                        f"{len(new['series'])} vs {len(res['series'])})" if lost else
                        f"kept the first trace (stricter one was not better: {old_max:.3f} vs {new_max:.3f})")
            # fall through to the remaining checks with the original result
            return [self.say("checker", "context_ready", decision, decision="kept")]

        if msg.kind == "alternative_result":
            alt = msg.content.get("result")
            agree = agreement_pct(res, alt) if alt and alt.get("series") else None
            if agree is not None and agree <= 1.0:
                for s in rec["series"]:
                    s["confidence"] = min(0.95, s["confidence"] + 0.25)
                    s["status"] = status_for(s["confidence"])
                    s["notes"].append(f"confirmed by the image method (median gap {agree:.2f}% of span)")
                note = f"image method agrees with the vector result (median gap {agree:.2f}% of span)"
            else:
                note = ("image method could not trace this figure" if agree is None
                        else f"image method disagrees (median gap {agree:.2f}% of span): keep for review")
            return [self.say("checker", "context_ready", note, agreement=agree)]

        if msg.kind == "unit_answer":
            return [self.say("checker", "context_ready", "continuing checks", found=msg.content.get("found"))]
        return []
