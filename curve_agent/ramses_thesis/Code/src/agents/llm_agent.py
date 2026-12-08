"""LLMAgent (optional): reads legend entries the rules could not parse, with Claude.

Asked k times (default 3); a condition is kept only if at least `agree` of the k answers give the
same name/value/unit (Elhuyar's iterative consensus scoring). Its answers are suggestions: they
are marked with their source and consensus and go to the review sheet like everything else.

Off unless a Claude backend is configured (src/step3_extraction/vlm.py: API key or `claude` CLI).
"""
import json
from collections import Counter

from src.agents.base import Agent

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "conditions": {"type": "array", "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "value": {"type": ["number", "string"]},
                               "unit": {"type": ["string", "null"]}},
                "required": ["name", "value", "unit"], "additionalProperties": False}}},
        "required": ["text", "conditions"], "additionalProperties": False}}},
    "required": ["items"],
    "additionalProperties": False,
}
PROMPT = ("These are legend entries from a figure in a materials/engineering paper, with the figure "
          "caption for context. For each legend entry, list the experimental conditions it states "
          "(e.g. temperature, time, composition, sample name, cycle number) as name/value/unit. "
          "Use only what the text says; return an empty list when it states none.")


def _ask_once(client, model, texts, caption):
    content = f"{PROMPT}\n\nCaption: {caption}\n\nLegend entries:\n" + "\n".join(f"- {t}" for t in texts)
    r = client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": content}],
                               output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
    if r.stop_reason in ("refusal", "max_tokens"):
        return None
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def consensus(answers, agree):
    """{legend text: [conditions agreed by >= agree answers]}"""
    votes = {}
    for ans in answers:
        for item in (ans or {}).get("items", []):
            for c in item.get("conditions", []):
                key = (str(c["name"]).strip(), str(c["value"]).strip(), (c.get("unit") or "").strip())
                votes.setdefault(item["text"], Counter())[key] += 1
    out = {}
    for text, cnt in votes.items():
        keep = []
        for (name, value, unit), n in cnt.items():
            if n >= agree:
                try:
                    v = float(value)
                except ValueError:
                    v = value
                keep.append({"name": name, "value": v, "unit": unit or None, "quantity": None,
                             "source": "llm", "consensus": f"{n}/{len(answers)}", "text": text})
        if keep:
            out[text] = keep
    return out


class LLMAgent(Agent):
    name = "llm"

    def __init__(self, client=None, model=None, k=3, agree=2):
        self.client, self.model, self.k, self.agree = client, model, k, agree

    def handle(self, msg, board):
        if msg.kind != "ask_conditions":
            return []
        from src.step3_extraction import vlm
        client = self.client
        if client is None:
            if vlm.available() != "api":
                return [self.say("context", "conditions_suggested", "no Claude API configured: skipped", suggested={})]
            import anthropic
            from src.common.net import use_system_certs
            use_system_certs()
            client = anthropic.Anthropic()
        model = self.model or vlm.DEFAULT_MODEL
        answers = []
        for _ in range(self.k):
            try:
                answers.append(_ask_once(client, model, msg.content["texts"], msg.content.get("caption", "")))
            except Exception as e:                       # an optional helper never breaks the run
                return [self.say("context", "conditions_suggested", f"LLM call failed: {type(e).__name__}", suggested={})]
        sug = consensus(answers, self.agree)
        return [self.say("context", "conditions_suggested",
                         f"{self.k} runs; consensus conditions for {len(sug)} of {len(msg.content['texts'])} entries",
                         suggested=sug)]
