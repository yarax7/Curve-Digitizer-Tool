"""Optional language-model help for Ask: only for requests the rules cannot read. Off by default.

Backends behind one interface (`parse_prompt(prompt, known_properties) -> {"properties", "materials"}`):
    local   a small open model run on this computer (default Qwen/Qwen2.5-1.5B-Instruct, about 3 GB,
            free, works offline once downloaded; GPU if available)
    claude  the Anthropic API, only if ANTHROPIC_API_KEY is set (costs API credits; Claude Pro does
            not include them)

Like the LLM agent (src/agents/llm_agent.py), answers are constrained to JSON and to the property
dictionary's names; unknown names are reported, never used.

    from src.ask.llm import get_backend
    llm = get_backend("local")
"""
import json
import os
import re

LOCAL_MODEL = os.environ.get("ASK_LOCAL_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

INSTRUCTIONS = ("You map a researcher's request to properties from a fixed list. Reply with JSON only: "
                '{{"properties": [names copied exactly from the list], "materials": [material names in the request]}}. '
                "Use an empty list when nothing fits. List: {props}")


def _json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"properties": [], "materials": []}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"properties": [], "materials": []}
    return {"properties": [str(p) for p in d.get("properties", [])], "materials": [str(m) for m in d.get("materials", [])]}


class LocalLLM:
    name = "local"

    def __init__(self, model=LOCAL_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    def complete(self, system, user, max_new_tokens=160):
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def parse_prompt(self, prompt, known):
        return _json(self.complete(INSTRUCTIONS.format(props=", ".join(known)), prompt))


class ClaudeLLM:
    name = "claude"

    def __init__(self, model=None):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("ASK_CLAUDE_MODEL", "claude-haiku-4-5-20251001")

    def complete(self, system, user, max_new_tokens=300):
        msg = self.client.messages.create(model=self.model, max_tokens=max_new_tokens, system=system,
                                          messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    def parse_prompt(self, prompt, known):
        return _json(self.complete(INSTRUCTIONS.format(props=", ".join(known)), prompt))


_CACHE = {}


def get_backend(name):
    """None for 'none'/''/None; the backend otherwise (loaded once per process)."""
    if not name or name == "none":
        return None
    if name not in _CACHE:
        _CACHE[name] = {"local": LocalLLM, "claude": ClaudeLLM}[name]()
    return _CACHE[name]
