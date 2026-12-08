"""Turn a researcher's request into a query the pipeline can answer.

    "extract the mechanical properties of Ti-6Al-4V"
      -> {"properties": ["yield strength", "ultimate tensile strength", ...],
          "materials": ["Ti-6Al-4V"], "versus": [], "sources": ["tables", "figures", "text"],
          "unmatched": [], "method": "rules"}

Rules first (property dictionary definitions/properties.json: names, synonyms, groups such as
"mechanical"); materials with the alloy/formula patterns of src/context/conditions.py. When the rules
find no property, an optional language model can be asked (src/ask/llm.py), off by default.
"""
import json
import os
import re

from src.common import paths

PROPERTIES = os.path.join(paths.ROOT, "definitions", "properties.json")
_DICT = None

# words that are never materials even though they look like formulas (capitals + digits)
NOT_MATERIAL = {"I", "A", "UTS", "YS", "EL", "HV", "HRC", "SEM", "TEM", "XRD", "DFT", "ML", "PDF", "MPa", "GPa"}
ALLOY = re.compile(r"\b(?:(?:AA|AISI|SS|Inconel)\s?\d{3,4}[A-Z]?(?:-T\d+)?|[A-Z][a-z]?\d*(?:\.\d+)?[-–][A-Z0-9][\w.\-–]*|[A-Z][a-z]?(?:\d+(?:\.\d+)?)?(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?){1,6}|(?:AA|AISI|SS|Inconel|Ti|Al|Mg)\s?\d{3,4}[A-Z]?\d*(?:-T\d+)?)\b")
SOURCE_WORDS = {"tables": ["table", "tables"], "figures": ["figure", "figures", "graph", "graphs", "plot", "plots", "curve", "curves"],
                "text": ["text", "abstract"]}


def dictionary():
    global _DICT
    if _DICT is None:
        with open(PROPERTIES, encoding="utf-8") as f:
            _DICT = json.load(f)
        _DICT["by_name"] = {p["name"]: p for p in _DICT["properties"]}
    return _DICT


def norm(s):
    return re.sub(r"[^a-z0-9α-ωµ%]+", " ", (s or "").lower().replace("’", "'").replace("'", "")).strip()


def _contains(text, phrase):
    return f" {norm(phrase)} " in f" {norm(text)} "


def find_properties(text):
    """Properties named in free text, longest phrases first, plus expanded groups."""
    d = dictionary()
    found, spans = [], []
    t = norm(text)
    for g, members in d["groups"].items():
        if re.search(rf"\b{g}\b", t):
            found += [m for m in members if m not in found]
    cands = []
    for p in d["properties"]:
        for s in [p["name"]] + p["synonyms"]:
            cands.append((norm(s), p["name"]))
    for phrase, name in sorted(cands, key=lambda c: -len(c[0])):
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", t):
            if any(a <= m.start() < b for a, b in spans):
                continue                                    # inside a longer phrase already matched
            spans.append((m.start(), m.end()))
            if name not in found:
                found.append(name)
    # upper-case symbols the researcher typed: "YS and UTS of ..."
    for p in d["properties"]:
        for sym in p["symbols"]:
            if len(sym) >= 2 and re.search(rf"(?<![\w]){re.escape(sym)}(?![\w])", text) and p["name"] not in found:
                found.append(p["name"])
    return found


def find_materials(text):
    out = []
    # quoted names first: "of 'Fe-Mn-Al-C steel'"
    for m in re.finditer(r"[\"“']([^\"”']{2,40})[\"”']", text):
        out.append(m.group(1).strip())
    for m in ALLOY.finditer(text):
        tok = m.group(0)
        if tok in NOT_MATERIAL or tok in out or len(tok) < 2:
            continue
        if not re.search(r"[A-Z]", tok) or (not re.search(r"\d|[-–]", tok) and len(re.findall(r"[A-Z]", tok)) < 2):
            continue                                        # plain words; need digits, a dash, or ≥2 elements
        out.append(tok)
    for phrase in ("high entropy alloy", "high-entropy alloy", "steel", "aluminum alloy", "aluminium alloy",
                   "magnesium alloy", "titanium alloy", "copper", "nanowire", "composite", "superalloy"):
        if phrase in text.lower() and phrase not in [o.lower() for o in out]:
            out.append(phrase)
    return out


def find_versus(text):
    """'... versus temperature', '... as a function of Si content', '... vs. aging time'."""
    m = re.search(r"\b(?:vs\.?|versus|as a function of|against|depending on|with respect to)\s+([a-zA-Z][\w\s\-]{2,40}?)(?:[,.;?]|\s(?:and|of|for|in|from)\b|$)", text)
    return [m.group(1).strip()] if m else []


def parse(prompt, llm=None):
    props = find_properties(prompt)
    t = prompt.lower()
    sources = [k for k, words in SOURCE_WORDS.items() if any(re.search(rf"\b{w}\b", t) for w in words)]
    q = {"prompt": prompt, "properties": props, "materials": find_materials(prompt), "versus": find_versus(prompt),
         "sources": sources or ["tables", "figures", "text"], "method": "rules", "unmatched": []}
    if not props and llm is not None:
        try:
            got = llm.parse_prompt(prompt, [p["name"] for p in dictionary()["properties"]])
        except Exception as e:                     # a failing model must not break the request
            q["unmatched"].append(f"language model failed: {type(e).__name__}: {e}")
            return q
        known = dictionary()["by_name"]
        q["properties"] = [p for p in got.get("properties", []) if p in known]
        q["unmatched"] += [p for p in got.get("properties", []) if p not in known]
        q["materials"] = q["materials"] or got.get("materials", [])
        q["method"] = f"llm ({llm.name})"
    return q
