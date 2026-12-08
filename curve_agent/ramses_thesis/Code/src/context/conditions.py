"""Experimental conditions from short texts: legend entries, captions, panel titles, axis labels.

A curve labelled "T = 300 K" in a figure captioned "Ti-6Al-4V aged 8 h" was measured at 300 K, on
Ti-6Al-4V, after 8 h of ageing. Those values are what turns a curve into a usable training row.

    parse_conditions("T = 300 K")  -> [{'name': 'T', 'value': 300.0, 'unit': 'K', 'quantity': 'temperature', ...}]
    parse_conditions("10 min")     -> [{'name': 'time', 'value': 10.0, 'unit': 'min', ...}]

Rules only. Free-text conditions in method sections ("annealed at 450 °C for two hours") are partly
covered; reading them reliably is a candidate for the optional AI agent (docs/datasets_and_agents.md).
"""
import re

from src.context.units import convert, dimension_name, parse_unit

NUM = r"[-+−]?\d+(?:[.,]\d+)?(?:\s*[x×]\s*10\^?[-−]?\d+|[eE][-+]?\d+)?"
UNIT_CHARS = r"[A-Za-z°℃µμΩÅ%/\.\-\d²³⁻^·]*"

# "T = 300 K", "γ = 0.1", "Vrms = 0.5V", "JAA/JBB=1.00", "x=0.2"
ASSIGN = re.compile(r"(?P<name>[A-Za-zα-ωΑ-Ω][\w/αβγδεθλμνστφψωΔ+\-]*?)\s*[=:]\s*(?P<val>" + NUM + r")\s*(?P<unit>" + UNIT_CHARS + ")")
# "450 °C", "10 min", "300K", "8 h"
VALUE_UNIT = re.compile(r"(?<![\w.])(?P<val>" + NUM + r")\s*(?P<unit>°\s?[CF]|℃|[A-Za-zµμΩÅ%][A-Za-z°µμΩÅ%/\.\-\d²³⁻^·]*)")
ORDINAL = re.compile(r"(?<!\w)(?P<n>\d+)(?:st|nd|rd|th)\b(?:\s*cycle)?", re.I)
C_RATE = re.compile(r"(?<![\w.])(?P<val>\d+(?:\.\d+)?)\s?C(?![a-zA-Z°])")
BATTERY_WORDS = re.compile(r"charg|discharg|\brate\b|cycl|batter|cathode|anode|capacity", re.I)
CYCLE = re.compile(r"\bcycle\s*#?\s*(?P<n>\d+)\b", re.I)
# chemical formulas (LiFePO4, HoCo2, Ga2O3) and alloy grades (Ti-6Al-4V, 6061-T6, 316L, Inconel 718)
ELEM = r"(?:H|He|Li|Be|B|C|N|O|F|Ne|Na|Mg|Al|Si|P|S|Cl|Ar|K|Ca|Sc|Ti|V|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|Rb|Sr|Y|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|I|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu|Hf|Ta|W|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi)"
FORMULA = re.compile(r"(?<![A-Za-z])(?:" + ELEM + r"[\d.]*){2,}(?![a-z])")
ALLOY = re.compile(r"\b(?:Ti-\d+Al-\d+V|\d{4}-T\d+|\d{3}L|Inconel\s*\d{3}|AISI\s*\d{3,4}\w*|SS\s*\d{3}\w*|Al\s?\d{4}|AA\d{4})\b")

# Words that look like units but are not (avoid "10 mA" being fine but "3 Fig" etc.)
NOT_UNITS = {"fig", "figure", "and", "or", "of", "in", "to", "at", "with", "the", "a", "b", "c", "d", "e", "i", "ii"}


def _num(s):
    s = s.replace("−", "-").replace(",", ".").replace(" ", "")
    m = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)(?:[x×]10\^?([-−]?\d+))?", s)
    if m:
        v = float(m.group(1))
        return v * 10 ** int(m.group(2).replace("−", "-")) if m.group(2) else v
    try:
        return float(s)
    except ValueError:
        return None


def _unit_ok(u):
    u = u.strip().rstrip(".,;)")
    if not u or u.lower() in NOT_UNITS:
        return None
    return u if parse_unit(u) is not None else None


def parse_conditions(text, source="text"):
    """All conditions found in a short text, without duplicates."""
    if not text:
        return []
    t = " ".join(str(text).split())
    # concentrations lose their superscript minus in PDF text: "0.001 mol dm3" means mol dm⁻³
    t = re.sub(r"\b(mol|mmol|μmol|g|mg|kg)\s+(dm|cm|m)\s?3\b", r"\1/\g<2>3", t)
    out, spans = [], []

    def add(name, val, unit, span):
        if val is None or any(a <= span[0] < b for a, b in spans):
            return
        spans.append(span)
        q = dimension_name(unit) if unit else None
        rec = {"name": name, "value": val, "unit": unit or None, "quantity": q, "source": source, "text": t}
        u = parse_unit(unit) if unit else None
        if u is not None:
            si = val * u.factor + u.offset
            rec["si_value"] = si
        out.append(rec)

    for m in ASSIGN.finditer(t):
        unit = _unit_ok(m.group("unit")) if m.group("unit") else None
        add(m.group("name"), _num(m.group("val")), unit, m.span())
    for m in VALUE_UNIT.finditer(t):
        unit = _unit_ok(m.group("unit"))
        if unit is None:
            continue
        glued = m.group(0)[len(m.group("val")):][:1] not in (" ", " ")
        if glued and re.search(r"\d", unit):
            continue                       # sample codes such as "46S4", "6061T6", not value + unit
        pu = parse_unit(unit)
        if pu is None or any(abs(p) > 3 for _, p in pu.dims):
            continue
        q = dimension_name(unit)
        add(q if q not in (None, "other") else unit, _num(m.group("val")), unit, m.span())
    # "0.1 C" is a charge rate in battery papers; a bare "C" is never read as Celsius (too ambiguous:
    # coulomb, C-rate, Celsius). Only taken as C-rate when the text is about charging.
    if BATTERY_WORDS.search(t):
        for m in C_RATE.finditer(t):
            add("C-rate", _num(m.group("val")), None, m.span())
    for rx in (CYCLE, ORDINAL):
        for m in rx.finditer(t):
            add("cycle", float(m.group("n")), None, m.span())
    for rx, kind in ((ALLOY, "material"), (FORMULA, "material")):
        for m in rx.finditer(t):
            s = m.group(0)
            if rx is FORMULA:
                elements = set(re.findall(ELEM, s))
                if len(elements) < 2 or (s.isupper() and len(s) <= 3):
                    continue                   # "HHHH", "CO", "NO" are not compounds here
            if any(a <= m.start() < b for a, b in spans):
                continue
            spans.append(m.span())
            out.append({"name": "material", "value": s, "unit": None, "quantity": "material", "source": source, "text": t})
    return out


def merge(*lists):
    """Combine conditions from several sources; earlier sources win for the same quantity/name."""
    seen, out = set(), []
    for lst in lists:
        for c in lst:
            key = (c["quantity"] or c["name"], str(c["value"]))
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
    return out


def to_unit(cond, unit):
    """The condition's value in another unit (None if incompatible)."""
    if cond.get("unit") is None:
        return cond["value"] if unit in (None, "", "-") else None
    return convert(cond["value"], cond["unit"], unit)
