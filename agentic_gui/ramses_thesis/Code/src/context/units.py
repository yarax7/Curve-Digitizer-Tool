"""Units: parse unit text from axis labels, legends and captions; check dimensions; convert.

Small and dependency-free on purpose (no pint): it covers the units engineering figures use, and
anything it cannot parse is reported as unknown instead of guessed.

    parse_unit("mA cm-2")          -> Unit(dims={'I': 1, 'L': -2}, factor=10.0, ...)
    convert(450, "°C", "K")        -> 723.15
    dimension_name("MPa")          -> "stress"
"""
import math
import re
from dataclasses import dataclass, field

# --- base dimensions: L length, M mass, T time, I current, Th temperature, N amount
# pseudo-dimensions keep incompatible "dimensionless" quantities apart:
#   frac (strain, %, ratios), comp (wt%, at%), arb (a.u.), angle, dpa, count (cycles)


@dataclass(frozen=True)
class Unit:
    dims: tuple                 # sorted ((dimension, power), ...)
    factor: float               # multiply a value by this to get base units
    offset: float = 0.0         # temperature scales only: base = value * factor + offset
    text: str = field(default="", compare=False)

    @property
    def dim_dict(self):
        return dict(self.dims)


def _u(dims, factor=1.0, offset=0.0):
    return (tuple(sorted(dims.items())), factor, offset)


_N = {"M": 1, "L": 1, "T": -2}                                   # newton
_J = {"M": 1, "L": 2, "T": -2}
_W = {"M": 1, "L": 2, "T": -3}
_C = {"I": 1, "T": 1}
_V = {"M": 1, "L": 2, "T": -3, "I": -1}
_OHM = {"M": 1, "L": 2, "T": -3, "I": -2}
_S = {"M": -1, "L": -2, "T": 3, "I": 2}
_PA = {"M": 1, "L": -1, "T": -2}
_TESLA = {"M": 1, "T": -2, "I": -1}

# symbol -> (dims, factor to base, offset). Base units: m, kg, s, A, K, mol.
BASE = {
    "m": _u({"L": 1}), "g": _u({"M": 1}, 1e-3), "s": _u({"T": 1}), "A": _u({"I": 1}),
    "K": _u({"Th": 1}), "mol": _u({"N": 1}),
    "N": _u(_N), "Pa": _u(_PA), "J": _u(_J), "W": _u(_W), "C": _u(_C), "V": _u(_V),
    "Ω": _u(_OHM), "ohm": _u(_OHM), "S": _u(_S), "Hz": _u({"T": -1}), "T": _u(_TESLA),
    "eV": _u(_J, 1.602176634e-19), "Wh": _u(_J, 3600.0), "Ah": _u(_C, 3600.0),
    "L": _u({"L": 3}, 1e-3), "bar": _u(_PA, 1e5), "atm": _u(_PA, 101325.0),
    "psi": _u(_PA, 6894.757), "ksi": _u(_PA, 6894757.0), "Torr": _u(_PA, 133.322),
    "h": _u({"T": 1}, 3600.0), "hr": _u({"T": 1}, 3600.0), "min": _u({"T": 1}, 60.0),
    "d": _u({"T": 1}, 86400.0), "day": _u({"T": 1}, 86400.0), "Å": _u({"L": 1}, 1e-10),
    "in": _u({"L": 1}, 0.0254), "Oe": _u({"I": 1, "L": -1}, 79.5775), "emu": _u({"I": 1, "L": 2}, 1e-3),
    "cal": _u(_J, 4.184), "dpa": _u({"dpa": 1}), "cycle": _u({"count": 1}), "cycles": _u({"count": 1}),
}
PREFIX = {"p": 1e-12, "n": 1e-9, "μ": 1e-6, "µ": 1e-6, "u": 1e-6, "m": 1e-3, "c": 1e-2, "d": 1e-1,
          "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}

# whole-string units that are not products of the above
SPECIAL = {
    "°C": _u({"Th": 1}, 1.0, 273.15), "℃": _u({"Th": 1}, 1.0, 273.15), "oC": _u({"Th": 1}, 1.0, 273.15),
    "degC": _u({"Th": 1}, 1.0, 273.15), "C": _u({"Th": 1}, 1.0, 273.15),   # bare "C" on an axis = Celsius
    "°F": _u({"Th": 1}, 5 / 9, 273.15 - 32 * 5 / 9), "F": _u({"Th": 1}, 5 / 9, 273.15 - 32 * 5 / 9),
    "%": _u({"frac": 1}, 0.01), "-": _u({"frac": 1}), "": None,
    "wt%": _u({"comp": 1}, 0.01), "wt.%": _u({"comp": 1}, 0.01), "at%": _u({"comp": 1}, 0.01),
    "at.%": _u({"comp": 1}, 0.01), "vol%": _u({"comp": 1}, 0.01),
    "a.u.": _u({"arb": 1}), "au": _u({"arb": 1}), "arb. units": _u({"arb": 1}), "arb.u.": _u({"arb": 1}),
    "counts": _u({"arb": 1}), "cps": _u({"arb": 1}),
    "°": _u({"angle": 1}), "deg": _u({"angle": 1}), "degree": _u({"angle": 1}), "rad": _u({"angle": 1}, 180 / math.pi),
    "HV": _u(_PA, 9.80665e6),          # Vickers hardness number ~ kgf/mm² (conventional conversion)
    "ppm": _u({"frac": 1}, 1e-6),
}

NAMES = [  # dimension -> quantity name (first match wins)
    ({"Th": 1}, "temperature"), ({"T": 1}, "time"), (_PA, "stress"), ({"frac": 1}, "fraction"),
    ({"L": 1}, "length"), ({"I": 1}, "current"), ({"I": 1, "L": -2}, "current density"), (_V, "potential"),
    ({"T": -1}, "frequency"), (_J, "energy"), (_W, "power"), (_OHM, "resistance"),
    ({"M": -1, "L": -3, "T": 3, "I": 2}, "conductivity"), (_C, "charge"), ({"I": 1, "T": 1, "M": -1}, "specific capacity"),
    ({"M": 1}, "mass"), ({"comp": 1}, "composition"), ({"arb": 1}, "intensity"), ({"angle": 1}, "angle"),
    ({"dpa": 1}, "dose"), ({"count": 1}, "count"), ({"L": -1}, "wavenumber"), (_N, "force"), (_TESLA, "magnetic field"),
    ({"I": 1, "L": -1}, "magnetic field strength"), ({"M": 1, "L": -3}, "density"),
    ({"M": 1, "L": 1, "T": -3, "I": -1}, "electric field"), ({"L": 2, "T": -2, "Th": -1}, "specific heat"),
    ({"I": 1, "T": 1, "L": -2}, "charge density"), ({"M": 1, "L": 4, "T": -3, "I": -2}, "area resistance"),
    ({"N": 1, "L": -3}, "concentration"),
]

# potentials are often quoted against a reference electrode: "V vs SCE", "V x SCE", "V vs. Li/Li+"
REFERENCE = re.compile(r"\s*(?:vs\.?|versus|x)\s*(SCE|RHE|SHE|NHE|Ag/AgCl|Li/Li\+|Li\+/Li|Hg/HgO|Na/Na\+)\s*$", re.I)


def reference_electrode(text):
    m = REFERENCE.search(text or "")
    return m.group(1) if m else None

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _clean(s):
    s = s.strip().strip("()[]{}").strip()
    s = s.replace("−", "-").replace("–", "-").replace("·", " ").replace("⋅", " ").replace("×", " ").replace("*", " ")
    s = s.translate(_SUP).replace("^", "")
    return re.sub(r"\s+", " ", s)


def _token(tok):
    """'cm2' -> (dims, factor) ; exponent may be negative ('cm-2')."""
    m = re.fullmatch(r"([^\d\-+]+?)(-?\d+)?", tok)
    if not m:
        return None
    sym, exp = m.group(1), int(m.group(2) or 1)
    cand = None
    if sym in BASE:
        cand = BASE[sym]
    else:
        for p in sorted(PREFIX, key=len, reverse=True):
            if sym.startswith(p) and sym[len(p):] in BASE and sym[len(p):] not in ("h", "min", "d", "day", "hr", "cycle", "cycles", "dpa"):
                d, f, _ = BASE[sym[len(p):]]
                cand = (d, f * PREFIX[p], 0.0)
                break
    if cand is None:
        return None
    dims, f, _ = cand
    return {k: v * exp for k, v in dims}, f ** exp


def parse_unit(text):
    """Unit for a unit string, or None if it is not understood."""
    if text is None:
        return None
    s = _clean(REFERENCE.sub("", text))
    if s in SPECIAL:
        v = SPECIAL[s]
        return None if v is None else Unit(v[0], v[1], v[2], s)
    low = s.lower()
    for k, v in SPECIAL.items():
        if k and v and low == k.lower() and k not in ("C", "F", "-"):
            return Unit(v[0], v[1], v[2], s)
    num, _, den = s.partition("/")
    parts = [(t, 1) for t in num.split()] + [(t, -1) for t in den.replace("(", " ").replace(")", " ").split()]
    if not parts:
        return None
    dims, factor = {}, 1.0
    for tok, sign in parts:
        if tok in ("1",):
            continue
        r = _token(tok)
        if r is None:
            return None
        d, f = r
        for k, v in d.items():
            dims[k] = dims.get(k, 0) + v * sign
        factor *= f ** sign
    dims = {k: v for k, v in dims.items() if v}
    if not dims:
        return None
    return Unit(tuple(sorted(dims.items())), factor, 0.0, s)


def same_dimension(a, b):
    ua, ub = (parse_unit(a) if isinstance(a, str) else a), (parse_unit(b) if isinstance(b, str) else b)
    return ua is not None and ub is not None and ua.dims == ub.dims


def convert(value, from_unit, to_unit):
    """Convert a value; None when the units are unknown or incompatible."""
    a, b = parse_unit(from_unit), parse_unit(to_unit)
    if a is None or b is None or a.dims != b.dims:
        return None
    base = value * a.factor + a.offset
    return (base - b.offset) / b.factor


def dimension_name(unit):
    u = parse_unit(unit) if isinstance(unit, str) else unit
    if u is None:
        return None
    d = u.dim_dict
    for dims, name in NAMES:
        if d == {k: v for k, v in dims.items()}:
            return name
    return "other"
