"""Strict file boundary for the frozen SI decoder in deck.py."""

import math
import shlex
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import rock_fluid, scal
from .deck import parse_compositional as _decode
from .stability import StepGuard

# Section names with implicit values, as opposed to named rows under *GRID etc.
_SINGLE = set("MODEL FLUID PHASEID VISCOR TEMPERATURE PVTW ZINIT SATNUM SCAL_REGIONS".split())
_ROWS = {"SWT", "SLT", "WELLS", "INJECTION"}
_GROUP = {
    "GRID": "CART DX DY DZ TOP LAYER_DZ",
    "PROPERTIES": "POR PERMI PERMJ PERMK CPOR PRPOR SATNUM SCAL_REGIONS",
    "ROCKFLUID": "COREY GAS_COREY SATNUM SCAL_REGIONS",
    "INITIAL": "TEMPERATURE PINIT PINIT_K SWINIT FEED ZINIT STP STT DENWS PHASEID VISCOR",
    "SCHEDULE": "TMAX DT_INIT DT_MAX DT_MIN DT_EVENT_FRACTION MAX_CUTS MAX_STEPS REPORT_DAYS EVENT",
}
_FIELDS = {k: set(v.split()) for k, v in _GROUP.items()}
_WIDTH = dict(CART=3, COREY=6, GAS_COREY=4, PVTW=4, SWT=3, SLT=3)
_VARIABLE = {"LAYER_DZ", "PINIT_K", "REPORT_DAYS", "ZINIT"}
_FILES = {"FLUID", "SCAL_REGIONS", "POR", "PERMI", "PERMJ", "PERMK", "SATNUM"}


class DeckError(ValueError):
    """A diagnostic that can also be consumed by automation."""

    def __init__(self, source, line, keyword, message, previous=None):
        self.location = dict(source=str(source), line=line, keyword=keyword)
        if previous is not None:
            self.location["previous_line"] = previous
            message += f" (first defined on line {previous})"
        super().__init__(f"{source}:{line}: {keyword}: {message}")


def _check_values(key, a):
    if key in ("WELLS", "INJECTION"):
        if key == "INJECTION":
            if len(a) < 2:
                raise ValueError("expected a name and composition")
            numbers = a[1:]
        else:
            if len(a) not in (9, 10):
                raise ValueError("expected name kind i j k1 k2 radius control target [limit]")
            for v in a[2:6]:
                int(v)
            if a[1].upper() not in ("PROD", "WINJ", "GINJ") or a[7].upper() not in ("RATE", "BHP"):
                raise ValueError("expected PROD/WINJ/GINJ and RATE/BHP")
            if len(a) == 10 and a[7].upper() != "RATE":
                raise ValueError("only RATE accepts a BHP limit")
            numbers = [a[6], *a[8:]]
    elif key == "EVENT":
        if len(a) not in (3, 4) or (a[2].upper(), len(a)) not in {
            ("SHUT", 3), ("OPEN", 3), ("BHP", 4), ("RATE", 4)
        }:
            raise ValueError("expected time well SHUT|OPEN or time well RATE|BHP value")
        numbers = [a[0], *a[3:]]
    else:
        width = _WIDTH.get(key, 1)
        if not a or (key not in _VARIABLE and len(a) != width):
            raise ValueError(f"expected {width} value(s), received {len(a)}")
        if key == "MODEL":
            if a != ["COMPOSITIONAL"]:
                raise ValueError("expected COMPOSITIONAL")
            return
        if key in ("PHASEID", "VISCOR"):
            choices = ("LEGACY", "TCMIX") if key == "PHASEID" else ("LBC", "HZYT")
            if a[0].upper().removeprefix("*") not in choices:
                raise ValueError(f"expected one of {choices}")
            return
        if key in _FILES:
            path = a[0].strip('"')
            if not path:
                raise ValueError("empty path")
            if key in ("FLUID", "SCAL_REGIONS") or path.endswith(".npy"):
                return
        if key in ("CART", "FEED", "MAX_STEPS", "MAX_CUTS"):
            for v in a:
                int(v)
        numbers = a
    if not all(math.isfinite(float(v)) for v in numbers):
        raise ValueError("nonfinite value")
    if key == "SWINIT" and not 0 <= float(a[0]) < 1:
        raise ValueError("expected saturation in [0, 1)")
    if key in ("CART", "DX", "DY", "DZ", "PINIT", "PRPOR", "TMAX", "DT_INIT", "DT_MAX", "STP"):
        if min(map(float, a)) <= 0:
            raise ValueError("expected positive values")
    if key in ("TEMPERATURE", "STT") and float(a[0]) <= -273.15:
        raise ValueError("temperature must exceed absolute zero")


def parse_compositional(text, folder, *, source="<deck>"):
    lines = {}
    files = {}
    section = None
    empty = None
    for number, raw in enumerate(text.splitlines(), 1):
        try:
            words = shlex.split(raw, comments=True, posix=False)
        except ValueError as exc:
            raise DeckError(source, number, section or "MODEL", str(exc)) from exc
        if not words:
            continue
        if words[0].startswith("*"):
            header = words.pop(0)[1:].upper()
            if header not in _FIELDS and header not in _SINGLE and header not in _ROWS:
                raise DeckError(source, number, header, "unknown section")
            # *ROCKFLUID is also a structural header introducing the tables.
            if empty and not (section == "ROCKFLUID" and header in ("SWT", "SLT", "SCAL_REGIONS")):
                raise DeckError(source, empty, section, "empty section")
            section, empty = header, number
            if not words:
                continue
        if section is None:
            raise DeckError(source, number, words[0], "expected a section header")
        empty = None
        if section in _FIELDS:
            key = words.pop(0).upper()
            if key not in _FIELDS[section]:
                raise DeckError(source, number, key, f"unknown or misplaced field under *{section}")
        else:
            key = section
        if key in _FILES and words:
            files.setdefault(Path(folder) / words[0].strip('"'), key)
        if key in ("WELLS", "INJECTION"):
            ident = (key, words[0])
        elif key in ("SWT", "SLT", "EVENT"):
            ident = None
        else:
            ident = key
        if ident is not None:
            if ident in lines:
                raise DeckError(source, number, key, f"duplicate {ident}", lines[ident])
            lines[ident] = number
        lines.setdefault(key, number)
        try:
            _check_values(key, words)
        except (ValueError, OverflowError) as exc:
            raise DeckError(source, number, key, str(exc)) from exc
    if empty:
        raise DeckError(source, empty, section, "empty section")
    if "MODEL" not in lines:
        raise DeckError(source, 1, "MODEL", "missing *MODEL COMPOSITIONAL")
    alternatives = [
        ({"PINIT"}, {"PINIT_K"}),
        ({"COREY", "GAS_COREY"}, {"SWT", "SLT"}, {"SCAL_REGIONS"}),
    ]
    for groups in alternatives:
        first = [min((lines[k], k) for k in group if k in lines)
                 for group in groups if not group.isdisjoint(lines)]
        if len(first) > 1:
            (previous, old), (current, new) = sorted(first)[:2]
            raise DeckError(source, current, new, f"conflicts with {old}", previous)

    try:
        case = _decode(text, folder)
        StepGuard(case)
        if "COREY" in case:
            rock_fluid.stone(np.array([case["SWINIT"]]), np.zeros(1), case["COREY"], case["GAS_COREY"])
        if "satnum" in case or "scal_regions" in case:
            scal.region_data(SimpleNamespace(n=math.prod(case["CART"])), case)
        return case
    except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError) as exc:
        # Keep the original decoder's range and cross-record checks authoritative.
        message = str(exc)
        tokens = set(message.upper().replace(":", " ").split())
        key = next((k for k in lines if isinstance(k, str) and k in tokens), None)
        if isinstance(exc, OSError) and exc.filename:
            key = files.get(Path(exc.filename), key)
        if "completion outside CART" in message:
            well = message.rsplit(":", 1)[0]
            raise DeckError(source, lines[("WELLS", well)], "WELLS", message) from exc
        if not key and "mole fractions" in message:
            key = "ZINIT" if "ZINIT" in lines else "INJECTION"
        if not key and "event" in message.lower():
            key = "EVENT"
        if not key and "corey" in message.lower():
            key = "SCAL_REGIONS" if "SCAL_REGIONS" in lines else "COREY"
        raise DeckError(source, lines.get(key, 1), key or "MODEL", message) from exc
