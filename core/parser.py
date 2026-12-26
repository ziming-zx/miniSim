"""Read a keyword deck. All returned dimensional values are SI."""
from pathlib import Path
import re
import shlex
import numpy as np

BAR, DAY, MD = 1e5, 86400., 9.869233e-16


def read_case(path):
    path = Path(path)
    case = parse(path.read_text(encoding="utf-8-sig"), path.parent, source=path)
    case["case_name"] = path.name
    return case


def is_graph(text):
    return bool(re.search(r"(?im)^[ \t]*GRAPH\s+",text))


def is_compositional(text):
    # Allow comments and blank lines between *MODEL and its value.
    headers = re.sub(r"#[^\r\n]*", "", text) if "#" in text else text
    return bool(re.search(r"(?im)^[ \t]*\*MODEL\s+COMPOSITIONAL\b", headers))


def parse(text, folder=".", *, source="<deck>"):
    if is_compositional(text):
        if "." in __package__:
            from ..compositional.input import parse_compositional
        else:
            from compositional.input import parse_compositional
        return parse_compositional(text, folder, source=source)
    if is_graph(text):
        if "." in __package__:
            from ..fracstudio.deck import parse_graph
        else:
            from fracstudio.deck import parse_graph
        case,dfn,source=parse_graph(text,folder)
        return dict(GRAPH=case,folder=source,text=text,dfn=Path(folder)/dfn if dfn else None,
                    MODEL="BLACK_OIL",TMAX=case.well.duration)
    c = {"wells": [], "EXPORT_GNN": False}
    tables = {"PVTO": [1, BAR, 1, .001], "PVDG": [BAR, 1, .001],
              "PVTW": [BAR, 1, 1/BAR, .001], "DENSITY": [1, 1, 1]}
    c["well_options"] = {}
    section = ""
    for line in text.splitlines():
        words = shlex.split(line, comments=True, posix=False)
        if not words:
            continue
        key, *args = words
        key = key.upper()
        if key.startswith("*"):
            section = key
        elif section == "*MODEL":
            if key not in ("TWO_PHASE", "BLACK_OIL"):
                raise ValueError("Expected TWO_PHASE or BLACK_OIL")
            c["MODEL"] = key
        elif section in ("*SWT", "*SLT", "*SWT2"):
            c.setdefault(section[1:], []).append(tuple(map(float, words)))
        elif section[1:] in tables:
            name = section[1:]
            if len(words) != len(tables[name]):
                raise ValueError(f"Invalid {name} row")
            row = np.array(words, float)*tables[name]
            if name in ("PVTW", "DENSITY"):
                c[name] = row
            else:
                c.setdefault(name, []).append(row)
        elif section == "*WELLS":
            kind, i, j, first, last, rw, control, target, *extra = args
            if extra:
                # Producer oil limit (Sm3/d), GEO factor or injector BHP limit (bar), PI.
                a, b = map(float, extra)
                c["well_options"][words[0]] = ((a/DAY, b) if kind.upper()=="PROD"
                                               else (a*BAR, b/(BAR*DAY)))
            kind = kind.upper()
            if (kind, control.upper()) not in (("INJ", "RATE"), ("WINJ", "RATE"),
                                                ("GINJ", "RATE"), ("PROD", "BHP")):
                raise ValueError("Use INJ/WINJ/GINJ RATE or PROD BHP")
            c["wells"].append((words[0], kind, int(i)-1, int(j)-1, int(first)-1,
                               int(last)-1, float(rw), float(target) *
                               (1/DAY if kind != "PROD" else BAR)))
        elif section=="*SCHEDULE" and key=="EVENT":
            from .schedule import event_row
            c.setdefault("EVENTS",[]).append(event_row(args,DAY,BAR))
        elif key == "REPORT_DAYS":
            c[key] = np.array(args, float)*DAY
        elif key == "LAYER_DZ":
            c[key] = np.array(args, float)
        elif key == "RTYPE":
            c[key] = np.load(Path(folder)/args[0].strip('"'))
        elif key == "CART":
            c[key] = tuple(map(int, args))
        elif key in ("COREY", "GAS_COREY"):
            c[key] = tuple(map(float, args))
        elif key == "EXPORT_GNN":
            c[key] = {"TRUE": True, "FALSE": False}[args[0].upper()]
        elif key in ("POR", "PERMI", "PERMJ", "PERMK"):
            value = args[-1].strip('"').strip("'")
            a = (np.load(Path(folder) / value) if value.lower().endswith(".npy")
                 else float(value))
            c[key] = a * (1 if key == "POR" else MD)
        else:
            units = {"CPOR": 1/BAR, "PRPOR": BAR, "CVO": .001/BAR,
                     "CMU": 1/BAR, "PREF": BAR, "PINIT": BAR, "COMP_OIL": 1/BAR,
                     "COMP_WATER": 1/BAR, "VISC_OIL": .001, "VISC_WATER": .001,
                     "TMAX": DAY, "DT_INIT": DAY, "DT_MAX": DAY}
            c[key] = float(args[0]) * units.get(key, 1)
    if "EVENTS" in c:
        from .schedule import validate
        names = [w[0] for w in c["wells"]]
        validate(c["EVENTS"],c["TMAX"],names)
    if c["MODEL"] == "BLACK_OIL":
        for name in ("PVTO", "PVDG"):
            c[name] = np.array(c[name])
        c.setdefault("COMP_OIL", 1e-4/BAR)
        c.setdefault("CMU", 5e-4/BAR)
        if "SWT" not in c and min(c["COREY"][3], c["GAS_COREY"][1]) <= 0:
            raise ValueError("Positive oil and gas endpoints required")
    elif any(w[1] == "GINJ" for w in c["wells"]):
        raise ValueError("GINJ requires BLACK_OIL")
    elif min(c["VISC_OIL"], c["VISC_WATER"]) <= 0:
        raise ValueError("Viscosities must be positive")
    if min(*c["CART"], c["DX"], c["DY"], c["DZ"], c["DT_INIT"],
           c["DT_MAX"], c["TMAX"]) <= 0:
        raise ValueError("Grid dimensions, viscosities and schedule must be positive")
    if not 0 <= c["SWINIT"] <= 1:
        raise ValueError("SWINIT outside [0,1]")
    return c
