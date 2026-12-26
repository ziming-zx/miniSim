"""Read the conventional miniSim units and an external PVTStudio fluid."""

import json
import shlex
from pathlib import Path

import numpy as np

from . import BAR, DAY, MD, Fluid, schedule


def composition(values, n):
    z = np.array(values, float)
    if z.shape != (n,) or min(z) < 0 or not np.isclose(sum(z), 1, atol=1e-8, rtol=0):
        raise ValueError(f"Expected {n} nonnegative mole fractions summing to one")
    return z / z.sum()


def parse_compositional(text, folder):
    folder = Path(folder)
    c = dict(
        MODEL="COMPOSITIONAL",
        PHASEID="LEGACY",
        EXPORT_GNN=False,
        wells=[],
        EVENTS=[],
        injection={},
        TOP=0.0,
        CPOR=0.0,
        PRPOR=1e5,
        FEED=0,
        STP=101325.0,
        STT=288.71,
        PVTW=np.array([101325.0, 1.0, 4.0e-10, 0.0005]),
        DENWS=1000.0,
    )
    units = dict(
        PINIT=BAR,
        SWINIT=1,
        DX=1,
        DY=1,
        DZ=1,
        TOP=1,
        PRPOR=BAR,
        CPOR=1 / BAR,
        DT_INIT=DAY,
        DT_EVENT_FRACTION=1,
        DT_MAX=DAY,
        DT_MIN=DAY,
        TMAX=DAY,
        STP=BAR,
        DENWS=1,
    )
    section = ""
    for line in text.splitlines():
        words = shlex.split(line, comments=True, posix=False)
        if not words:
            continue
        if words[0].startswith("*"):
            section = words.pop(0)[1:].upper()
            if not words:
                continue
        if section in ("SWT", "SLT"):
            c.setdefault(section, []).append(tuple(map(float, words)))
            continue
        if section in ("WELLS", "INJECTION"):
            name, *a = words
            if section == "INJECTION":
                if name in c["injection"]:
                    raise ValueError(f"Duplicate injection composition {name}")
                c["injection"][name] = a
                continue
            kind, i, j, k1, k2, rw, mode, target, *limit = a
            kind, mode = kind.upper(), mode.upper()
            if (
                kind not in ("PROD", "WINJ", "GINJ")
                or mode not in ("BHP", "RATE")
                or len(limit) > 1
            ):
                raise ValueError("Expected PROD/WINJ/GINJ and BHP/RATE [limit_bar]")
            if (
                not np.isfinite([float(v) for v in [rw, target, *limit]]).all()
                or float(rw) <= 0
            ):
                raise ValueError(f"{name}: nonfinite well control or invalid radius")
            if mode == "BHP" and limit:
                raise ValueError(f"{name}: BHP mode does not accept a second limit")
            value = float(target) * (BAR if mode == "BHP" else 1 / DAY)
            floor = (
                float(limit[0]) * BAR
                if limit
                else (value if mode == "BHP" else (1e5 if kind == "PROD" else np.inf))
            )
            if value <= 0 or floor <= 0:
                raise ValueError("Nonpositive well target")
            spec = (
                name,
                kind,
                int(i) - 1,
                int(j) - 1,
                int(k1) - 1,
                int(k2) - 1,
                float(rw),
                value,
            )
            c["wells"].append((spec, mode, floor))
            continue
        if section in (
            "MODEL",
            "PHASEID",
            "VISCOR",
            "FLUID",
            "PVTW",
            "ZINIT",
            "TEMPERATURE",
            "SATNUM",
            "SCAL_REGIONS",
        ):
            key, a = section, words
        else:
            key, *a = words
            key = key.upper()
        if key == "MODEL" and a == ["COMPOSITIONAL"]:
            continue
        if key == "PHASEID":
            if len(a) != 1 or a[0].upper().lstrip("*") not in ("TCMIX", "LEGACY"):
                raise ValueError("PHASEID requires TCMIX or LEGACY")
            c[key] = a[0].upper().lstrip("*")
        elif key == "VISCOR":
            if len(a) != 1 or a[0].upper().lstrip("*") not in ("HZYT", "LBC"):
                raise ValueError("VISCOR requires HZYT or LBC")
            c[key] = a[0].upper().lstrip("*")
        elif key == "FLUID":
            c["fluid"] = Fluid.load(folder / a[0].strip('"'))
        elif key == "CART":
            c[key] = tuple(map(int, a))
        elif key in ("POR", "PERMI", "PERMJ", "PERMK", "SATNUM"):
            file = a[0].strip('"')
            val = np.load(folder / file) if file.endswith(".npy") else float(file)
            c["satnum" if key == "SATNUM" else key] = val * (
                MD if key.startswith("PERM") else 1
            )
        elif key == "SCAL_REGIONS":
            c["scal_regions"] = json.loads((folder / a[0].strip('"')).read_text())
        elif key == "PVTW":
            if len(a) != 4:
                raise ValueError("PVTW requires four values")
            c[key] = np.array(a, float) * [BAR, 1.0, 1 / BAR, 0.001]
        elif key in ("TEMPERATURE", "STT"):
            c[key] = float(a[0]) + 273.15
        elif key == "FEED":
            c[key] = int(a[0])
        elif key == "ZINIT":
            c[key] = a
        elif key in ("COREY", "GAS_COREY", "LAYER_DZ", "REPORT_DAYS"):
            c[key] = np.array(a, float) * (DAY if key == "REPORT_DAYS" else 1)
        elif key == "PINIT_K":
            c[key] = np.array(a, float) * BAR
        elif key in ("MAX_CUTS", "MAX_STEPS") and len(a) == 1:
            c[key] = int(a[0])
        elif key == "EVENT":
            c["EVENTS"].append(schedule.event_row(a, DAY, BAR))
        elif key in units and len(a) == 1:
            c[key] = float(a[0]) * units[key]
        else:
            raise ValueError(f"Unsupported compositional keyword {line}")
    required = "fluid CART DX DY DZ POR PERMI PERMJ PERMK TEMPERATURE PINIT SWINIT TMAX DT_INIT DT_MAX".split()
    if "CART" not in c or len(c["CART"]) != 3 or min(c["CART"]) < 1:
        raise ValueError("CART requires three positive dimensions")
    if "PINIT_K" in c:
        if "PINIT" in c:
            raise ValueError("Specify only one of PINIT and PINIT_K")
        p = c["PINIT_K"]
        if p.shape != (c["CART"][2],) or not np.all(np.isfinite(p) & (p > 0)):
            raise ValueError("PINIT_K requires one positive pressure (bar) per layer")
        c["PINIT"] = p[0]
    if "SWT" in c or "SLT" in c:
        for key in ("SWT", "SLT"):
            a = np.asarray(c.get(key, []))
            if (
                a.ndim != 2
                or a.shape[1] != 3
                or len(a) < 2
                or not np.isfinite(a).all()
                or a.min() < 0
                or a[:, 0].max() > 1
                or a[0, 2] <= 0
                and key == "SWT"
                or min(np.diff(a[:, 0])) <= 0
            ):
                raise ValueError(f"Invalid {key} table")
    elif "scal_regions" not in c:
        required += ["COREY", "GAS_COREY"]
    missing = set(required) - set(c)
    if missing:
        raise ValueError(f"Missing {sorted(missing)}")
    if (
        len(c["CART"]) != 3
        or min(
            *c["CART"],
            *(
                c[k]
                for k in "DX DY DZ DT_INIT DT_MAX TMAX TEMPERATURE PINIT STP STT".split()
            ),
        )
        <= 0
        or not 0 <= c["SWINIT"] < 1
    ):
        raise ValueError(
            "Invalid dimensions, saturation, pressure, temperature or schedule"
        )
    if not 0 <= c.get("DT_EVENT_FRACTION", 0) <= 1:
        raise ValueError("DT_EVENT_FRACTION must be between zero and one")
    fluid = c["fluid"]
    # Older PVTStudio JSON omitted the correlation. The compositional
    # comparison decks specify HZYT. Always honor an explicit selection.
    viscor = c.get("VISCOR", fluid.data.get("viscor", "HZYT"))
    if fluid.data.get("viscor") != viscor:
        c["fluid"] = fluid = Fluid(dict(fluid.data, viscor=viscor))
    if not 0 <= c["FEED"] < len(fluid.feeds):
        raise ValueError("Unknown feed")
    n = len(fluid.mw)
    c["ZINIT"] = composition(c.get("ZINIT", fluid.feeds[c["FEED"]]), n)
    if c["DENWS"] <= 0 or min(c["PVTW"][[0, 1, 3]]) <= 0 or c["PVTW"][2] < 0:
        raise ValueError("Invalid PVTW or water density")
    if "satnum" in c and np.ndim(c["satnum"]) == 0:
        r = c["satnum"]
        if int(r) != r:
            raise ValueError("SATNUM must be integer")
        c["satnum"] = np.full(np.prod(c["CART"]), int(r))
    if not all(
        np.all(np.isfinite(v)) for v in c.values() if isinstance(v, (float, np.ndarray))
    ):
        raise ValueError("Nonfinite input")
    if "REPORT_DAYS" in c:
        t = c["REPORT_DAYS"]
        if len(t) == 0 or t[0] < 0 or t[-1] > c["TMAX"] or np.any(np.diff(t) <= 0):
            raise ValueError("REPORT_DAYS must increase within [0, TMAX]")
    if "LAYER_DZ" in c and (
        len(c["LAYER_DZ"]) != c["CART"][2] or np.any(c["LAYER_DZ"] <= 0)
    ):
        raise ValueError("Invalid LAYER_DZ")
    for key in ("POR", "PERMI", "PERMJ", "PERMK"):
        data = np.asarray(c[key])
        if (
            data.shape not in ((), c["CART"], (np.prod(c["CART"]),))
            or np.any(data <= 0)
            or (key == "POR" and np.any(data > 1))
        ):
            raise ValueError("Invalid shape or range for " + key)
    if c["CPOR"] < 0:
        raise ValueError("CPOR cannot be negative")
    nx, ny, nz = c["CART"]
    for spec, mode, limit in c["wells"]:
        name, kind, i, j, k1, k2, radius, target = spec
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k1 <= k2 < nz):
            raise ValueError(f"{name}: completion outside CART")
    names = [w[0] for w, _, _ in c["wells"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate well")
    if set(c["injection"]) != {w[0] for w, _, _ in c["wells"] if w[1] == "GINJ"}:
        raise ValueError("Give *INJECTION composition for each GINJ")
    c["injection"] = {name: composition(v, n) for name, v in c["injection"].items()}
    schedule.validate(c["EVENTS"], c["TMAX"], names)
    return c
