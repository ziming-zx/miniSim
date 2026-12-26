"""Explicit component WinProp subset. Internal units are SI."""

import shlex
from pathlib import Path

import numpy as np

STEPS = {"CCE": "CCE", "CVD": "CVD", "DIFLIB": "DIFL", "SEPARATOR": "SEP"}
UNITS = {"FIELD": 6894.757293168, "SI2": 98066.5, "SI": 1000.0, "PA": 1.0}


SUPPORTED = set(
    """
FILENAMES WINPROP TITLE1 TITLE2 TITLE3 UNIT INFEED MODEL NC COMPNAME HCFLAG
PCRIT TCRIT AC MW VSHIFT ZRA VCRIT VISVC SG TB PCHOR OMEGA OMEGB VISCOR MIXVC PVC3 BIN
COMPOSITION FLASH PRESSAT CCE DIFLIB CVD SEPARATOR LABEL FEED KVALUE LEVEL OUTPUT TYPE
PRES TEMP DELP DELT STEPP STEPT DELZ STEPZ SATFLAG EXPERIMENTAL PSAT WEIGHT NCCE PRES-CCE
LIQ_VOL ROV VL ZV DV MUV MUL NPSTEPS PRES-CVD STP STT CONSISTENCYCHECKS PRES-DIFL
NSEP PRES-SEP TEMP-SEP API DL FVF GOR MV MWRH MWRL SGV STOP
""".split()
)


def read_deck(path):
    blocks = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.split("**")[0].strip()
        if not line:
            continue
        if line.startswith("*"):
            key, *tokens = shlex.split(line[1:])
            blocks.append((key.upper(), tokens))
        else:
            blocks[-1][1].extend(shlex.split(line))
    props, feeds, jobs = {}, [], []
    job = None
    for k, v in blocks:
        if k not in SUPPORTED:
            raise ValueError(f"Unsupported keyword *{k}")
        if k == "COMPOSITION":
            job = None
            if v[0].upper() == "*PRIMARY":
                feeds.append(list(map(float, v[1:])))
            elif v[0].upper() != "*SECOND" or any(map(float, v[1:])):
                raise ValueError("Only primary mole feeds supported")
        elif k in ("FLASH", "PRESSAT", *STEPS):
            if not feeds:
                raise ValueError("Missing primary composition")
            job = dict(kind=k, feed=len(feeds) - 1)
            jobs.append(job)
        elif job is None:
            props[k] = v
        else:
            job[k] = v

    def words(key, default=""):
        return " ".join(props.get(key, [default])).upper().replace("*", "")

    if words("INFEED", "MOLE") != "MOLE":
        raise ValueError("Use *INFEED *MOLE")
    model = {"PR 1978": "PR78", "PR": "PR76", "PR 1976": "PR76", "SRK": "SRK"}[
        words("MODEL")
    ]
    unit = words("UNIT")
    scale = UNITS[unit]

    def temp(s):
        t = float(s)
        return (
            t
            if unit == "PA"
            else (t - 32) / 1.8 + 273.15
            if unit == "FIELD"
            else t + 273.15
        )

    if words("VISCOR", "HZYT") not in ("HZYT", "LBC") or words("MIXVC", "1") != "1":
        raise ValueError(
            "Expected HZYT or LBC viscosity and linear critical volume mixing"
        )
    n = int(props["NC"][0])
    if len(props["COMPNAME"]) != n:
        raise ValueError("Component name count differs from *NC")
    if "AC" not in props:
        raise ValueError("Missing *AC")

    def vec(k, default=0.0, scale=1.0):
        a = np.array(props.get(k, [default] * n), float)
        if a.size != n:
            raise ValueError(f"*{k} requires {n} entries")
        return (a * scale).tolist()

    kij = np.zeros((n, n))
    vals = list(map(float, props.get("BIN", [])))
    if vals or "PVC3" in props:
        flags = vec("HCFLAG", 1)
        pairs = [(i, j) for i in range(n) for j in range(i)]
        if "PVC3" in props:
            r = np.cbrt(vec("VCRIT"))
            exponent = float(props["PVC3"][0])
            # WinProp short triangle supplies the non-hydrocarbon pairs.
            kij = 1 - (2 * np.sqrt(np.outer(r, r)) / np.add.outer(r, r)) ** exponent
            np.fill_diagonal(kij, 0.0)
        if len(vals) != len(pairs):
            pairs = [(i, j) for i, j in pairs if flags[i] != 1 or flags[j] != 1]
        if len(vals) != len(pairs):
            raise ValueError("Invalid *BIN triangle")
        for (i, j), b in zip(pairs, vals):
            kij[i, j] = kij[j, i] = b
    srk = model == "SRK"
    fluid = dict(
        schema="minisim.fluid.v1",
        model=model,
        viscor=words("VISCOR", "HZYT"),
        names=props["COMPNAME"],
        tc_K=vec("TCRIT"),
        pc_Pa=vec("PCRIT", scale=101325),
        mw_kg_mol=vec("MW", scale=0.001),
        omega=vec("AC"),
        shift=vec("VSHIFT"),
        kij=kij.tolist(),
        feeds=feeds,
        vc_m3_mol=vec("VCRIT", scale=0.001),
        visvc_m3_mol=vec("VISVC" if "VISVC" in props else "VCRIT", scale=0.001),
        omega_a=vec("OMEGA", 0.427480234 if srk else 0.457235529),
        omega_b=vec("OMEGB", 0.08664035 if srk else 0.0777960739),
    )
    tasks = []
    for j in jobs:
        kind = j["kind"]
        if j.get("FEED") and (
            j["FEED"][0].upper() != "*MIXED" or float(j["FEED"][1]) != 1
        ):
            raise ValueError("Unsupported feed blending")
        if any(float(j.get(k, [1])[0]) != 1 for k in ("STEPP", "STEPT", "STEPZ")):
            raise ValueError("Use separate flash tasks for sweeps")
        if j.get("SATFLAG", ["2"]) != ["2"]:
            raise ValueError("Only automatic *SATFLAG 2 is supported")
        task = dict(
            kind=kind,
            feed=j["feed"],
            label=" ".join(j.get("LABEL", [kind])),
            T_K=temp(j["TEMP"][0]),
            P_Pa=float(j["PRES"][0]) * scale,
        )
        if kind in STEPS:
            task["pressures"] = [float(s) * scale for s in j["PRES-" + STEPS[kind]]]
            count = {"CCE": "NCCE", "SEPARATOR": "NSEP"}.get(kind, "NPSTEPS")
            if count in j and int(j[count][0]) != len(task["pressures"]):
                raise ValueError(f"*{count} does not match the pressure schedule")
            if kind == "SEPARATOR":
                task["temperatures"] = list(map(temp, j["TEMP-SEP"]))
        tasks.append(task)
    return fluid, tasks, scale
