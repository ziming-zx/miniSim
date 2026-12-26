"""Stepwise laboratory experiments, on a one mole initial basis."""

import numpy as np

from .deck import read_deck
from .eos import Fluid


def experiment(fluid, task, sat=None):
    z = fluid.feeds[task["feed"]]
    kind, T, P = task["kind"], task["T_K"], task["P_Pa"]
    if kind == "FLASH":
        hint = None
        if sat and P >= sat["P_Pa"]:
            hint = "liquid" if sat["kind"] != "dew" else "vapor"
        return fluid.flash(P, T, z, hint)
    if sat is None:
        sat = fluid.saturation(T, z, P)
    if kind == "PRESSAT":
        return sat
    vs = sat["feed"]["v_m3_mol"]
    steps = task["pressures"]
    temps = task.get("temperatures", [T] * len(steps))
    if (
        not steps
        or len(steps) != len(temps)
        or kind not in ("CCE", "CVD", "DIFLIB", "SEPARATOR")
    ):
        raise ValueError("Invalid experiment schedule")
    if kind != "CCE" and np.any(np.diff(steps) > 0):
        raise ValueError("Use descending depletion pressures")
    initial = z.copy()
    removed = np.zeros_like(z)
    n = 1.0
    rows = []
    for p, t in zip(steps, temps):
        hint = None
        if kind == "CVD" or (
            kind == "CCE" and (p >= sat["P_Pa"] or sat["kind"] == "dense_split")
        ):
            hint = "vapor" if sat["kind"] == "dew" else "liquid"
        elif kind == "DIFLIB":
            hint = "liquid"
        state = fluid.flash(p, t, z, hint)
        b = state["beta"]
        oil, g = state.get("liquid", {}), state.get("vapor", {})
        vl = n * (1 - b) * oil.get("v_m3_mol", 0)
        vg = n * b * g.get("v_m3_mol", 0)
        out = 0.0
        if kind == "CVD":
            if not g:
                raise ArithmeticError(
                    "No vapor available for constant volume depletion"
                )
            out = (vg + vl - vs) / g["v_m3_mol"]
            if not -1e-8 <= out <= n * b + 1e-8:
                raise ArithmeticError("CVD step cannot maintain saturation volume")
            out = min(n * b, max(0.0, out))
        elif kind in ("DIFLIB", "SEPARATOR"):
            out = n * b
        x = np.array(oil.get("mole_fractions", z))
        y = np.array(g.get("mole_fractions", z))
        removed += out * y
        remaining = n * (1 - b) * x + (n * b - out) * y
        balance = max(abs(remaining + removed - initial))
        if balance > 1e-9 or n <= out:
            raise ArithmeticError("Component imbalance or exhausted liquid")
        n -= out
        if kind != "CCE":
            z = remaining / n
        # On the high-pressure side of a dense split both phases count as
        # liquid. Keep their separate compositions for diagnosis.
        dense = sat["kind"] == "dense_split" and p >= sat["P_Pa"] and kind == "CCE"
        if dense and state["phase"] == "two":
            state["phase"] = "dense_split"
            state["liquid2"] = state.pop("vapor")
            state["liquid2_fraction"] = state["beta"]
            state["beta"] = 0.0
            vl, vg = vl + vg, 0.0
        rows.append(
            dict(
                P_Pa=p,
                T_K=t,
                state=state,
                Vrel=(vl + vg) / vs,
                liquid_pct=100 * vl / (vl + vg),
                liquid_pct_Vsat=100 * vl / vs,
                oil_m3=vl,
                gas_removed_mol=out,
                cumulative_pct=100 * (1 - n),
                component_error=balance,
            )
        )
    return dict(saturation=sat, rows=rows)


def run(path, output):
    import json
    from pathlib import Path

    data, tasks, _ = read_deck(path)
    model = Fluid(data)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)

    cache = {}
    results = []
    if not tasks:
        raise ValueError("Deck has no supported tasks")
    for a in tasks:
        idx, T, p = a["feed"], a["T_K"], a["P_Pa"]
        sat = None
        if a["kind"] == "FLASH":
            p = next(
                (
                    j["P_Pa"]
                    for j in tasks
                    if j["kind"] == "PRESSAT" and j["feed"] == idx and j["T_K"] == T
                ),
                None,
            )
        if p is not None:
            key = idx, T, p
            if key not in cache:
                cache[key] = model.saturation(T, model.feeds[idx], p)
            sat = cache[key]
        result = experiment(model, a, sat)
        results.append(dict(task=a, result=result))
    model.export(folder / "fluid.json")
    (folder / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf8"
    )
    return results
