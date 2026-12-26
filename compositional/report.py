"""Report accepted states and independent source/inventory closure in mol."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from . import BAR, DAY, deck_model, simulator, solver_options
from .stability import check_result


def summarize(m, states, rates, times, flags):
    consume = isinstance(states, list) and len(m.snapshots) == len(states)
    if consume:
        # The driver relinquishes the accepted list only after the last step.
        # Store C-contiguous report arrays, never a second copy of the history.
        shape = (len(times), m.grid.n)
        pressure = np.empty(shape)
        so, sw, sg = (np.empty(shape) for _ in range(3))
        z = np.empty((*shape, m.thermo.n))
        stocks = []
        for i, state in enumerate(states):
            u = state.reshape(m.grid.n, m.n_vars)
            pressure[i] = u[:, 0] / BAR
            z[i] = m.thermo.composition(u)
            inventory, sat = m.snapshots.pop(id(state))
            stocks.append(inventory)
            so[i], sw[i], sg[i] = sat.T
            states[i] = None
    else:
        u = np.asarray(states).reshape(len(times), m.grid.n, m.n_vars)
        pressure = u[:, :, 0] / BAR
        z = m.thermo.composition(u)
    if not consume and len(m.snapshots) == len(states):
        stocks, sats = zip(*m.snapshots.values())
    elif not consume:
        stocks, sats = [], []
        for state in states:
            a = m.evaluate(state)
            stocks.append(a.stock.sum(axis=0))
            sats.append(a.sat)
    stock = np.stack(stocks)
    if not consume:
        so, sw, sg = np.stack(sats).transpose(2, 0, 1)
    dt = np.diff(times, prepend=0)
    q = rates[:, :, 4:]
    net = np.cumsum(q.sum(axis=1) * dt[:, None], axis=0)
    injected = np.cumsum(np.maximum(-q, 0).sum(axis=1) * dt[:, None], axis=0)
    error = stock - stock[0] + net
    denom = stock[0] + injected
    balance = np.abs(error) / np.where(denom > 0, denom, 1.0)
    result = dict(
        pressure=pressure,
        sw=sw,
        sg=sg,
        so=so,
        z=z,
        phase_state=flags,
        component_names=m.component_names,
        inventory_mol=stock,
        component_rate_mol_s=q,
        balance_peak=balance.max(axis=0),
        balance_error_mol=error,
        well_names=[w.name for w in m.wells],
        bhp=rates[:, :, 3] / BAR,
        pv_ref=m.grid.pv,
    )
    for key, i, sign in (
        ("oil", 0, 1),
        ("water", 1, 1),
        ("gas", 2, 1),
        ("injection", 1, -1),
        ("gas_injection", 2, -1),
    ):
        r = np.maximum(sign * rates[:, :, i], 0)
        result[key + "_rate"] = r * DAY
        result["cum_" + key] = np.cumsum(dt[:, None] * r, axis=0)
    return result


def run_compositional(case, output, progress=None, mode="default"):
    if mode not in ("default", "direct", "cpr-amg", "lag"):
        raise ValueError("Compositional supports Direct, cpr-amg and lag")
    use_cpr = mode in ("cpr-amg", "lag") or (
        mode == "default" and np.prod(case["CART"]) >= 500
    )
    if use_cpr:
        if "." in __package__:
            from ..core.variable_cpr import VariableCPR
        else:
            from core.variable_cpr import VariableCPR
        # BlockPattern fully assembles the next Jacobian before reuse.
        solver = VariableCPR(lag=mode != "cpr-amg", consume_blocks=True)
    else:
        solver = solver_options.make_solver("direct")
    start = perf_counter()
    model = deck_model.build_model(dict(case, block_system=use_cpr, snapshots=True))
    model.consume_history = True
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        data = simulator.simulate(
            model, case, output, solver, progress, tolerance=2e-10, max_iterations=15
        )
    data.update(solver.stats)
    data.update(
        model_wall_s=perf_counter() - start,
        grid_flash_s=model.thermo.grid_seconds,
        roundoff_updates=model.roundoff_updates,
        phase_backtracks=model.phase_backtracks,
        predictor_restarts=model.predictor_restarts,
        branch_checks_json=json.dumps(model.branch_checks, allow_nan=False),
        properties_s=model.property_s,
        well_s=model.well_s,
        assembly_s=model.assembly_s,
    )
    batch = model.thermo.batch
    if batch:
        data.update(
            flash_cells=batch.count,
            flash_fallback=batch.fallback,
            surface_fallback=model.thermo.tank.fallback,
        )
    data["times"] /= DAY
    data.update(deck_model.geometry(case, model.grid))
    data.update(
        model="COMPOSITIONAL",
        phase_id=model.thermo.phase_id,
        case_name=case.get("case_name", ""),
        property_keys=["pressure", "sw", "so", "sg", "por", "ki", "kj", "kk"],
        property_names=[
            "Pressure",
            "Water saturation",
            "Oil saturation",
            "Gas saturation",
            "Porosity",
            "Permeability I",
            "Permeability J",
            "Permeability K",
        ],
        property_units=[
            "bar",
            "fraction",
            "fraction",
            "fraction",
            "fraction",
            "mD",
            "mD",
            "mD",
        ],
        time_unit="day",
        length_unit="m",
        rate_unit="Sm3/day",
        cumulative_unit="Sm3",
    )
    solver_options.record(data, solver, model.grid.n)
    check_result(data, case["TMAX"] / DAY)
    data["rejected_solves"] = sum(r["iteration"] for r in model.step_guard.rejections)
    data["slow_growth_steps"] = model.step_guard.slow_growth_steps
    data["report_recoveries"] = model.step_guard.report_recoveries
    data["rejection_log_json"] = json.dumps(
        model.step_guard.rejections, allow_nan=False
    )
    folder = Path(output)
    folder.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=folder, delete=False, suffix=".npz") as tmp:
        path = Path(tmp.name)
    try:
        np.savez_compressed(path, **data)
        path.replace(folder / "results.npz")
    finally:
        path.unlink(missing_ok=True)
    return data
