"""Check for multiple roots as a short tie line approaches phase loss."""

import numpy as np


def approaching(old, new, li):
    """Cells at risk of a discontinuity in the Li single-phase assignment.

    Only spend work near a critical point. The minority phase must be the
    one Li would assign to the entire hydrocarbon if the split vanished.
    A half-step extrapolation of the last change must reach its endpoint.
    These limits screen work only. They do not enter the equilibrium test.
    """
    split = (old.flags == 1) & (new.flags == 1)
    cells = np.flatnonzero(split)
    if not cells.size:
        return cells
    rho = new.rho[cells][:, ::2]
    near = abs(rho[:, 0] - rho[:, 1]) < 0.05 * rho.max(axis=1)
    cells = cells[near]
    if not cells.size:
        return cells
    minority = np.where(new.z[cells] @ li >= 0, 2, 0)
    before = old.sat[cells, minority] / (1 - old.sat[cells, 1])
    now = new.sat[cells, minority] / (1 - new.sat[cells, 1])
    return cells[(now < 0.05) & (3 * now < before)]


def trend_error(x, forecast, ids, th):
    """Deviation from an extrapolated primary state, including dependent z."""
    u = x.reshape(-1, th.n + 1)[ids]
    dz = th.composition(u) - th.composition(forecast)
    return np.column_stack(
        (abs(u[:, :2] - forecast[:, :2]), np.linalg.norm(dz, axis=1))
    )


def improves_transport(first, second, pressure):
    """Require a better transport trend and a smaller worst primary error.

    Pressure is coupled across cells. Its extrapolation can be less accurate
    after a mobility change even on the smoother saturation/composition path.
    Bound it relative to the accepted pressure, not the extrapolated pressure
    (which may approach zero). Keep the logged pressure errors in Pa.
    """
    if not (second[:, 1:] < first[:, 1:]).all():
        return False

    def worst(err):
        return np.maximum(err[:, 0] / pressure, err[:, 1:].max(axis=1))

    return bool((worst(second) < worst(first)).all())


def slowing_loss(previous, start, current, cells, li, ratio):
    """Keep a resolved split when the minority phase is disappearing more slowly.

    Extrapolate its share of hydrocarbon volume, independent of water influx.
    At the endpoint that share would be zero *before* Li relabels the entire
    fluid. Trust this extra check only for a decreasing, decelerating share
    whose forecast is closer to the converged split than to zero.
    """
    phase = np.where(current.z[cells] @ li >= 0, 2, 0)
    prior = previous[cells]
    was_split = (prior[:, 0] > 0) & (prior[:, 2] > 0)
    last = previous[cells, phase] / (1 - previous[cells, 1])
    before = start.sat[cells, phase] / (1 - start.sat[cells, 1])
    now = current.sat[cells, phase] / (1 - current.sat[cells, 1])
    forecast = before + ratio * (before - last)
    keep = was_split & (forecast <= now) & (forecast > 0.5 * now)
    return keep, forecast, now


_RETRY = object()


def _closer_fraction(start, current, cells, li):
    """Extrapolate twice the estimated distance to phase loss, bounded by 1/2."""
    minority = np.where(current.z[cells] @ li >= 0, 2, 0)
    before = start.sat[cells, minority] / (1 - start.sat[cells, 1])
    now = current.sat[cells, minority] / (1 - current.sat[cells, 1])
    return min(0.5, float(np.max(2 * now / (before - now))))


def pending_crossing(th, previous, prev, start, end, ratio):
    """Screen for a near-linear approach to a single-phase Li boundary.

    A step ending just short of zero and a secant projecting past it may
    indicate two implicit roots. Only spend solves if slopes agree within
    5% and the overshoot exceeds the remaining distance. This test never
    assigns phases and does not change the Li or stability tolerance.
    """
    ids = np.flatnonzero((start.flags == end.flags) & (end.flags != 1))
    if not ids.size:
        return ids
    a = start.z[ids] @ th.li
    b = end.z[ids] @ th.li
    near = (a * b > 0) & (abs(b) <= 0.05 * abs(b - a))
    ids = ids[near]
    if not ids.size:
        return ids
    a, b = a[near], b[near]
    prior = th.composition(prev.reshape(-1, th.n + 1)[ids]) @ th.li
    forecast = a + ratio * (a - prior)
    single = previous[ids, 2 - end.flags[ids]] == 0
    return ids[
        single
        & (prior * a > 0)
        & (forecast * b < 0)
        & (abs(forecast) > abs(b))
        & (abs(forecast - b) <= 0.05 * abs(b - a))
    ]


def _refine(m, old, dt, time, tolerance, solve, log, cells, flags):
    """Uncommitted backward Euler halves, with frozen accepted head history."""
    trial = m._accepted[0].copy()
    end = time * 86400.0
    m.prepare_step(end - dt, trial)
    for target in (end - dt / 2, end):
        for it in range(9):
            r, jac, rates = m.assemble(trial, old, dt / 2)
            scale = m.scaling(trial, dt / 2)
            err = float(np.max(abs(r) * scale))
            if not np.isfinite(err) or not np.isfinite(rates).all():
                raise ArithmeticError("Nonfinite half step")
            if err <= tolerance:
                break
            if it == 8:
                log["status"] = "half step limit"
                return None
            log["solves"] += 1
            dx = solve(jac, r, trial, scale, at=target, interval=dt / 2)
            if not np.isfinite(dx).all():
                raise ArithmeticError("Nonfinite correction")
            trial = m.update(trial, dx)
        old = m.predictor_inventory(trial)
    if not np.all(m.phase_state[cells] == 2 - flags[cells]):
        log["status"] = "unconfirmed crossing"
        return None
    return trial


def compare_roots(m, x, old, dt, prev, ratio, time, tolerance, solve):
    """Optional bounded second Newton solve. Neither trial advances time."""
    th = m.thermo
    if th.phase_id != "TCMIX":
        return None
    current, start = m._last, m._accepted
    cells = approaching(start[1], current[1], th.li)
    previous = getattr(m, "_previous_sat", None)
    if not cells.size:
        if previous is None:
            return None
        ids = pending_crossing(th, previous, prev, start[1], current[1], ratio)
        if ids.size:
            return _probe(m, x, old, dt, prev, ratio, time, tolerance, solve, ids, None)
        return None
    if previous is not None:
        keep, forecast, share = slowing_loss(
            previous, start[1], current[1], cells, th.li, ratio
        )
        if keep.any():
            m.branch_checks.append(
                dict(
                    day=float(time),
                    cells=cells[keep].tolist(),
                    status="retained split",
                    solves=0,
                    predicted_share=forecast[keep].tolist(),
                    split_share=share[keep].tolist(),
                )
            )
            cells = cells[~keep]
            if not cells.size:
                return None
    args = (m, x, old, dt, prev, ratio, time, tolerance, solve, cells)
    result = _probe(*args, 0.5)
    if result is not _RETRY:
        return result
    # A half-step extrapolation can overshoot a narrow single-phase
    # branch. Estimate the endpoint from the declining phase fraction.
    fraction = _closer_fraction(start[1], current[1], cells, th.li)
    if 0 < fraction < 0.5:
        return _probe(*args, fraction)
    return None


def _probe(m, x, old, dt, prev, ratio, time, tolerance, solve, cells, fraction):
    th = m.thermo
    current, start = m._last, m._accepted
    nv = m.n_vars
    u = x.reshape(-1, nv)[cells]
    u0 = start[0].reshape(-1, nv)[cells]
    forecast = u0 + ratio * (u0 - prev.reshape(-1, nv)[cells])
    trial = x.copy()
    # None requests a refined seed for a single-phase crossing.
    probe = u if fraction is None else u + fraction * (u - u0)
    if (probe[:, 0] <= 0).any() or (probe[:, 1] < 0).any() or (probe[:, 1] >= 1).any():
        return None
    if (th.composition(probe) < 0).any():
        return None
    trial.reshape(-1, nv)[cells] = probe
    batch = th.batch
    warm = None if batch is None or batch.warm is None else batch.warm.copy()
    bhp = [w.bhp for w in m.wells]
    log = dict(day=float(time), cells=cells.tolist(), status="no crossing", solves=0)
    log["fraction"] = fraction
    m.branch_checks.append(log)
    chosen = False
    try:
        # An independent seed across the endpoint is useful only if it
        # actually changes phase. Never constrain a flash to that identity.
        if fraction is None:
            trial = _refine(
                m, old, dt, time, tolerance, solve, log, cells, current[1].flags
            )
            if trial is None:
                return None
        elif not np.any(m.evaluate(trial).flags[cells] != 1):
            return None
        log["status"] = "iteration limit"
        for it in range(9):
            r, jac, rates = m.assemble(trial, old, dt)
            scale = m.scaling(trial, dt)
            err = float(np.max(abs(r) * scale))
            if not np.isfinite(err) or not np.isfinite(rates).all():
                raise ArithmeticError("Nonfinite trial")
            if err <= tolerance:
                changed = np.flatnonzero(current[1].flags != m.phase_state)
                if not changed.size:
                    log["status"] = "same phase"
                    return None
                if not np.isin(changed, cells).all():
                    log["status"] = "unrelated phase change"
                    return None
                if fraction is None:
                    # Only return a fully converged original-interval solution
                    # confirming every predicted transition, with no others.
                    if not np.all(m.phase_state[cells] == 2 - current[1].flags[cells]):
                        log["status"] = "unconfirmed full step"
                        return None
                    chosen = True
                    log.update(status="confirmed crossing", alternative_residual=err)
                    return trial, rates, err, int(changed.size)
                a = trend_error(x, forecast, cells, th)
                b = trend_error(trial, forecast, cells, th)
                log.update(
                    first=a.tolist(), second=b.tolist(), alternative_residual=err
                )
                if not improves_transport(a, b, u0[:, 0]):
                    log["status"] = "retain"
                    return None
                chosen = True
                log["status"] = "accepted"
                return trial, rates, err, int(changed.size)
            if it == 8:
                if fraction == 0.5 and not np.array_equal(
                    trial.reshape(-1, nv)[cells], probe
                ):
                    return _RETRY
                break
            log["solves"] += 1
            dx = solve(jac, r, trial, scale)
            if not np.isfinite(dx).all():
                raise ArithmeticError("Nonfinite correction")
            trial = m.update(trial, dx)
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not str(exc).startswith(
            ("CPR residual", "FGMRES failed")
        ):
            raise
        log["status"] = "failed probe"
    finally:
        if not chosen:
            m._last = current
            m.phase_state = current[1].flags
            for w, value in zip(m.wells, bhp):
                w.bhp = value
            if batch is not None:
                batch.warm = warm
    return None
