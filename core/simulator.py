from pathlib import Path
from time import perf_counter
import numpy as np
from .linear_solver import LinearSolver
from .parser import DAY


def simulate(physics, c, output="outputs", solver=None, progress=None,
             tolerance=1e-6, max_iterations=15):
    events = c.get("EVENTS")
    if events is None:
        events = getattr(physics,"events",None)
    if not events:
        return _simulate(physics,c,output,solver,progress,tolerance,max_iterations,None)
    from .schedule import Schedule
    from .fixed_csr import FixedCSR
    from .wells import Well
    schedule = Schedule(physics,events,c["TMAX"])
    layout = physics.layout
    try:
        # Only scheduled multi-completion oil-rate wells need extra CSR slots.
        names = {e["well"] for e in events if e["action"]=="RATE"}
        coupled = [w for w in physics.wells if isinstance(w,Well) and
                   w.kind=="PROD" and w.name in names]
        if coupled:
            physics.layout = FixedCSR(physics.grid,coupled,nv=physics.n_vars)
            for w in coupled:
                w.coupled = True
        return _simulate(physics,c,output,solver,progress,tolerance,max_iterations,schedule)
    finally:
        physics.layout = layout
        for w in physics.wells:
            for attr in ("shut","control","coupled"):
                vars(w).pop(attr,None)


def _simulate(physics,c,output,solver,progress,tolerance,max_iterations,schedule):
    start = perf_counter()
    solver = solver or LinearSolver()
    grid, nv = physics.grid, physics.n_vars
    end = c["TMAX"]
    t, dt = 0., min(c["DT_INIT"], c["DT_MAX"], end)
    states, times, iterations, errors = [physics.initial], [t], [0], [0.]
    # Updates replace the mask, so accepted masks are immutable snapshots.
    physics.phase_state = physics.initial_phase_state
    flags = [physics.phase_state]
    switches = [0]
    old = physics.inventory(states[0])
    prepare = getattr(physics, "prepare_step", None)
    if schedule:
        schedule.apply(0.)
    if prepare:
        prepare(t, states[0])
    rates = [physics.assemble(states[0], old, dt)[2]]
    rejected = retry = solves = 0
    reports = c.get("REPORT_DAYS", np.array([end]))
    if schedule:
        schedule.record(rates[0])
        reports = np.union1d(reports,[e["time"] for e in schedule.events])
    guard = getattr(physics, "step_guard", None)
    predictor = getattr(physics, "newton_predictor", None)
    review = getattr(physics, "review_trial", None)
    transport = getattr(physics, "review_transport", None)
    compare = getattr(physics, "compare_roots", None)
    trial_inventory = getattr(physics, "predictor_inventory", None)
    check_cycle = getattr(physics, "newton_cycle", None)
    limit_growth = getattr(guard, "limit_growth", None)
    while t < end:
        changed_controls = schedule and schedule.apply(t)
        if changed_controls:
            # Models may carry a fraction of an established step through a
            # control change. The default keeps the original restart cap.
            keep = getattr(physics, "event_step_fraction", 0.)
            dt = min(dt,max(c["DT_INIT"],.25*DAY,keep*dt))
        if prepare and (t > 0 or (guard and retry)):
            prepare(t, states[-1])
        future = reports[reports>t]
        proposed = dt
        if len(future):
            dt = min(dt, future.min()-t)
        x = states[-1].copy()
        count = 0
        target = min(t+dt, end)
        if schedule and len(future) and dt==future.min()-t:
            target = future.min()
        if guard:
            guard.start(t, dt, len(times))
        failure, detail = "newton", "Newton iteration limit reached"
        it, limit = 0, max_iterations
        start_pred, extrapolate = max_iterations, None
        fractions = ()
        split_seed, midpoint = False, None
        converged = False
        while True:
            # A predictor changes only the initial guess. Keep old inventory,
            # controls and clock fixed until the full interval converges.
            k = it - start_pred
            predicting = 0 <= k < len(fractions)
            interval = dt * fractions[k] if predicting else dt
            try:
                if extrapolate and k <= len(fractions):
                    x = extrapolate(k, x)
                # Optional two-half-step seed. The midpoint stock is local
                # to the second predictor and never enters the full solve.
                if split_seed and k == 2:
                    midpoint = trial_inventory(x)
                elif split_seed and not predicting:
                    midpoint = None
                second_half = split_seed and predicting and k >= 2
                r, J, q = physics.assemble(x, midpoint if second_half else old, interval)
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                if not guard:
                    raise
                failure, detail = "physics", str(exc)
                error = np.inf
                break
            scaling = physics.scaling(x, interval)
            if check_cycle:
                scaled_defect = abs(r)*scaling
                error = np.max(scaled_defect)
            else:
                error = np.max(abs(r)*scaling)
            if guard and (not np.isfinite(error) or not np.isfinite(q).all()):
                failure, detail = "nonfinite", "Nonfinite residual or well flux"
                error = np.inf
                break
            converged = not predicting and error <= tolerance
            if not np.isfinite(error) or converged:
                break
            if it == 0:
                first_error = error
            if not fractions and predictor is not None:
                # A physics-specific branch check may request continuation
                # before reaching the ordinary Newton limit.
                if it == limit:
                    fractions = predictor()
                elif review:
                    fractions = review(it, error, first_error)
                if (check_cycle and not fractions and not retry and not changed_controls
                        and guard and guard.max_cuts > 1 and dt/2 >= guard.min_dt
                        and t+dt/2 > t):
                    reason = check_cycle(it, r, scaled_defect, error, tolerance)
                    if reason:
                        detail = reason
                        break
                if fractions:
                    if prepare:
                        prepare(t, states[-1])
                    x = states[-1].copy()
                    extrapolate = getattr(fractions, "guess", None)
                    start_pred = it
                    limit = it + len(fractions) + max_iterations
                    continue
            if it == limit and fractions and trial_inventory and not split_seed:
                # Continuation failed. Try one bounded temporal predictor
                # before a cut changes the actual integration intervals.
                if prepare:
                    prepare(t, states[-1])
                x = states[-1].copy()
                fractions = (0.5,) * 4
                split_seed, extrapolate, start_pred = True, None, it
                limit = it + len(fractions) + min(8, max_iterations)
                continue
            if it == limit:
                break
            meta = dict(step=len(times), iteration=it+1, retry=retry, state=x,
                        time=(t + interval if predicting and not second_half else target), dt=interval,
                        n_vars=nv, edge_index=grid.edge_index,
                        output=Path(output), export=c["EXPORT_GNN"])
            if physics.phase_state is not None:
                meta.update(phase_state=physics.phase_state.copy(), row_scaling=scaling,
                            variable_names=physics.variable_names,
                            component_names=physics.component_names)
            solves += 1
            it += 1
            try:
                dx = solver.solve(J, r, meta)
            except (np.linalg.LinAlgError, ArithmeticError, RuntimeError) as exc:
                if not guard or (isinstance(exc,RuntimeError) and not str(exc).startswith(("CPR residual","FGMRES failed"))):
                    raise
                failure, detail = "linear", str(exc)
                break
            if not np.isfinite(dx).all():
                failure, detail = "nonfinite", "Nonfinite linear correction"
                break
            previous = physics.phase_state
            try:
                x = physics.update(x, dx)
            except (np.linalg.LinAlgError, ArithmeticError) as exc:
                if not guard:
                    raise
                failure, detail = "flash", str(exc)
                break
            if previous is not None:
                count += np.count_nonzero(previous != physics.phase_state)

        # Only screen difficult intervals that needed a restart. One
        # optional refinement, before any inventory or well-rate commit.
        if (converged and fractions and transport and guard and not retry
                and not changed_controls and guard.max_cuts > 1
                and dt / 2 >= guard.min_dt and t + dt / 2 > t):
            reason = transport(dt)
            if reason:
                failure, detail, converged = "transport", reason, False

        if not converged:
            physics.phase_state = flags[-1]
            retry += 1
            rejected += 1
            if guard:
                retry_dt = guard.reject(t,dt,it,error,retry,failure,detail)
                dt = retry_dt if retry_dt is not None else dt * .5
            else:
                dt *= .5
            if not guard and (retry > 24 or t+dt == t):
                raise RuntimeError(f"Newton failed at day {t/DAY:g}")
            continue

        if compare and len(states) >= 2 and not changed_controls:
            # Optional full-interval root check. Reuse the requested solver and
            # count all work, including a discarded trial, before committing.
            def correction(matrix, residual, trial, scale, *, at=target, interval=dt):
                nonlocal solves, it
                it += 1
                solves += 1
                meta = dict(step=len(times), iteration=it, retry=retry, state=trial,
                            time=at, dt=interval, n_vars=nv, edge_index=grid.edge_index,
                            output=Path(output), export=c["EXPORT_GNN"],
                            phase_state=physics.phase_state.copy(), row_scaling=scale,
                            variable_names=physics.variable_names,
                            component_names=physics.component_names)
                return solver.solve(matrix, residual, meta)

            alternative = compare(x, old, dt, states[-2], dt/(t-times[-2]),
                                  target/DAY, tolerance, correction)
            if alternative is not None:
                x, q, error, changes = alternative
                count += changes
        if guard:
            guard.accepted(target,dt,retry)
        retry = 0
        t = target
        old = physics.inventory(x)
        times.append(t)
        states.append(x)
        flags.append(physics.phase_state)
        switches.append(count)
        rates.append(q)
        if schedule:
            schedule.record(q)
        iterations.append(it)
        errors.append(error)
        if progress:
            progress(len(times)-1, t/DAY, dt/DAY, it, error, perf_counter()-start)
        accepted_dt = dt
        if c.get("REPLAY_REPORT_STEPS") and target in reports:
            dt = min(c["DT_MAX"], end-t)
        elif c.get("RESUME_AFTER_REPORT") and proposed>dt and it<=5:
            dt = min(proposed, c["DT_MAX"], end-t)
        else:
            dt = min(dt*1.5, c["DT_MAX"], end-t)
        if limit_growth and t < end:
            dt = min(end-t, limit_growth(accepted_dt, dt, changed_controls, proposed, it))

    # An opt-in reporter can consume the completed history one frame at a time.
    history = states if getattr(physics, "consume_history", False) else np.array(states)
    result = physics.report(history, np.array(rates), np.array(times), np.array(flags))
    result.update(times=np.array(times), iterations=iterations, residual=errors,
                  switches=switches, rejected=rejected, solves=solves, runtime=perf_counter()-start)
    if schedule:
        schedule.export(result)
    return result
