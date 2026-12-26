"""Implementation of the core.simulator physics protocol."""

from time import perf_counter

import numpy as np

from . import FixedCSR, scal
from .assembly import faces, gravity_terms, properties, water_reversal
from .branches import compare_roots
from .stability import CriticalPath, StepGuard
from .thermo import Thermo
from .wells import Connection


class Compositional:
    water_mw = 0.01801528
    compare_roots = compare_roots

    def __init__(self, grid, c):
        self.grid, self.case = grid, c
        self.event_step_fraction = c.get("DT_EVENT_FRACTION", 0.0)
        self.step_guard = StepGuard(c)
        self.water_moles = c["DENWS"] / self.water_mw
        self.thermo = Thermo(c)
        self.n_vars = nv = self.thermo.n + 1
        self.component_names = ["H2O"] + c["fluid"].data["names"]
        self.variable_names = ["P", "Sw"] + [
            "z_" + self.component_names[i + 1] for i in self.thermo.ind
        ]
        self.ids, self.regions = scal.region_data(grid, c)
        self.initial = np.tile(
            np.r_[c["PINIT"], c["SWINIT"], c["ZINIT"][self.thermo.ind]], grid.n
        )
        if "PINIT_K" in c:
            self.initial[::nv] = np.repeat(c["PINIT_K"], grid.shape[0] * grid.shape[1])
        self.wells = [Connection(spec, self) for spec in c["wells"]]
        if c.get("block_system"):
            if "." in __package__:
                from ..core.variable_cpr import BlockPattern
            else:
                from core.variable_cpr import BlockPattern
            self.layout = BlockPattern(grid, self.wells, nv)
        else:
            self.layout = FixedCSR(grid, self.wells, nv, portable=True)
        self.snapshots = {}
        self.property_s = self.well_s = self.assembly_s = 0.0
        # Pressure head can still be required for *incoming* flow after
        # a phase disappears. Keep no history for purely horizontal grids.
        self.head_density = np.zeros((grid.n, 3)) if np.any(grid.dz) else None
        self._last = None
        # Retain the results schema. All mobilities now use the converged flash.
        self.roundoff_updates = 0
        self.phase_backtracks = self.predictor_restarts = 0
        self.branch_checks = []
        initial = self.evaluate(self.initial)
        self.phase_state = self.initial_phase_state = initial.flags
        self.ref = initial.stock.sum(axis=1)
        self.scale = np.maximum(initial.stock, self.ref[:, None] * 1e-4)

    def evaluate(self, x):
        if self._last is None or not np.array_equal(self._last[0], x):
            start = perf_counter()
            self._last = x.copy(), properties(self, x)
            self.property_s += perf_counter() - start
        return self._last[1]

    def prepare_step(self, time, x):
        # After a rejected trial the cached flash and warm K values describe
        # the rejected state. Restore the accepted branch before retrying.
        self._last = self._accepted
        self.phase_state = self._accepted[1].flags
        # The native batch may update K before a fallback raises, even if
        # evaluate() never got far enough to replace self._last.
        if self.thermo.batch and self._warm is not None:
            batch = self.thermo.batch
            if batch.warm is None or batch.warm.shape != self._warm.shape:
                batch.warm = self._warm.copy()
            else:
                np.copyto(batch.warm, self._warm)

    def predictor_inventory(self, x):
        """Read-only midpoint stock. Do not update snapshots, warm or head history."""
        return self.evaluate(x).stock

    def inventory(self, x):
        a = self.evaluate(x)
        # Keep only the previous accepted saturations, never the trial flash
        # or its Jacobian. Accepted arrays are immutable throughout a run.
        self._previous_sat = (
            self._accepted[1].sat if hasattr(self, "_accepted") else None
        )
        self._accepted = self._last
        if self.head_density is not None:
            # inventory() is called only on initialization and accepted steps.
            # A rejected flash or continuation trial must never seed this cache.
            np.copyto(self.head_density, a.rho, where=a.sat > 1e-12)
        self._warm = (
            self.thermo.batch.warm.copy()
            if self.thermo.batch and self.thermo.batch.warm is not None
            else None
        )
        if self.case.get("snapshots"):
            self.snapshots[id(x)] = (a.stock.sum(0), a.sat)
        return a.stock.copy()

    def scaling(self, x, dt):
        return (dt / self.scale).ravel()

    def assemble(self, x, old, dt):
        a = self.evaluate(x)
        self.phase_state = a.flags
        start = perf_counter()
        if self.head_density is not None and not hasattr(a, "gravity"):
            a.gravity = gravity_terms(a, self.head_density)
        r = (a.stock - old) / dt
        if self.case.get("block_system"):
            self.layout.assemble(self.grid, a, r, dt, faces)
        else:
            left, right = faces(self.grid, a, r)
        rates = np.zeros((len(self.wells), 4 + self.n_vars))
        terms = []
        end = perf_counter()
        for i, w in enumerate(self.wells):
            rates[i], jac = w.calculate(a, r)
            terms.append(jac)
        self.well_s += perf_counter() - end
        self.assembly_s += end - start
        J = (
            self.layout.add_wells(terms)
            if self.case.get("block_system")
            else self.layout.update(self.grid, a.jac / dt, left, right, terms)
        )
        return r.ravel(), J, rates

    def review_transport(self, dt):
        # A converged continuation can hide a substantial mid-step flow
        # reversal. Resolve it in time, keeping true upstream on each step.
        fraction, face = water_reversal(self.grid, self._accepted[1], self._last[1], dt)
        if fraction > 1e-3:
            return f"Water reversal on {face}, estimated {fraction:.6g} PV"
        return None

    def review_trial(self, iteration, error, first_error):
        # A spike in total hydrocarbon mobility followed by phase loss can
        # drive Newton onto a disconnected root of the implicit transport
        # equations. Track the branch from the accepted inventory instead.
        if iteration == 0:
            self._at_risk = None
        elif iteration == 1 and error > 2 * first_error:
            a = self._accepted[1]
            b = self._last[1]
            risk = (
                (a.flags == 1)
                & (b.flags == 1)
                & (abs(a.rho[:, 0] - a.rho[:, 2]) < 0.10 * a.rho[:, 0])
                & (b.mob[:, ::2].sum(1) > 4 * a.mob[:, ::2].sum(1))
            )
            if risk.any():
                self._at_risk = np.flatnonzero(risk)
        elif self._at_risk is not None and np.any(self.phase_state[self._at_risk] != 1):
            return self.newton_predictor(refine=False)
        return ()

    def newton_cycle(self, iteration, residual, scaled_defect, error, tolerance):
        """Cut an oscillating ordinary trial, preserving critical continuation."""
        guard = self.step_guard
        if not guard.adaptive or iteration < 1:
            return None
        row = int(np.argmax(scaled_defect))
        signed = np.copysign(error, residual[row])
        period = guard.cycle(iteration, row, signed, tolerance)
        if not period:
            return None
        # Keep the continuation budget near a closing tie line. A phase
        # flip there may be a legitimate crossing, even with cyclic defects.
        cells = [i // self.n_vars for i, _ in list(guard.peaks)[-period:]]
        for state in (self._accepted[1], self._last[1]):
            for cell in cells:
                oil, gas = state.rho[cell, ::2]
                if state.flags[cell] == 1 and abs(oil - gas) < 0.1 * max(oil, gas):
                    return None
        return f"Newton cycle of period {period}, peak row {row}"

    def newton_predictor(self, refine=True):
        """One bounded continuation restart when hydrocarbon phases coexist or switch."""
        initial = self._accepted[1].flags
        if not (np.any(initial == 1) or np.any(initial != self.phase_state)):
            return ()
        self.predictor_restarts += 1
        a = self._accepted[1]
        if refine and np.any(
            (initial == 1) & (abs(a.rho[:, 0] - a.rho[:, 2]) < 0.02 * a.rho[:, 0])
        ):
            return CriticalPath(self.update)
        # Three corrections at each intermediate accumulation weight.
        return (0.25,) * 3 + (0.5,) * 3 + (0.75,) * 3 + (0.875,) * 3

    def update(self, x, dx):
        u = x.reshape(-1, self.n_vars)
        d = dx.reshape(u.shape).copy()
        dz = d[:, 2:] @ self.thermo.dz[:, 2:].T
        # Limit the full vector, including the dependent mole fraction.
        z = self.thermo.composition(u)
        factor = min(
            1.0,
            0.35 / max(1e-30, max(abs(d[:, 0] / u[:, 0]))),
            0.20 / max(np.max(abs(dz), initial=0), max(abs(d[:, 1])), 1e-30),
        )
        for value, change in ((z, dz), (u[:, 1], d[:, 1]), (1 - u[:, 1], -d[:, 1])):
            mask = (change < -1e-13) & (value > 1e-12)
            if mask.any():
                factor = min(factor, np.min(-0.99 * value[mask] / change[mask]))
        # Pressure updates can be smaller than one ulp of absolute pressure.
        # Carry FastTwoSum's low term to the next update and evaluate Darcy
        # differences about one common datum. PVT and BHP stay absolute.
        current = self.evaluate(x)
        low = getattr(current, "pressure_low", 0.0)
        for attempt in range(8):
            trial = u + factor * d
            step = factor * d[:, 0] + low
            trial[:, 0] = u[:, 0] + step
            lost = step - (trial[:, 0] - u[:, 0])
            trial[:, 1] = trial[:, 1].clip(0, 1 - 1e-12)
            trial[:, 2:] = trial[:, 2:].clip(min=0)
            trial[:, 2:] /= np.maximum(
                1, trial[:, 2:].sum(axis=1, keepdims=True) + 1e-14
            )
            try:
                a = self.evaluate(trial.ravel())
                # Near a critical point, a small change in z or P can erase a
                # mobile phase. Shorten that crossing, but never lock a label
                # or modify equilibrium. A genuine disappearance is allowed.
                if attempt < 4 and np.any(
                    (current.flags == 1)
                    & (
                        ((a.flags == 0) & (current.sat[:, 2] > 0.05))
                        | ((a.flags == 2) & (current.sat[:, 0] > 0.05))
                    )
                ):
                    self.phase_backtracks += 1
                    factor *= 0.5
                    continue
                a.pressure_low = lost
                a.flux_pressure = (a.pressure - trial[:, 0].mean()) + lost[:, None]
                self.phase_state = a.flags
                return trial.ravel()
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                last_error = exc
                factor *= 0.5
        raise ArithmeticError(f"All damped trials failed: {last_error}") from last_error

    def report(self, states, rates, times, flags):
        from .report import summarize

        return summarize(self, states, rates, times, flags)
