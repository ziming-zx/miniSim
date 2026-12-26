"""Bound numerical retries and distinguish invalid input from numerical failure."""

from collections import deque

import numpy as np

from . import DAY


class CriticalPath:
    """Bounded continuation at a nearly degenerate hydrocarbon split.

    Three Newton corrections per fraction. Extrapolate the last two or
    three states in the step fraction, then apply the usual physical update.
    All points refer to the same accepted inventory and the same controls.
    """

    nodes = (0.25, 0.5, 0.625, 0.75, 0.8125, 0.875, 0.9375, 0.96875, 0.984375)

    def __init__(self, update):
        self.update = update
        self.samples = deque(maxlen=2)

    def __len__(self):
        return 3 * len(self.nodes)

    def __getitem__(self, k):
        return self.nodes[k // 3]

    def guess(self, k, x):
        if k % 3:
            return x
        w = self[k - 1] if k else 0.0
        target = self[k] if k < len(self) else 1.0
        result = x
        if self.samples:
            u, xu = self.samples[-1]
            slope = (x - xu) / (w - u)
            change = slope * (target - w)
            if len(self.samples) == 2:
                v, xv = self.samples[0]
                curvature = (slope - (xu - xv) / (u - v)) / (w - v)
                change += curvature * (target - u) * (target - w)
            try:
                result = self.update(x, change)
            except (ArithmeticError, np.linalg.LinAlgError):
                # Extrapolation is optional. Continue from the last iterate.
                result = x
        self.samples.append((w, x))
        return result


class SimulationFailure(RuntimeError):
    def __init__(self, category, detail, **context):
        self.details = dict(category=category, detail=detail, **context)
        super().__init__(f"{category}: {detail} {context}")


class StepGuard:
    def __init__(self, case):
        self.max_steps = int(case.get("MAX_STEPS", 100000))
        self.max_cuts = int(case.get("MAX_CUTS", 12))
        self.min_dt = float(case.get("DT_MIN", 0.0))
        if (
            self.max_steps < 1
            or self.max_cuts < 0
            or not 0 <= self.min_dt <= case["DT_MAX"]
        ):
            raise ValueError("Invalid MAX_STEPS, MAX_CUTS or DT_MIN")
        self.rejections = []
        self.recent = deque(maxlen=16)
        self.high_water = 0.0
        self.adaptive = case.get("ADAPTIVE_NEWTON", True) and not case.get(
            "REPLAY_REPORT_STEPS", False
        )
        self.peaks = deque(maxlen=8)
        self.max_dt = case["DT_MAX"]
        self.previous_cut = False
        self.cooldown = 0
        self.slow_growth_steps = 0
        # Opt in only: skipping the ramp can increase time-discretization error.
        self.recover_report = case.get("RECOVER_REPORT_DT", False)
        self.report_recoveries = 0

    def cycle(self, iteration, row, signed, tolerance):
        """Compare two complete periods of the signed maximum scaled defect."""
        if not self.adaptive or abs(signed) <= 1000 * tolerance:
            self.peaks.clear()
            return 0
        self.peaks.append((row, signed))
        if iteration < 5:
            return 0
        for period in (2, 3, 4):
            if len(self.peaks) < 2 * period:
                break
            a = list(self.peaks)[-2 * period :]
            # A slowly shrinking peak alone is not evidence of a cycle.
            if all(i == a[0][0] and (v > 0) == (a[0][1] > 0) for i, v in a):
                continue
            if all(
                i == j and abs(x - y) <= 0.02 * min(abs(x), abs(y))
                for (i, x), (j, y) in zip(a, a[period:])
            ):
                return period
        return 0

    def limit_growth(self, accepted, proposed, changed_controls, requested, iterations):
        """Separate report clipping from repeated nonlinear step failures."""
        if not self.adaptive:
            return proposed
        retries = self.recent[-1][1]
        if changed_controls:
            self.cooldown = 0
            self.previous_cut = False
        if retries > 1 or (retries and self.previous_cut):
            self.cooldown = 2
        self.previous_cut = bool(retries)
        if self.cooldown:
            self.cooldown -= 1
            if proposed > 1.25 * accepted:
                self.slow_growth_steps += 1
                return 1.25 * accepted
        elif (
            self.recover_report
            and not retries
            and not changed_controls
            and requested == self.max_dt
            and accepted < 0.25 * requested
            and iterations <= 3
            and proposed < 0.5 * requested
        ):
            # A cheap remainder at the established ceiling should not
            # start a geometric ramp from a potentially tiny report step.
            self.report_recoveries += 1
            return 0.5 * requested
        return proposed

    def start(self, t, dt, step):
        self.peaks.clear()
        if step > self.max_steps or not np.isfinite(dt) or dt <= 0 or t + dt <= t:
            raise SimulationFailure(
                "step_limit",
                "Step budget exhausted or time cannot advance",
                day=t / DAY,
                step=step,
                dt_days=dt / DAY,
            )

    def accepted(self, t, dt, retry):
        # Independent of absolute time units: reject a sustained cut cascade,
        # not a few short reporting intervals or a small user-selected DT_MAX.
        self.high_water = max(self.high_water, dt)
        self.recent.append((dt, retry))
        tail = list(self.recent)[-6:]
        collapse = (
            len(tail) == 6
            and all(cuts for _, cuts in tail)
            and dt < 1e-4 * self.high_water
            and dt < tail[0][0] / 10
        )
        if collapse or (
            len(self.recent) == 16
            and sum(v[1] for v in self.recent) >= 10
            and sum(v[0] for v in self.recent) < 0.25 * self.high_water
        ):
            raise SimulationFailure(
                "stagnation",
                "Persistent cuts and negligible progress",
                day=t / DAY,
                dt_days=dt / DAY,
                cuts=len(self.rejections),
                last_rejection=self.rejections[-1] if self.rejections else None,
            )

    def reject(self, t, dt, it, error, retry, reason, detail):
        item = dict(
            day=float(t / DAY),
            dt_days=float(dt / DAY),
            iteration=it,
            residual=float(error) if np.isfinite(error) else None,
            retry=retry,
        )
        self.rejections.append(dict(category=reason, detail=detail, **item))
        if retry > self.max_cuts or dt / 2 < self.min_dt or t + dt / 2 <= t:
            raise SimulationFailure(reason, detail, **item)
        # After a detected cycle or an exhausted Newton budget, take a smaller
        # first step across the transition. Rebuild toward the original
        # report time using the normal growth rule. Keep other retries at 1/2.
        if reason == "newton" and t + dt / 4 > t:
            return max(self.min_dt, dt / 4)
        return dt / 2


def check_result(d, end):
    t = d["times"]
    if (
        t[0] != 0
        or not np.isclose(t[-1], end, atol=1e-8, rtol=0)
        or not np.all(np.diff(t) > 0)
    ):
        raise SimulationFailure(
            "incomplete", "Time axis did not reach the requested end"
        )
    for key in (
        "pressure",
        "sw",
        "sg",
        "so",
        "z",
        "component_rate_mol_s",
        "inventory_mol",
        "bhp",
        "balance_peak",
        "residual",
        "oil_rate",
        "gas_rate",
        "water_rate",
        "cum_oil",
        "cum_water",
        "cum_gas",
        "cum_injection",
        "cum_gas_injection",
    ):
        if not np.isfinite(d[key]).all():
            raise SimulationFailure("nonfinite", key)
    if (
        np.min(d["pressure"]) <= 0
        or min(d[k].min() for k in ("sw", "sg", "so", "z")) < -1.0e-10
        or np.max(abs(d["sw"] + d["so"] + d["sg"] - 1)) > 1.0e-10
        or np.max(abs(d["z"].sum(-1) - 1)) > 1.0e-10
    ):
        raise SimulationFailure(
            "physical_bounds", "Pressure, saturation or composition out of bounds"
        )
    if np.max(d["residual"]) > 2e-10:
        raise SimulationFailure("newton", "Unconverged accepted state")
    if np.max(d["balance_peak"]) >= 1e-7:
        raise SimulationFailure(
            "balance", "Per-component imbalance", peak=float(max(d["balance_peak"]))
        )
