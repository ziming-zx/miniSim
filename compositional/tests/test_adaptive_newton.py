"""Short, deterministic checks for the compositional Newton controller."""

import unittest
from types import SimpleNamespace

import numpy as np

from compositional import DAY
from compositional.model import Compositional
from compositional.stability import StepGuard
from core.simulator import simulate


class Cycles(unittest.TestCase):
    def guard(self, **opts):
        g = StepGuard(dict(DT_MAX=DAY, **opts))
        g.start(0, DAY, 1)
        return g

    def test_complete_cycles(self):
        for period in (2, 3, 4):
            g = self.guard()
            for i in range(1, 2 * period + 1):
                actual = g.cycle(
                    i, i % period, (-1) ** (i % period) * (i % period + 1), 2e-10
                )
                self.assertEqual(actual, period if i >= max(2 * period, 5) else 0)
            if period == 2:
                self.assertEqual(g.cycle(5, 1, -2.0, 2e-10), 2)
            g.start(DAY, DAY, 2)
            self.assertFalse(g.peaks)

    def test_avoid_false_positives(self):
        for config, ratio, amplitude, sign in [
            ({}, 0.7, 1.0, -1),
            ({}, 1.0, 1.0, 1),
            ({}, 1.0, 1.0e-9, -1),
            ({"REPLAY_REPORT_STEPS": True}, 1.0, 1.0, -1),
            ({"ADAPTIVE_NEWTON": False}, 1.0, 1.0, -1),
        ]:
            g = self.guard(**config)
            for i in range(1, 14):
                self.assertFalse(g.cycle(i, 5, amplitude * (sign * ratio) ** i, 2e-10))

    def test_protect_near_critical_branch(self):
        state = SimpleNamespace(flags=np.ones(1), rho=np.array([[100.0, 1000.0, 96.0]]))
        m = SimpleNamespace(
            n_vars=2,
            step_guard=self.guard(),
            _accepted=(None, state),
            _last=(None, state),
        )
        for i in range(1, 13):
            self.assertIsNone(
                Compositional.newton_cycle(
                    m, i, np.array([(-1.0) ** i, 0]), np.array([1.0, 0.0]), 1.0, 1.0e-10
                )
            )

    def test_cooldown_never_extends_the_proposal(self):
        g = self.guard()

        def advance(retry, proposal=6, changed=False):
            g.accepted(4, 4, retry)
            return g.limit_growth(4, proposal, changed, 4, 5)

        self.assertEqual(advance(1), 6)
        self.assertEqual(advance(1), 5)
        self.assertEqual(advance(0, 1), 1)
        self.assertEqual(advance(0), 6)
        self.assertEqual(advance(2), 5)
        self.assertEqual(advance(0, changed=True), 6)
        self.assertEqual(g.slow_growth_steps, 2)

    def test_report_recovery(self):
        for replay, recovery in ((True, True), (False, False), (False, True)):
            g = self.guard(REPLAY_REPORT_STEPS=replay, RECOVER_REPORT_DT=recovery)
            g.accepted(DAY, 1, 0)
            self.assertEqual(
                g.limit_growth(1, 1.5, False, DAY, 3),
                DAY / 2 if recovery and not replay else 1.5,
            )
            self.assertEqual(g.limit_growth(1, 1.5, False, DAY, 5), 1.5)
            self.assertEqual(g.limit_growth(1, 1.5, True, DAY, 2), 1.5)
            g.accepted(DAY, 1, 1)
            self.assertEqual(g.limit_growth(1, 1.5, False, DAY, 2), 1.5)

    def test_retry_resets_iterate_and_preserves_inventory(self):
        c = {"TMAX": DAY, "DT_INIT": DAY, "DT_MAX": DAY, "EXPORT_GNN": False}
        guard = self.guard()
        state = SimpleNamespace(
            flags=np.zeros(1), rho=np.array([[700.0, 1000.0, 90.0]])
        )

        def assemble(x, old, dt):
            return (x * (1 + dt / DAY) - old, 1 + dt / DAY, x.copy())

        def solve(j, r, meta):
            return -r / j * (2 if meta["dt"] == DAY else 1)

        m = SimpleNamespace(
            grid=SimpleNamespace(edge_index=[]),
            n_vars=1,
            initial=np.ones(1),
            initial_phase_state=None,
            inventory=lambda x: x.copy(),
            assemble=assemble,
            scaling=lambda x, dt: 1.0,
            step_guard=guard,
            newton_predictor=lambda: (),
            update=lambda x, dx: x + dx,
            report=lambda x, q, t, flags: {"x": x},
            _accepted=(None, state),
            _last=(None, state),
        )
        m.newton_cycle = lambda *args: Compositional.newton_cycle(m, *args)
        d = simulate(m, c, solver=SimpleNamespace(solve=solve))
        self.assertEqual(d["rejected"], 1)
        self.assertEqual(guard.rejections[0]["iteration"], 5)
        self.assertEqual(d["times"][-1], DAY)
        self.assertEqual(d["times"][1], DAY / 4)
        self.assertAlmostEqual(
            d["x"][-1, 0], 1 / np.prod(1 + np.diff(d["times"]) / DAY)
        )
        self.assertEqual(d["solves"] - sum(d["iterations"]), 5)
