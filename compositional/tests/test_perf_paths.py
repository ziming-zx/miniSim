"""Equivalence tests for disposable buffers and vectorized lookups."""

import unittest

import numpy as np
from scipy.sparse import bsr_matrix

from compositional import deck_model, rock_fluid
from compositional.report import summarize
from compositional.tests.test_compositional import read
from core.fgmres import fgmres
from core.variable_cpr import VariableCPR


class ImplementationTests(unittest.TestCase):
    def test_verified_residual_and_inplace_preconditioning(self):
        a = np.diag(np.arange(1.0, 8.0)) + np.eye(7, k=1) * 0.05
        calls = []

        def into(x, y):
            np.multiply(x, 0.5, out=y)

        for rhs in (np.zeros(7), np.arange(7.0)):
            for limit in (1, 40):
                opts = {"max_iter": limit, "restart": 4, "rtol": 1e-7}
                ref, flag = fgmres(a, rhs, lambda x: x * 0.5, **opts)
                x, info = fgmres(a, rhs, apply_into=into, residual_out=calls, **opts)
                self.assertEqual(info, flag)
                np.testing.assert_array_equal(ref, x)
                self.assertAlmostEqual(
                    calls.pop(),
                    np.linalg.norm(rhs - a @ x) / (np.linalg.norm(rhs) or 1.0),
                )

    def test_scal_intervals(self):
        rng = np.random.default_rng(471)
        knots = np.array([0.0, 0.15, 0.2, 0.21, 0.5, 0.95, 1.0])
        table = np.column_stack(
            (knots, [0, 0, 0, 0.01, 0.3, 0.79, 0.85], [1, 0.9, 0.6, 0.5, 0.12, 0, 0])
        )
        sw = np.r_[
            knots,
            np.nextafter(knots, 0),
            np.nextafter(knots, 1),
            rng.uniform(-0.2, 1.2, 3100),
        ]
        sg = sw[::-1]
        tables = {
            "SWT": table,
            "SLT": table,
            "SWT2": table.copy(),
            "RTYPE": rng.integers(1, 3, len(sw)),
        }
        tables["SWT2"][1:4, 2] *= 0.8
        for width in (0.05, 0.3):
            full = rock_fluid.tabulated(sw, sg, tables, endpoint_width=width)
            pieces = []
            for i in range(0, len(sw), 500):
                part = slice(i, i + 500)
                t = dict(tables, RTYPE=tables["RTYPE"][part])
                pieces.append(
                    rock_fluid.tabulated(sw[part], sg[part], t, endpoint_width=width)
                )
            for a, sub in zip(full, zip(*pieces)):
                np.testing.assert_array_equal(a, np.vstack(sub))

    def test_solver_ownership(self):
        rng = np.random.default_rng(74)
        for m in [2, 3, 4, 5, 6, 7, 8, 9, 10, 13]:
            n = 9
            dense = np.kron(np.eye(n) * 4 + np.eye(n, k=1), np.eye(m))
            dense += rng.normal(0, 0.001, dense.shape)
            dense[:, ::m] *= 1.0e-7
            a = bsr_matrix(dense, blocksize=(m, m))
            a.diag_slots = np.arange(n, dtype=np.int32) * (n + 1)
            r = rng.normal(size=n * m)
            old = VariableCPR(lag=True)
            owned = VariableCPR(lag=True, consume_blocks=True)
            data = a.data.copy()
            for step, retry in [(1, 0), (2, 1)]:
                meta = {"step": step, "retry": retry, "iteration": 1, "n_vars": m}
                ref = old.solve(a, r, meta)
                np.testing.assert_array_equal(a.data, data)
                got = owned.solve(a, r, meta)
                np.testing.assert_array_equal(got, ref)
                a.data[:] = data

    def test_consume_history(self):
        m = deck_model.build_model(dict(read(), snapshots=True))
        states = []
        flags = []
        for i in range(3):
            x = m.initial.copy()
            x[:: m.n_vars] -= i * 1.0e4
            m.inventory(x)
            states.append(x)
            flags.append(m._last[1].flags)
        args = (
            np.zeros((3, len(m.wells), 4 + m.n_vars)),
            np.arange(3.0),
            np.array(flags),
        )
        ref = summarize(m, np.stack(states), *args)
        got = summarize(m, states, *args)
        self.assertFalse(m.snapshots)
        self.assertTrue(all(s is None for s in states))
        for k in ref:
            np.testing.assert_array_equal(got[k], ref[k])
