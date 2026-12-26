"""Cross-check native and reference algorithms without a commercial license."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from compositional import BAR, DAY, Fluid, deck_model
from compositional.report import run_compositional
from compositional.tests.test_compositional import read
from compositional.thermo import Thermo
from core import variable_cpr as blocks
from pvtstudio import batch


class Phase4Tests(unittest.TestCase):
    @unittest.skipUnless(batch.lib, "Optional batch kernel")
    def test_flash_tangents(self):
        for name, model in [
            ("Depletion", "PR78"),
            ("CO2", "PR78"),
            ("Condensate", "SRK"),
        ]:
            c = read(name)
            c["fluid"] = Fluid(dict(c["fluid"].data, model=model))
            th = Thermo(c)
            if th.batch is None:
                self.skipTest("Native flash disabled")
            p = np.array([58.0, 112.0, 275.0, 420.0]) * BAR
            z = np.tile(c["ZINIT"], (len(p), 1))
            z[0, -1] = 1e-9
            z[0] /= z[0].sum()
            for pp in [p, p * 1.01]:
                ref = [
                    np.stack(a)
                    for a in zip(*(th.cell(pr, tuple(x)) for pr, x in zip(pp, z)))
                ]
                for fast, slow in zip(th.evaluate(pp, z), ref):
                    diff = np.linalg.norm(fast - slow, axis=0)
                    self.assertLess(
                        np.max(diff / np.maximum(1, np.linalg.norm(slow, axis=0))), 1e-7
                    )
                np.testing.assert_allclose(
                    th.surface(tuple(z[1])), th._surface_reference(z[1]), rtol=1e-9
                )
            self.assertLess(th.batch.fallback, th.batch.count)

    def test_block_assembly(self):
        c = read()
        c.update(
            CART=(2, 1, 2),
            wells=[(("P1", "PROD", 1, 0, 0, 1, 0.1, 10 / DAY), "RATE", 50 * BAR)],
        )
        ref = deck_model.build_model(c)
        x = ref.initial.copy()
        x[:: ref.n_vars] = (110 + np.arange(4)) * BAR
        old = ref.inventory(ref.initial)
        r, J, q = ref.assemble(x, old, DAY)
        for native in [blocks.lib, None]:
            with patch.object(blocks, "lib", native):
                m = deck_model.build_model(dict(c, block_system=True))
                for _ in range(2):
                    rb, B, qb = m.assemble(x, old, DAY)
                    np.testing.assert_allclose(rb, r, atol=1e-12)
                    np.testing.assert_allclose(qb, q, atol=1e-12)
                    np.testing.assert_allclose(
                        B.toarray(), J.toarray(), rtol=1e-11, atol=1e-11
                    )

    def test_variable_block_widths_and_reuse(self):
        rng = np.random.default_rng(43)
        for m in [2, 4, 7, 28]:
            n = 15
            D = np.eye(m) * 5 + rng.normal(size=(m, m)) * 0.03
            A = np.kron(np.eye(n), D) - np.kron(
                np.eye(n, k=1) + np.eye(n, k=-1) + np.eye(n, k=4), np.eye(m)
            )
            A[:, ::m] *= 1e-7
            r = rng.normal(size=n * m)
            for native in [None, blocks.lib]:
                with patch.object(blocks, "lib", native):
                    solver = blocks.VariableCPR(lag=True)
                    for step in [1, 1, 2]:
                        dx = solver.solve(
                            csr_matrix(A),
                            r,
                            dict(n_vars=m, step=step, iteration=2, retry=0),
                        )
                        self.assertLess(
                            np.linalg.norm(A @ dx + r) / np.linalg.norm(r), 5e-8
                        )
                    self.assertEqual(solver.stats["hierarchies"], 2)

    def test_pressure_callback_and_retry(self):
        class Hook:
            def __init__(self):
                self.prepared = 0
                self.calls = 0

            def prepare_pressure(self, matrix):
                self.prepared += 1

            def __call__(self, matrix, rhs):
                self.calls += 1
                return np.linalg.solve(matrix.toarray(), rhs)

        hook = Hook()
        solver = blocks.VariableCPR(lag=True, pressure_solver=hook)
        m = 3
        a = np.kron(np.eye(5) * 4 + np.roll(np.eye(5), 1, axis=1), np.eye(m))
        r = np.arange(1.0, len(a) + 1)
        for retry in (0, 0, 1):
            dx = solver.solve(
                csr_matrix(a), r, dict(n_vars=m, step=1, retry=retry, iteration=2)
            )
            np.testing.assert_allclose(a @ dx, -r, rtol=1e-7)
        self.assertEqual(hook.prepared, 2)
        self.assertGreaterEqual(hook.calls, 3)

    @unittest.skipUnless(batch.lib, "Optional batch kernel")
    def test_reference_inventory_at_two_phase_states(self):
        c = read()
        th = Thermo(c)
        if not th.batch:
            self.skipTest("Native flash disabled")
        p = np.linspace(85.0, 175.0, 13) * BAR
        z = np.tile(c["ZINIT"], (len(p), 1))
        v = th.evaluate(p, z)[0].sum(1)
        reference = np.array([th.cell(pr, tuple(x))[0].sum() for pr, x in zip(p, z)])
        np.testing.assert_allclose(v, reference, rtol=1e-11, atol=0)
        with self.assertRaises(ValueError):
            th.evaluate(p, np.ones_like(z))

    def test_cpr_vs_direct(self):
        c = read("CO2")
        c.update(
            TMAX=0.6 * DAY,
            DT_MAX=0.1 * DAY,
            EVENTS=[
                dict(time=0.2 * DAY, well="P1", action="SHUT"),
                dict(time=0.4 * DAY, well="P1", action="OPEN"),
            ],
        )
        with TemporaryDirectory() as folder:
            ref = run_compositional(c, folder, mode="direct")
            for mode in ["lag", "cpr-amg"]:
                d = run_compositional(c, folder, mode=mode)
                for k in ("pressure", "z", "sg", "sw", "cum_oil", "cum_gas", "times"):
                    np.testing.assert_allclose(d[k], ref[k], rtol=1e-8, atol=1e-9)
                self.assertLess(max(d["balance_peak"]), 1e-7)
                self.assertEqual(
                    d["hierarchies"], d["solves"] if mode == "cpr-amg" else d["steps"]
                )
