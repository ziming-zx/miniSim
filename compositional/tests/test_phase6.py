"""3-D regression tests. No GEM installation or template files required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.sparse import bsr_matrix

from compositional import BAR, DAY, deck_model
from compositional.deck import parse_compositional
from compositional.report import run_compositional
from compositional.tests.test_compositional import check_jacobian, read
from core import variable_cpr as blocks


class Phase6Tests(unittest.TestCase):
    def test_layer_pressure(self):
        p = (
            Path(__file__).resolve().parents[2]
            / "cases/COMP_Depletion/COMP_Depletion.dat"
        )
        text = (
            p.read_text()
            .replace("CART 4 1 1", "CART 4 1 2")
            .replace("PINIT 200", "PINIT_K 200 201")
        )
        c = parse_compositional(text, p.parent)
        m = deck_model.build_model(c)
        np.testing.assert_array_equal(
            m.initial[:: m.n_vars] / BAR, [200] * 4 + [201] * 4
        )
        for raw in ("200", "200 -2", "200 nan", "200 201 202"):
            with self.assertRaisesRegex(ValueError, "PINIT_K"):
                parse_compositional(text.replace("200 201", raw), p.parent)

    def test_event_policy(self):
        p = (
            Path(__file__).resolve().parents[2]
            / "cases/COMP_Depletion/COMP_Depletion.dat"
        )
        raw = p.read_text() + "\nDT_EVENT_FRACTION "
        for value in ("-0.1", "1.2", "nan"):
            with self.assertRaisesRegex(ValueError, "DT_EVENT_FRACTION"):
                parse_compositional(raw + value, p.parent)
        c = parse_compositional(raw + "0.5", p.parent)
        c.update(
            TMAX=4 * DAY,
            DT_INIT=0.25 * DAY,
            DT_MAX=2 * DAY,
            REPORT_DAYS=np.array([4 * DAY]),
            EVENTS=[dict(time=3 * DAY, well="P1", action="SHUT")],
        )
        with TemporaryDirectory() as folder:
            d = run_compositional(c, folder, mode="direct")
            i = np.flatnonzero(d["times"] == 3).item()
            before = d["times"][i] - d["times"][i - 1]
            self.assertAlmostEqual(
                d["times"][i + 1] - 3, max(0.25, min(before * 1.5, 4 - 3) * 0.5)
            )
            self.assertTrue(np.all(d["oil_rate"][i + 1 :] == 0))
            self.assertLess(d["balance_peak"].max(), 1e-7)

    @unittest.skipUnless(hasattr(blocks.lib, "pack_pressure"), "Optional native CPR")
    def test_packed_pressure(self):
        rng = np.random.default_rng(42)
        for m in (2, 3, 7, 12):
            n = 1500
            ptr = np.arange(0, 2 * n + 1, 2, dtype=np.int32)
            col = (
                np.column_stack([np.arange(n), np.roll(np.arange(n), 1)])
                .astype(np.int32)
                .ravel()
            )
            a = rng.normal(size=(2 * n, m, m))
            p = rng.normal(size=n)
            rhs = rng.normal(size=m * n)
            v = np.zeros_like(rhs)
            v[::m] = p
            pack = np.empty((2 * n, m))
            y = np.empty_like(v)
            blocks.lib.pack_pressure(len(col), m, 4, *blocks.ptr(a, pack))
            blocks.lib.pressure_residual(
                n, m, 4, *blocks.ptr(ptr, col, pack, p, rhs, y)
            )
            matrix = bsr_matrix((a, col, ptr), shape=(m * n, m * n))
            np.testing.assert_allclose(y, rhs - matrix @ v, rtol=1e-13, atol=1e-14)

    def test_vertical_flow(self):
        c = read()
        c.update(CART=(1, 1, 4), wells=[], LAYER_DZ=np.array([5.0, 9.0, 7.0, 3.0]))
        self.assertLess(check_jacobian(c, 90), 2e-6)
        m = deck_model.build_model(c)
        native = deck_model.build_model(dict(c, block_system=True))
        x = m.initial.copy()
        x[:: m.n_vars] = np.array([90, 195, 88, 192]) * BAR
        x[1 :: m.n_vars] = [0.29, 0.4, 0.42, 0.32]
        old = m.inventory(x)
        a = m.evaluate(x)
        self.assertTrue(np.any(a.sat[:, 2] > 0) and np.any(a.sat[:, 2] == 0))
        r, j, _ = m.assemble(x, old, DAY)
        b, J, _ = native.assemble(x, old, DAY)
        np.testing.assert_allclose(b, r, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(J.toarray(), j.toarray(), rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(r.reshape(4, -1).sum(0), 0, atol=1e-11)
        # Absent gas on the downstream side cannot alter the upstream gas head.
        a.rho[a.sat[:, 2] == 0, 2] += 50
        np.testing.assert_allclose(m.assemble(x, old, DAY)[0], r, atol=1e-11)

    @unittest.skipUnless(
        hasattr(blocks.lib, "ilu_levels"), "Native level solver optional"
    )
    def test_parallel_ilu_asymmetric(self):
        n = 4096
        m = 3
        row = np.arange(n)
        r = np.r_[row, row[::2], row[512:], row[:-1024]]
        col = np.r_[row, row[::2] + 1, row[512:] - 512, row[:-1024] + 1024]
        order = np.lexsort((col, r))
        ptr = np.r_[0, np.bincount(r).cumsum()].astype(np.int32)
        diag = np.flatnonzero(r[order] == col[order]).astype(np.int32)
        rng = np.random.default_rng(17)
        data = rng.normal(size=(len(r), m, m)) * 0.05
        data[diag] += np.eye(m)
        a = bsr_matrix((data, col[order].astype(np.int32), ptr), shape=(n * m, n * m))
        v = rng.normal(size=n * m)
        with patch.object(blocks, "nt", 1):
            serial = blocks.BlockILU(a, diag)
        with patch.object(blocks, "nt", 4):
            parallel = blocks.BlockILU(a, diag)
        self.assertTrue(parallel.parallel)
        np.testing.assert_array_equal(parallel.lu, serial.lu)
        np.testing.assert_array_equal(parallel(v), serial(v))
