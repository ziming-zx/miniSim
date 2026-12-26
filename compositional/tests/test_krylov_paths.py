"""Parity of reordered ILU data, fixed pressure cycles and true residuals."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix

from core import variable_cpr as blocks
from core.fgmres import fgmres


class KrylovPaths(unittest.TestCase):
    @unittest.skipUnless(hasattr(blocks.lib, "factor_stream"), "Optional streamed ILU")
    def test_asymmetric_streamed_factor(self):
        rng = np.random.default_rng(724)
        n = 4096
        # Unequal lower/upper counts, empty lower rows and asymmetric fill.
        i = np.arange(n)
        r = np.r_[i, i[::2], i[512:], i[:-512], i[1024::3]]
        c = np.r_[i, i[::2] + 1, i[512:] - 512, i[:-512] + 512, i[1024::3] - 1024]
        order = np.lexsort((c, r))
        ptr = np.r_[0, np.bincount(r).cumsum()].astype(np.int32)
        diag = np.flatnonzero(r[order] == c[order]).astype(np.int32)
        for m in (2, 4, 7, 11):
            data = rng.normal(scale=0.02, size=(len(r), m, m))
            data[diag] += np.eye(m)
            matrix = bsr_matrix(
                (data, c[order].astype(np.int32), ptr), shape=(n * m, n * m)
            )
            with patch.object(blocks, "nt", 1):
                seq = blocks.BlockILU(matrix, diag)
            with patch.object(blocks, "nt", 3):
                fast = blocks.BlockILU(matrix, diag, stream=True)
            self.assertTrue(fast.stream)
            # Compare every block, including the inverse diagonal.
            rows = np.repeat(i, np.diff(ptr))
            k = np.arange(len(c))
            permutation = k + fast.shift[rows, (k >= diag[rows]).astype(int)]
            np.testing.assert_array_equal(np.sort(permutation), k)
            np.testing.assert_array_equal(fast.lu[permutation], seq.lu)
            for _ in range(2):
                rhs = rng.normal(size=n * m)
                np.testing.assert_array_equal(seq(rhs), fast(rhs))

    @unittest.skipUnless(hasattr(blocks.lib, "apply_stream"), "Optional streamed ILU")
    def test_narrow_chain_stays_serial(self):
        n = 4096
        row = np.arange(n)
        a = csr_matrix(
            (np.ones(2 * n - 1), (np.r_[row, row[1:]], np.r_[row, row[:-1]])),
            shape=(n, n),
        )
        a = a.tobsr(blocksize=(1, 1))
        diag = (a.indptr[1:] - 1).astype(np.int32)
        with patch.object(blocks, "nt", 4):
            ilu = blocks.BlockILU(a, diag, stream=True)
        self.assertFalse(ilu.stream)
        np.testing.assert_array_equal(a @ ilu(np.ones(n)), np.ones(n))

    @unittest.skipUnless(
        hasattr(blocks.lib, "restrict_residual"), "Native multigrid optional"
    )
    def test_one_vcycle(self):
        import pyamg

        rng = np.random.default_rng(997)
        for dims in [(5, 7), (100, 94)]:
            a = pyamg.gallery.poisson(dims, format="csr")
            a.data *= rng.uniform(0.95, 1.05, len(a.data))
            a.setdiag(a.diagonal() + 0.2)
            mg = pyamg.ruge_stuben_solver(
                a,
                presmoother=("gauss_seidel", {"sweep": "forward"}),
                postsmoother=("gauss_seidel", {"sweep": "backward"}),
            )
            ref = mg.aspreconditioner(cycle="V")
            fast = blocks.pressure_cycle(mg, True)
            self.assertIsInstance(fast, blocks.PressureCycle)
            self.assertNotIsInstance(
                blocks.pressure_cycle(mg, False), blocks.PressureCycle
            )
            old = []
            for rhs in (
                np.zeros(a.shape[0]),
                rng.normal(size=a.shape[0]),
                rng.normal(size=2 * a.shape[0])[::2],
            ):
                keep = rhs.copy()
                x = fast @ rhs
                np.testing.assert_array_equal(rhs, keep)
                y = ref @ rhs
                old.append((x, y))
            for x, y in old:
                np.testing.assert_array_equal(x, y)

    def test_restarts_nonzero_guess(self):
        a = np.diag(np.linspace(0.95, 1.6, 81)) + np.eye(81, k=1) * 0.05
        b = np.arange(81.0)
        backup = b.copy()
        hist = []
        x, status = fgmres(
            a, b, x0=b, restart=3, max_iter=60, rtol=1e-12, residual_out=hist
        )
        self.assertEqual(status, 0)
        np.testing.assert_array_equal(b, backup)
        self.assertAlmostEqual(hist[0], np.linalg.norm(a @ x - b) / np.linalg.norm(b))
        self.assertLessEqual(hist[0], 1e-12)
