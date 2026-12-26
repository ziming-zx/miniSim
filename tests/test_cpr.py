"""Run with python -m unittest tests.test_cpr from the MiniSim checkout."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from core.cpr import BlockILU, CPRPreconditioner
from core.fgmres import fgmres
from core.linear_solver import LinearSolver


class SolverTests(unittest.TestCase):
    def test_flexible_restarts(self):
        A = np.diag(np.arange(1., 9.))
        b = np.ones(8)
        history = []
        def apply(v):
            return v / (1 + len(history) % 3)
        x, info = fgmres(A, b, apply, restart=3, rtol=1e-9, callback=history.append)
        self.assertEqual(info, 0)
        self.assertGreater(len(history), 3)
        np.testing.assert_allclose(A @ x, b, atol=1e-8)
        self.assertEqual(fgmres(A, b, max_iter=1)[1], 1)
        np.testing.assert_array_equal(fgmres(A, b*0)[0], b*0)

    def test_restriction_and_smoothing(self):
        rng = np.random.default_rng(5)
        J = csr_matrix(10*np.eye(6) + rng.normal(size=(6, 6)))
        r = rng.normal(size=6)
        P = np.eye(6)[:, ::3]
        D = J.toarray()
        D[:3, 3:] = D[3:, :3] = 0
        R = P.T @ np.linalg.inv(D)
        def hook(A, b):
            np.testing.assert_allclose(A.toarray(), R @ J @ P)
            np.testing.assert_allclose(b, R @ r)
            return np.ones(2)
        # Complete block pattern means ILU(0) is exact.
        M = CPRPreconditioner(hook).setup(J.tobsr(blocksize=(2, 2)))
        np.testing.assert_allclose(J @ M(r), r, atol=1e-12)
        solver = LinearSolver(preconditioner=BlockILU())
        np.testing.assert_allclose(J @ solver.solve(J, r, {}), -r, atol=1e-10)
