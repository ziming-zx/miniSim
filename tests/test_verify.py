"""Numerical checks for Phase 1. Run from the repository root."""
from pathlib import Path
from scipy.sparse import csr_matrix
from core.linear_solver import LinearSolver
from core.simulator import simulate
from core.parser import parse, MD
from time import perf_counter
import tempfile
import numpy as np
from core.parser import read_case, DAY, BAR
from core.grid import Grid
from core.physics import TwoPhase
from run_cli import run


def check_jacobian(c):
    small = dict(c, CART=(3, 3, 2),
                 wells=[("I", "INJ", 1, 1, 0, 1, .1, 100/DAY),
                        ("P", "PROD", 0, 0, 0, 1, .1, 230*BAR)])
    g = Grid(small)
    model = TwoPhase(g, small)
    x = model.initial.copy()
    x[::2] += np.arange(g.n)*.2*BAR
    x[1::2] = np.linspace(.28, .68, g.n)
    old = model.inventory(model.initial)
    _, jac, _ = model.assemble(x, old, 8*DAY)
    finite = np.empty(jac.shape)
    for k in range(x.size):
        perturb = np.zeros_like(x)
        h = perturb[k] = (10., 1e-6)[k % 2]
        plus = model.assemble(x+perturb, old, 8*DAY)[0]
        minus = model.assemble(x-perturb, old, 8*DAY)[0]
        finite[:, k] = (plus-minus)/(2*h)
    scale = np.tile([BAR, 1], g.n)
    error = np.linalg.norm((jac.toarray()-finite)*scale)/np.linalg.norm(finite*scale)
    print(f"Scaled Jacobian relative Frobenius error {error:.3e}")
    assert error < 1e-5


def check_retry():
    class FailOnce(LinearSolver):
        def solve(self, J, r, meta):
            dx = super().solve(J, r, meta)
            if meta["step"] == 1 and not meta["retry"]:
                return np.full_like(dx, np.nan)
            return dx

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        arr = np.arange(675).reshape(15, 15, 3) + 100
        np.save(root/"rock.npy", arr)
        deck = Path("cases/five_spot_3d.dat").read_text()
        c = parse(deck.replace("PERMI 200", "PERMI rock.npy"), root)
        c.update(EXPORT_GNN=True, TMAX=c["DT_INIT"])
        grid = Grid(c)
        np.testing.assert_allclose(grid.perm[:, 0]/MD, arr.ravel(order="F"))
        model = TwoPhase(grid, c)
        d = simulate(model, c, root, solver=FailOnce())
        files = list((root/"gnn_dataset").glob("*.npz"))
        assert len(files) == d["solves"] and d["rejected"] == 1
        worst = 0
        for path in files:
            with np.load(path) as z:
                J = csr_matrix((z["J_data"], z["J_indices"], z["J_indptr"]),
                               shape=z["J_shape"])
                r = z["r"]
                worst = max(worst, np.linalg.norm(J@z["dx"]+r)/np.linalg.norm(r))
                if "step_0001_iter_01" in path.name:
                    np.testing.assert_equal(z["state"], model.initial)
        print(f"Forced retry, {len(files)} exports, max relative linear residual {worst:.3e}")
        assert worst < 1e-7


def verify():
    start = perf_counter()
    c = read_case("cases/five_spot_3d.dat")
    check_jacobian(c)
    check_retry()
    with tempfile.TemporaryDirectory() as folder:
        d = run(c, folder)
        with np.load(folder+"/results.npz") as saved:
            for key in saved.files:
                if saved[key].dtype.kind in "fi":
                    assert np.isfinite(saved[key]).all(), key
    p, sw = d["pressure"], d["sw"]
    assert d["times"][-1] == c["TMAX"]/DAY
    assert sw.min() >= 0 and sw.max() <= 1
    inj, *prod = d["well_cells"][:, 0]
    assert sw[-1, inj] > sw[0, inj] and sw[-1, inj+1] > sw[0, inj+1]
    assert p[-1, inj] > p[-1, prod].max() > 230
    assert p[-1, prod].max() < p[0, prod].min()
    for key in ("oil_rate", "water_rate"):
        q = d[key][:, 1:]
        np.testing.assert_allclose(q, np.broadcast_to(q[:, :1], q.shape), atol=1e-8)
    assert np.all(np.diff(sw[-1].reshape(3, -1).mean(axis=1)) > 0)
    assert np.all(np.diff(p[-1].reshape(3, -1), axis=0) > 0)

    # Reconstruct inventories independently from the output in engineering units.
    pv = d["por"]*np.prod(d["size"])
    dt = np.diff(d["times"])
    for phase, sat, rate in [("OIL", 1-sw, -d["oil_rate"]),
                             ("WATER", sw, d["injection_rate"]-d["water_rate"])]:
        inv = (pv*sat*np.exp(c["COMP_"+phase]*(p*BAR-c["PREF"]))).sum(axis=1)
        net = dt @ rate[1:].sum(axis=1)
        error = abs(inv[-1]-inv[0]-net)/inv[0]
        print(f"{phase} imbalance / initial inventory {error:.3e}")
        assert error < 1e-5
    print(f"PASS {d['times'][-1]:g} days | {len(dt)} accepted | {d['rejected']} rejected"
          f" | {d['solves']} Newton solves | simulation {d['runtime']:.2f}s"
          f" | verification {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    verify()
