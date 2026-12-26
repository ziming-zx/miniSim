"""Run from the repository root. No changes to the desktop results archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from tests import test_verify
from core.black_oil import BlackOil
from core.grid import Grid
from core.linear_solver import LinearSolver
from core.parser import BAR, DAY, read_case
from core.pvt import BlackOilPVT
from core.rock_fluid import corey, stone
from core.simulator import simulate
from run_cli import run


def properties(c):
    f = BlackOilPVT(c)
    p = np.array([183., 224.])*BAR
    limit = f.saturated(p)[0]
    free = np.array([True, False])
    u = np.array([.08, 83.])
    # Both representations at the same bubble point.
    a = f.evaluate(p, limit, np.zeros(2, bool))
    b = f.evaluate(p, np.zeros(2), np.ones(2, bool))
    for left, right in zip(a, b):
        np.testing.assert_allclose(left[0], right[0])
    np.testing.assert_allclose(a[1][0], p)
    base = f.evaluate(p, u, free)
    np.testing.assert_allclose(base[0][0], [90.48, 83.])
    np.testing.assert_allclose(base[1][0], [183*BAR, (150+11/0.56)*BAR])
    for k, dp, du in [(0, 20., 0.), (2, 0., .0001)]:
        plus = f.evaluate(p+dp, u+du, free)
        minus = f.evaluate(p-dp, u-du, free)
        for (_, grad), (hi, _), (lo, _) in zip(base, plus, minus):
            fd = (hi-lo)/(2*(dp+du))
            np.testing.assert_allclose(grad[..., k], fd, rtol=1e-6, atol=1e-12)
    w, g = c["COREY"], c["GAS_COREY"]
    sw = np.linspace(.1, .9, 30)
    sg = np.linspace(0, .75, 30)
    np.testing.assert_allclose(stone(sw, sg*0, w, g)[0][:, :2], corey(sw, w)[0], atol=1e-14)
    np.testing.assert_allclose(stone(sw*0+w[0], sg, w, g)[0][:, [0, 2]],
                               corey(sg, (0, w[0]+g[0], g[1], w[3], *g[2:]))[0], atol=1e-14)
    # Outside the Corey intervals and in the Stone oil clipping region.
    sw = np.array([.15, .55, .83, .26])
    sg = np.array([.03, .32, .04, .68])
    kr, dw, dg = stone(sw, sg, w, g)
    assert np.all((kr>=0) & (kr<=1)) and kr[1, 0] == 0
    for ds, dt, grad in [(1e-6, 0, dw), (0, 1e-6, dg)]:
        diff = stone(sw+ds, sg+dt, w, g)[0]-stone(sw-ds, sg-dt, w, g)[0]
        np.testing.assert_allclose(grad, diff/(2*(ds+dt)), atol=1e-8)
    print("PASS PVT derivatives, bubble point continuity and Stone II limits")


def jacobians(c):
    small = dict(c, CART=(3, 3, 2),
                 wells=[("P", "PROD", 0, 0, 0, 1, .1, 155*BAR),
                        ("W", "WINJ", 1, 1, 0, 1, .1, 20/DAY),
                        ("G", "GINJ", 2, 2, 0, 1, .1, 500/DAY)])
    grid = Grid(small)
    model = BlackOil(grid, small)
    old = model.inventory(model.initial)
    idx = np.arange(grid.n)
    for name, free in [("undersaturated", idx<0), ("saturated", idx>=0), ("mixed", idx%2==0)]:
        model.phase_state = free
        x = np.column_stack(((181+.17*(idx%9)+.42*(idx//9))*BAR, .29+.004*idx,
                             np.where(free, .065+.002*idx, 77+.14*idx))).ravel()
        dt = 4*DAY
        jac = model.assemble(x, old, dt)[1].toarray()
        numeric = np.empty_like(jac)
        steps = np.tile([10., 1e-6, 1e-6], grid.n)
        steps[2::3] = np.where(free, 1e-6, 1e-4)
        for k, h in enumerate(steps):
            delta = np.zeros_like(x)
            delta[k] = h
            plus = model.assemble(x+delta, old, dt)[0]
            minus = model.assemble(x-delta, old, dt)[0]
            numeric[:, k] = (plus-minus)/(2*h)
        scale = np.tile([BAR, 1., 1.], grid.n)
        scale[2::3] = np.where(free, 1., 100.)
        weight = model.scaling(x, dt)[:, None]*scale
        err = np.linalg.norm((jac-numeric)*weight)/np.linalg.norm(numeric*weight)
        print(f"{name} scaled Jacobian error {err:.3e}")
        assert err < 1e-5


def balance(d, c):
    # Independent inventory reconstruction from deck tables and saved fields.
    p, rs = d["pressure"]*BAR, d["rs"]
    r, pb, bo, _ = c["PVTO"].T
    pg, bg, _ = c["PVDG"].T
    pref, bw, cw, _ = c["PVTW"]
    bubble = np.interp(rs, r, pb)
    np.testing.assert_allclose(bubble, d["pb"]*BAR)
    limit = np.interp(p, pb, r)
    free = d["phase_state"]
    np.testing.assert_allclose(rs[free], limit[free])
    assert np.all(rs >= 0) and np.all(rs <= limit+1e-7)
    assert np.all(d["sg"][~free] == 0)
    pv = d["por"]*d["size"].prod()
    oil = pv*d["so"]*np.exp(c["COMP_OIL"]*(p-bubble))/np.interp(rs, r, bo)
    water = pv*d["sw"]*np.exp(cw*(p-pref))/bw
    gas = pv*d["sg"]/np.interp(p, pg, bg)+rs*oil
    errors = []
    for stock, rate in [(oil, -d["oil_rate"]), (water, d["injection_rate"]-d["water_rate"]),
                        (gas, d["gas_injection_rate"]-d["gas_rate"])]:
        net = np.cumsum(np.diff(d["times"])*rate[1:].sum(axis=1))
        change = stock[1:].sum(axis=1)-stock[0].sum()
        errors.append(np.max(abs(change-net))/stock[0].sum())
    print("  peak imbalance / initial O W total-G inventory", *(f"{e:.3e}" for e in errors))
    assert max(errors) < 1e-5


def example(name):
    c = read_case(f"cases/black_oil_{name}.dat")
    with TemporaryDirectory() as folder:
        run(c, folder)
        with np.load(Path(folder)/"results.npz") as archive:
            d = dict(archive)
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in "fi")
    assert d["times"][-1] == c["TMAX"]/DAY
    assert (np.diff(d["times"])>0).all() and d["residual"].max() <= 1e-6
    assert min(d[k].min() for k in ("sw", "so", "sg")) >= 0
    np.testing.assert_allclose(d["sw"]+d["so"]+d["sg"], 1.)
    it = d["iterations"][1:]
    print(f"{name} {d['runtime']:.2f}s | {len(it)} steps | {d['rejected']} rejected | "
          f"{d['solves']} solves (mean {it.mean():.2f}, max {max(it)}) | "
          f"{sum(d['switches'])} switches")
    print(" ", *(f"{k} [{d[k][-1].min():.5g}, {d[k][-1].max():.5g}]"
                 for k in ("pressure", "sw", "so", "sg")))
    balance(d, c)
    assert d["switches"].sum() > 0
    np.testing.assert_allclose(d["gor"]*d["oil_rate"], d["gas_rate"], atol=1e-9)
    np.testing.assert_allclose(d["cum_gas"][-1], np.diff(d["times"]) @ d["gas_rate"][1:])
    assert d["pressure"].min()*BAR >= c["PVDG"][0, 0]
    assert d["pressure"].max()*BAR <= c["PVDG"][-1, 0]
    if name == "repressurization":
        assert d["phase_state"][0].all() and not d["phase_state"][-1].any()
        assert d["pressure"][-1].min() > d["pressure"][0].max()
        np.testing.assert_allclose(d["cum_gas_injection"][-1].sum(), 250)
    else:
        assert not d["phase_state"][0].any() and d["sg"].max()>0
        assert d["pressure"][-1].mean() < d["pb"][0].mean() < d["pressure"][0].mean()
        assert d["rs"][-1].mean() < d["rs"][0].mean()
        assert d["free_gas_rate"].max()>0 and np.all(d["gas_rate"]>=d["free_gas_rate"])
        if name == "3d":
            assert d["sw"][-1].max() > .5


def rollback(c):
    class RejectSwitch(LinearSolver):
        failed = False
        restored = False

        def solve(self, J, r, meta):
            dx = super().solve(J, r, meta)
            if not self.failed and meta["phase_state"].any():
                self.failed = True
                return np.full_like(dx, np.nan)
            if meta["retry"] and meta["iteration"] == 1 and not self.restored:
                np.testing.assert_equal(meta["state"], model.initial)
                assert not meta["phase_state"].any()
                self.restored = True
            return dx

    case = dict(c, PINIT=210.01*BAR, DT_INIT=.1*DAY, TMAX=.1*DAY, EXPORT_GNN=True)
    model = BlackOil(Grid(case), case)
    solver = RejectSwitch()
    with TemporaryDirectory() as folder:
        out = simulate(model, case, folder, solver)
        assert solver.restored and out["rejected"] == 1
        samples = list((Path(folder)/"gnn_dataset").glob("*.npz"))
        assert len(samples) == out["solves"]
        worst = 0
        for path in samples:
            with np.load(path) as z:
                J = csr_matrix((z["J_data"], z["J_indices"], z["J_indptr"]), shape=z["J_shape"])
                assert z["n_vars"] == 3 and len(z["component_names"]) == len(z["variable_names"]) == 3
                model.phase_state = z["phase_state"]
                np.testing.assert_allclose(z["row_scaling"], model.scaling(z["state"], z["dt"]))
                ref = model.assemble(z["state"], model.inventory(z["state"]), z["dt"])[1]
                np.testing.assert_allclose(J.toarray(), ref.toarray())
                err = np.linalg.norm(J@z["dx"]+z["r"])/np.linalg.norm(z["r"])
                worst = max(worst, err)
        print(f"Rollback and {len(samples)} systems, worst relative linear residual {worst:.3e}")
        assert worst < 1e-7


if __name__ == "__main__":
    start = perf_counter()
    test_verify.verify()
    deck = read_case("cases/black_oil_depletion.dat")
    properties(deck)
    jacobians(deck)
    rollback(deck)
    for name in ("depletion", "repressurization", "3d"):
        example(name)
    print(f"PASS full suite {perf_counter()-start:.2f}s")
