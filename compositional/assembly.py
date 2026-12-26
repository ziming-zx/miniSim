"""Cell accumulation and conservative upstream TPFA in mole units."""

from types import SimpleNamespace

import numpy as np

from . import core_wells as wells
from . import rock_fluid, scal


def properties(model, state):
    u = state.reshape(-1, model.n_vars)
    p, sw = u[:, :2].T
    th = model.thermo
    z = th.composition(u)
    dp = th.dp
    dsw = np.eye(model.n_vars)[1]
    vol, dvol, conc, dc, mu, dm, rho, dr = th.evaluate(p, z)
    v = vol.sum(axis=1)
    dv = dvol.sum(axis=1)
    nh = (1 - sw) / v
    dnh = -(dsw + nh[:, None] * dv) / v[:, None]
    sg = nh * vol[:, 1]
    dsg = nh[:, None] * dvol[:, 1] + vol[:, 1, None] * dnh
    sat = np.column_stack((1 - sw - sg, sw, sg))
    c = model.case
    if model.regions is None:
        kr, kw, kg = (
            rock_fluid.tabulated(sw, sg, c, endpoint_width=0.05)
            if "SWT" in c
            else rock_fluid.stone(sw, sg, c["COREY"], c["GAS_COREY"])
        )
        dk = kg[:, :, None] * dsg[:, None, :]
        dk[:, :, 1] += kw
        pressure = np.broadcast_to(p[:, None], kr.shape)
        dpress = np.broadcast_to(dp, dk.shape)
    else:
        ds = np.stack((-dsg - dsw, np.broadcast_to(dsw, dsg.shape), dsg), axis=1)
        dk, kr, pressure, dpress = scal.regional_flow(
            model.ids, model.regions, p, sat, ds, False
        )
        dpress += dp
    pref, bw, cw, muw = c["PVTW"]
    nw = model.water_moles * (1 + cw * (pressure[:, 1] - pref)) / bw
    dnw = model.water_moles * cw / bw * dpress[:, 1]
    density = np.column_stack((rho[:, 0], nw * model.water_mw, rho[:, 1]))
    ddensity = np.stack([dr[:, 0], dnw * model.water_mw, dr[:, 1]], axis=1)
    viscosity = np.column_stack((mu[:, 0], np.full(len(p), muw), mu[:, 1]))
    mob = kr / viscosity
    # dk is local scratch. The water viscosity has zero derivatives.
    dmob = dk
    for ph, k in ((0, 0), (2, 1)):
        dmob[:, ph] -= mob[:, ph, None] * dm[:, k]
    dmob /= viscosity[:, :, None]
    # The first component is water. Oil and gas transport all EOS components.
    pv = model.grid.pv * (1 + c["CPOR"] * (p - c["PRPOR"]))
    dpv = (model.grid.pv * c["CPOR"])[:, None] * dp
    if pv.min() <= 0 or nw.min() <= 0:
        raise ArithmeticError("Nonpositive pore volume or water density")
    stock = np.empty_like(u)
    stock[:, 0] = sw * nw
    np.multiply(nh[:, None], z, out=stock[:, 1:])
    if getattr(model.layout, "native", False) and 3 * len(p) * model.n_vars**2 < 2**31:
        flow, dflow, jac = model.layout.component_terms(
            nw, dnw, nh, dnh, sw, z, th.dz, conc, dc, mob, dmob, pv, dpv
        )
    else:
        flow = np.zeros((len(u), 3, model.n_vars))
        dflow = np.zeros((*flow.shape, model.n_vars))
        flow[:, 1, 0] = mob[:, 1] * nw
        dflow[:, 1, 0] = dmob[:, 1] * nw[:, None] + mob[:, 1, None] * dnw
        for a, k in ((0, 0), (2, 1)):
            flow[:, a, 1:] = mob[:, a, None] * conc[:, k]
            dflow[:, a, 1:] = (
                dmob[:, a, None, :] * conc[:, k, :, None]
                + mob[:, a, None, None] * dc[:, k]
            )
        dst = np.empty((len(u), model.n_vars, model.n_vars))
        dst[:, 0] = nw[:, None] * dsw + sw[:, None] * dnw
        dst[:, 1:] = z[:, :, None] * dnh[:, None, :] + nh[:, None, None] * th.dz
        jac = dst * pv[:, None, None] + stock[:, :, None] * dpv[:, None, :]
    stock *= pv[:, None]
    return SimpleNamespace(
        stock=stock,
        jac=jac,
        pressure=pressure,
        dpress=dpress,
        flow=flow,
        dflow=dflow,
        rho=density,
        drho=ddensity,
        mob=mob,
        dmob=dmob,
        sat=sat,
        z=z,
        flags=np.where(vol[:, 0] == 0, 2, np.where(vol[:, 1] == 0, 0, 1)),
    )


def gravity_terms(a, history):
    """Phase density availability, density and its tangent for gravity alone.

    A missing phase cannot be upstream. For a receiving half-cell retain its
    last accepted in-situ density, with zero derivative. A never-seen phase
    uses the density at the other end. Do not change well or inventory data.
    """
    restore = (a.sat <= 1e-12) & (history > 0.0)
    if not restore.any():
        return a.sat, a.rho, a.drho
    available = np.where(restore, 1.0, a.sat)
    density = np.where(restore, history, a.rho)
    derivative = a.drho.copy()
    derivative[restore] = 0.0
    return available, density, derivative


def water_reversal(grid, start, end, dt):
    """Largest two-sided change in water transport due to upstream choice.

    Approximate water potential difference as linear in time. On either
    side of a zero the potential integral is a triangle. Multiply the
    smaller integral by the mean face mobility contrast and T to estimate
    the contested water volume. This screen never modifies a Darcy flux.
    """
    i, j = grid.edge_index
    head = wells.G * grid.dz
    weight = grid.thickness[i] / (grid.thickness[i] + grid.thickness[j])

    def potential(state):
        p = getattr(state, "flux_pressure", state.pressure)[:, 1]
        rho = state.rho[:, 1]
        return p[i] - p[j] - head * (weight * rho[i] + (1 - weight) * rho[j])

    p0, p1 = potential(start), potential(end)
    edge = np.flatnonzero((p0 < 0) != (p1 < 0))
    if not edge.size:
        return 0.0, None
    left, right = i[edge], j[edge]
    a, b = abs(p0[edge]), abs(p1[edge])
    area = 0.5 * dt * np.minimum(a, b) ** 2 / (a + b)
    contrast = 0.5 * (
        abs(start.mob[left, 1] - start.mob[right, 1])
        + abs(end.mob[left, 1] - end.mob[right, 1])
    )
    volume = area * grid.transmissibility[edge] * contrast
    fraction = volume / np.minimum(grid.pv[left], grid.pv[right])
    k = fraction.argmax()
    return float(fraction[k]), (int(left[k]), int(right[k]))


def faces(grid, a, res):
    i, j = grid.edge_index
    available, rho, dr = getattr(a, "gravity", (a.sat, a.rho, a.drho))
    head = wells.G * grid.dz[:, None]
    h = grid.thickness
    geometric = (h[i] / (h[i] + h[j]))[:, None]
    present = available > 1.0e-12
    left = np.where(present[i] == present[j], geometric, present[i].astype(float))
    density = left * rho[i] + (1 - left) * rho[j]
    p = getattr(a, "flux_pressure", a.pressure)
    delta = p[i] - p[j] - head * density
    positive = delta >= 0
    up = np.where(positive, i[:, None], j[:, None])
    phase = np.arange(3)
    trans = grid.transmissibility[:, None, None]
    coef = a.flow[up, phase]
    flux = (coef * delta[:, :, None]).sum(axis=1) * trans[:, :, 0]
    np.add.at(res, i, flux)
    np.add.at(res, j, -flux)

    def block(ids, mask, sign):
        weight = left if sign > 0 else 1 - left
        drho = weight[:, :, None] * dr[ids]
        dp = sign * a.dpress[ids] - head[:, :, None] * drho
        return trans * (
            np.einsum("epc,epv->ecv", coef, dp)
            + np.einsum("ep,epcv->ecv", delta * mask, a.dflow[ids])
        )

    return block(i, positive, 1), block(j, ~positive, -1)
