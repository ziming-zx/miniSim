"""No-crossflow wells. Eliminate common BHP under a surface rate constraint."""

import numpy as np
from scipy.optimize import brentq

from . import core_wells as wells
from .thermo import linearize


class Connection:
    def __init__(self, config, model):
        spec, self.mode, self.limit = config
        w = wells.Well(spec, model.grid, 0.0)
        self.name, self.kind, self.cells, self.wi = w.name, w.kind, w.cells, w.wi
        self.target, self.gdz = w.target, w.gdz
        self.model = model
        self.bhp = 0.0
        if self.kind == "GINJ":
            self.z = model.case["injection"][self.name]
            self.std = model.thermo.split(self.z)[1]
            if self.std <= 0:
                raise ValueError("GINJ requires a surface gas stream")

    def surface_gradient(self, q):
        th = self.model.thermo
        z = q / q.sum()
        s = th.fluid.flash(th.ps, th.ts, z)
        if "liquid" not in s:
            raise ArithmeticError("Oil rate control has no surface oil")
        dz = (np.eye(len(q)) - z[:, None]) / q.sum()
        db, d = linearize(th.fluid, th.ps, th.ts, z, s, np.zeros(len(q)), dz)
        v = s["liquid"]["v_m3_mol"]
        return (1 - s["beta"]) * (v + q.sum() * d["liquid"][1]) - v * q.sum() * db

    def calculate(self, a, res):
        idx = self.cells
        w = self.wi
        m = self.model
        th = m.thermo
        nv = m.n_vars
        size = len(idx) * nv
        jac = np.zeros((size, size))
        q = np.zeros((len(idx), nv))
        p = a.pressure[idx, 0]
        self.bhp = np.average(p, weights=w)
        if not getattr(self, "shut", False):
            mode, target = getattr(self, "control", None) or (self.mode, self.target)
            prod = self.kind == "PROD"
            sign = 1 if prod else -1
            # Hydrostatic approximation using local oil density for producers.
            k = 0 if prod else 1 if self.kind == "WINJ" else 2
            pc = p - self.gdz * a.rho[idx, k]
            dpc = a.dpress[idx, 0] - self.gdz[:, None] * a.drho[idx, k]
            if prod:
                coef = w[:, None] * a.flow[idx].sum(axis=1)
                dc = w[:, None, None] * a.dflow[idx].sum(axis=1)
            else:
                # Total reservoir mobility times injected molar concentration.
                ci = np.zeros_like(q)
                dci = np.zeros((len(idx), nv, nv))
                if self.kind == "WINJ":
                    ci[:, 0] = a.rho[idx, 1] / m.water_mw
                    dci[:, 0] = a.drho[idx, 1] / m.water_mw
                else:
                    for row, pr in enumerate(p):
                        v, dv = th.cell(pr, tuple(self.z))[:2]
                        ci[row, 1:] = self.z / v.sum()
                        dci[row, 1:, 0] = -self.z * dv[:, 0].sum() / v.sum() ** 2
                mob = w * a.mob[idx].sum(axis=1)
                dm = w[:, None] * a.dmob[idx].sum(axis=1)
                coef = ci * mob[:, None]
                dc = ci[:, :, None] * dm[:, None, :] + mob[:, None, None] * dci

            def rates(bhp):
                return coef * (sign * np.maximum(sign * (pc - bhp), 0))[:, None]

            def constraint(bhp):
                total = rates(bhp).sum(axis=0)
                if prod:
                    return th.split(total[1:])[0] - target
                return (
                    -total[0] / m.water_moles
                    if self.kind == "WINJ"
                    else -total[1:].sum() * self.std
                ) - target

            active = False
            if mode == "BHP":
                self.bhp = target
            else:
                limit = self.limit
                if not np.isfinite(limit):
                    limit = max(pc) + 1e6
                    while constraint(limit) < 0 and limit < 1e10:
                        limit *= 2
                    if constraint(limit) < 0:
                        raise ArithmeticError("Cannot satisfy injection rate")
                if constraint(limit) <= 0:
                    self.bhp = limit
                else:
                    shut = max(pc) if prod else min(pc)
                    self.bhp = brentq(constraint, *sorted((limit, shut)), xtol=1e-7)
                    active = True
            q = rates(self.bhp)
            live = sign * (pc - self.bhp) > 0
            blocks = live[:, None, None] * (
                dc * (pc - self.bhp)[:, None, None] + coef[:, :, None] * dpc[:, None, :]
            )
            for i, block in enumerate(blocks):
                s = slice(i * nv, (i + 1) * nv)
                jac[s, s] = block
            if active:
                grad = np.zeros(nv)
                if prod:
                    grad[1:] = self.surface_gradient(q[:, 1:].sum(axis=0))
                elif self.kind == "WINJ":
                    grad[0] = 1.0
                else:
                    grad[1:] = 1.0
                sensitivity = coef * live[:, None]
                dbhp = (grad @ blocks).ravel() / (sensitivity @ grad).sum()
                jac -= np.outer(sensitivity.ravel(), dbhp)
            np.add.at(res, idx, q)
        total = q.sum(axis=0)
        if self.kind == "PROD":
            oil, gas = th.split(total[1:])
        else:
            oil = 0.0
            gas = total[1:].sum() * getattr(self, "std", 0.0)
        return np.r_[oil, total[0] / m.water_moles, gas, self.bhp, total], jac
