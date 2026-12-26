"""PVTStudio adapter. Cache only exact pressure and composition matches."""

import os
from functools import lru_cache
from time import perf_counter

import numpy as np

if "." in __package__:
    from ..pvtstudio import batch
    from ..pvtstudio.linearize import linearize
else:
    from pvtstudio import batch
    from pvtstudio.linearize import linearize


class Thermo:
    def __init__(self, c):
        self.fluid = c["fluid"]
        self.t = c["TEMPERATURE"]
        self.phase_id = c.get("PHASEID", "LEGACY")
        if self.phase_id not in ("LEGACY", "TCMIX"):
            raise ValueError("Unsupported single-phase identification")
        self.li = self.fluid.vc * (self.t - self.fluid.tc)
        self.ps, self.ts = c["STP"], c["STT"]
        self.n = len(self.fluid.mw)
        self.ref = int(np.argmax(c["ZINIT"]))
        self.ind = np.delete(np.arange(self.n), self.ref)
        self.dp = np.eye(self.n + 1)[0]
        self.dz = np.zeros((self.n, self.n + 1))
        self.dz[self.ind, 2:] = np.eye(self.n - 1)
        self.dz[self.ref, 2:] = -1.0
        self.cell = lru_cache(1024)(self._cell)
        self.surface = lru_cache(512)(self._surface)

        self.grid_seconds = 0.0
        self.batch = None
        if batch.lib and 2 <= self.n <= 40 and os.getenv("MINISIM_PY_FLASH") != "1":
            self.batch = batch.BatchFlash(self.fluid, self.t, self.ref)
            self.tank = batch.BatchFlash(self.fluid, self.ts, self.ref)

    def evaluate(self, p, z):
        start = perf_counter()
        result = self._evaluate(p, z)
        # Reservoir-only identity, before SCAL and upstream flow. Move the entire
        # phase tangent with the phase. Tank calculations remain independent.
        if self.phase_id == "TCMIX":
            vol = result[0]
            gas = np.einsum("ij,j->i", z, self.li) >= 0
            flip = ((vol[:, 0] == 0) & ~gas) | ((vol[:, 1] == 0) & gas)
            # TCMIX applies to a single phase only. A split is ordered by
            # mass density, which can differ from the molecular-weight order.
            both = (vol[:, 0] > 0) & (vol[:, 1] > 0)
            rho = result[6]
            flip |= both & (rho[:, 0] < rho[:, 1])
            if flip.any():
                for a in result:
                    a[flip] = a[flip, ::-1]
        self.grid_seconds += perf_counter() - start
        return result

    def _evaluate(self, p, z):
        if self.batch:
            return self.batch(p, z, self.cell)
        return [
            np.stack(a) for a in zip(*(self.cell(pr, tuple(x)) for pr, x in zip(p, z)))
        ]

    def composition(self, u):
        z = np.empty((*u.shape[:-1], self.n))
        z[..., self.ind] = u[..., 2:]
        z[..., self.ref] = 1 - u[..., 2:].sum(axis=-1)
        return z

    def _cell(self, p, composition):
        z = np.asarray(composition)
        state = self.fluid.flash(p, self.t, z, split_tol=2e-13)
        db, der = linearize(self.fluid, p, self.t, z, state, self.dp, self.dz)
        vol = np.zeros(2)
        dvol = np.zeros((2, self.n + 1))
        concentration = np.zeros((2, self.n))
        dc = np.zeros((2, self.n, self.n + 1))
        mu = np.ones(2)
        dm = np.zeros_like(dvol)
        for i, key in enumerate(("liquid", "vapor")):
            if key not in state:
                continue
            v = state[key]["v_m3_mol"]
            x = np.array(state[key]["mole_fractions"])
            dx, dv, dm[i] = der[key]
            mu[i] = state[key]["mu_Pa_s"]
            concentration[i] = x / v
            dc[i] = (dx - concentration[i, :, None] * dv) / v
            fraction = state["beta"] if i else 1 - state["beta"]
            vol[i] = v * fraction
            dvol[i] = dv * fraction + v * (db if i else -db)
        # Immobile missing phase has no flux. Use present density in gravity
        # interpolation until the absent phase appears.
        rho = concentration @ self.fluid.mw
        dr = np.einsum("ijk,j->ik", dc, self.fluid.mw)
        for k in range(2):
            if not vol[k]:
                rho[k], dr[k] = rho[1 - k], dr[1 - k]
        return vol, dvol, concentration, dc, mu, dm, rho, dr

    def _surface(self, composition):
        if self.batch:

            def reference(p, z):
                return (self._surface_reference(z), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            return self.tank([self.ps], [composition], reference)[0][0]
        return self._surface_reference(composition)

    def _surface_reference(self, composition):
        state = self.fluid.flash(self.ps, self.ts, composition, split_tol=2e-13)
        return np.array(
            [
                (1 - state["beta"]) * state.get("liquid", {}).get("v_m3_mol", 0.0),
                state["beta"] * state.get("vapor", {}).get("v_m3_mol", 0.0),
            ]
        )

    def split(self, moles):
        total = moles.sum()
        if total <= 0:
            return np.zeros(2)
        return total * self.surface(tuple(moles / total))
