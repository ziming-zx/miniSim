"""Fixed-temperature flash sensitivities on the converged phase branch."""

import numpy as np


def linearize(fluid, p, temperature, z, state, dp, dz):
    """Return d(beta), and (d composition, d molar volume, d viscosity) by phase.

    Columns of dz are mole fraction perturbations with zero column sum.
    The implicit variables are log(K) and vapor fraction. No perturbed flash
    or subtraction of nearly equal fugacities is needed.
    """
    eos = fluid._eos(temperature)
    h = 1.0e-24
    n = len(z)

    def partial(key):
        branch = state[key]
        x = np.asarray(branch["mole_fractions"])
        directions = np.eye(n + 1)
        pressure = p + 1j * h * directions[0]
        comp = x[:, None] + 1j * h * directions[1:]
        phi, Z = eos(pressure, comp, root_hint=branch["Z_eos"])
        props = fluid._props(pressure, temperature, comp.T, Z)
        return np.vstack([phi, props["v_m3_mol"], props["mu_Pa_s"]]).imag / h

    def values(jac, dx):
        dv, dm = jac[-2:] @ np.vstack([dp, dx])
        return dx, dv, dm

    if state["phase"] != "two":
        key = state["phase"]
        return np.zeros_like(dp), {key: values(partial(key), dz)}
    b = state["beta"]
    x, y = (np.asarray(state[k]["mole_fractions"]) for k in ("liquid", "vapor"))
    liquid, vapor = partial("liquid"), partial("vapor")
    # Fugacity K also defines the limiting partition for absent components.
    K = np.exp(eos(p, x)[0] - eos(p, y)[0])
    den = 1 + b * (K - 1)

    def variation(dlog, db, dp, dz):
        dx = (dz - x[:, None] * (b * K[:, None] * dlog + (K - 1)[:, None] * db)) / den[
            :, None
        ]
        dy = K[:, None] * dx + y[:, None] * dlog
        eq = dlog - liquid[:n] @ np.vstack([dp, dx]) + vapor[:n] @ np.vstack([dp, dy])
        return np.vstack([eq, (dy - dx).sum(axis=0)]), dx, dy

    eye = np.eye(n + 1)
    a = variation(eye[:-1], eye[-1], np.zeros(n + 1), np.zeros((n, n + 1)))[0]
    rhs = variation(np.zeros_like(dz), np.zeros_like(dp), dp, dz)[0]
    sol = np.linalg.solve(a, -rhs)
    _, dx, dy = variation(sol[:-1], sol[-1], dp, dz)
    return sol[-1], dict(liquid=values(liquid, dx), vapor=values(vapor, dy))
