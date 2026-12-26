"""Two-phase cubic EOS. Pressure in Pa, temperature in K, amounts in mol."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

R = 8.31446261815324


def normalize(z):
    z = np.asarray(z, float)
    if z.ndim != 1 or not np.isfinite(z).all() or z.min() < 0 or z.sum() <= 0:
        raise ValueError("Invalid molar composition")
    return z / z.sum()


class Fluid:
    def __init__(self, data):
        self.data = data
        self.model = data["model"]
        self.viscor = data.get("viscor", "LBC")
        if self.viscor not in ("HZYT", "LBC"):
            raise ValueError("Expected HZYT or LBC viscosity")
        if data["schema"] != "minisim.fluid.v1" or self.model not in (
            "PR78",
            "PR76",
            "SRK",
        ):
            raise ValueError("Unsupported fluid schema or model")
        n = len(data["names"])
        if len(set(data["names"])) != n or not n:
            raise ValueError("Expected unique component names")

        def array(key, positive=True):
            a = np.asarray(data[key], float)
            if (
                a.shape != (n,)
                or not np.isfinite(a).all()
                or (positive and min(a) <= 0)
            ):
                raise ValueError("Invalid " + key)
            return a

        self.tc, self.pc, self.mw, self.vc = map(
            array, ("tc_K", "pc_Pa", "mw_kg_mol", "vc_m3_mol")
        )
        self.visvc = array("visvc_m3_mol") if "visvc_m3_mol" in data else self.vc
        w = array("omega", False)
        self.kij = np.asarray(data["kij"], float)
        if (
            self.kij.shape != (n, n)
            or not np.isfinite(self.kij).all()
            or not np.allclose(self.kij, self.kij.T)
            or self.kij.diagonal().any()
        ):
            raise ValueError("Invalid binary interactions")
        self.feeds = [normalize(z) for z in data["feeds"]]
        if not self.feeds or any(len(z) != n for z in self.feeds):
            raise ValueError("Invalid feed size")
        self.b = array("omega_b") * R * self.tc / self.pc
        self.c = self.b * array("shift", False)
        self.a = array("omega_a") * (R * self.tc) ** 2 / self.pc
        self.omega = w
        if self.model == "SRK":
            self.d = 1.0, 0.0
            self.k = 0.48 + 1.574 * w - 0.176 * w * w
        else:
            self.d = 1 + np.sqrt(2), 1 - np.sqrt(2)
            self.k = 0.37464 + 1.54226 * w - 0.26992 * w * w
            if self.model == "PR78":
                self.k = np.where(
                    w > 0.49,
                    0.379642 + 1.48503 * w - 0.164423 * w * w + 0.016666 * w**3,
                    self.k,
                )

    def export(self, path):
        data = dict(self.data, feeds=[z.tolist() for z in self.feeds])
        Path(path).write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf8"
        )

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def _eos(self, T):
        if not np.isfinite(T) or T <= 0:
            raise ValueError("Expected positive temperature")
        ai = np.sqrt(self.a) * (1 + self.k * (1 - np.sqrt(T / self.tc))) / (R * T)
        aij = np.outer(ai, ai) * (1 - self.kij)
        bi = self.b / (R * T)
        d, e = self.d

        def phase(P, x, branch=None, *, root_hint=None):
            ax = P * (aij @ x)
            tangent = root_hint is not None
            A, B = (
                ((x * ax).sum(axis=0), P * (bi @ x))
                if tangent
                else (x @ ax, P * (x @ bi))
            )
            coefficients = [
                1,
                (d + e - 1) * B - 1,
                A + d * e * B * B - (d + e) * B * (1 + B),
                -A * B - d * e * B * B * (1 + B),
            ]

            def calc(Z):
                r = (bi[:, None] if tangent else bi) * (P / B)
                phi = (
                    r * (Z - 1)
                    - np.log(Z - B)
                    - (2 * ax - A * r)
                    * np.log1p((d - e) * B / (Z + e * B))
                    / ((d - e) * B)
                )
                return phi, Z

            if tangent:
                # One Newton correction at a known root gives the implicit
                # cubic derivative for every complex-step direction.
                z = root_hint
                _, c2, c1, c0 = coefficients
                return calc(
                    z - (((z + c2) * z + c1) * z + c0) / ((3 * z + 2 * c2) * z + c1)
                )
            roots = np.roots(coefficients)
            zs = sorted(z.real for z in roots if abs(z.imag) < 1e-9 and z.real > B)
            if not zs:
                raise ArithmeticError("No physical Z root")
            if len(zs) == 1 or branch == "liquid":
                return calc(zs[0])
            if branch == "vapor":
                return calc(zs[-1])
            return min((calc(zs[0]), calc(zs[-1])), key=lambda a: x @ a[0])

        return phase

    def _wilson(self, P, T):
        return np.log(self.pc / P) + 5.373 * (1 + self.omega) * (1 - self.tc / T)

    def dilute_viscosities(self, T):
        """Pure-component dilute viscosities (cP). Both rules use Pc in atm."""
        m = self.mw * 1000
        tr = T / self.tc
        xi = self.tc ** (1 / 6) / (np.sqrt(m) * (self.pc / 101325) ** (2 / 3))
        if self.viscor == "HZYT":
            # Yoon-Thodos, followed by Herning-Zipperer mixing in _props.
            return (
                (
                    4.61 * tr**0.618
                    - 2.04 * np.exp(-0.449 * tr)
                    + 1.94 * np.exp(-4.058 * tr)
                    + 0.1
                )
                * 1e-4
                / xi
            )
        return (
            np.where(
                tr <= 1.5,
                34e-5 * tr**0.94,
                17.78e-5 * np.maximum(4.58 * tr - 1.67, 0) ** 0.625,
            )
            / xi
        )

    def _props(self, P, T, x, Z):
        v = Z * R * T / P - x @ self.c
        if np.any(v.real <= 0):
            raise ArithmeticError("Nonpositive translated volume")
        m = self.mw * 1000
        low = self.dilute_viscosities(T)
        dilute = (x * np.sqrt(m)) @ low / (x @ np.sqrt(m))
        mix = (x @ self.tc) ** (1 / 6) / (
            np.sqrt(x @ m) * (x @ self.pc / 101325) ** (2 / 3)
        )
        r = x @ self.visvc / v
        poly = 0.1023 + r * (
            0.023364 + r * (0.058533 + r * (-0.040758 + 0.0093324 * r))
        )
        mu = dilute + (poly**4 - 1e-4) / mix
        return dict(
            mole_fractions=x.tolist(),
            Z=v * P / (R * T),
            Z_eos=Z,
            v_m3_mol=v,
            rho_kg_m3=x @ self.mw / v,
            mu_Pa_s=mu * 1e-3,
        )

    def _trials(self, phase, P, T, z):
        f = phase(P, z)[0]
        u = self._wilson(P, T)
        for seed in (u, -u):

            def residual(h):
                if not np.all(np.isfinite(h)):
                    raise ArithmeticError("Nonfinite stability trial")
                weights = z * np.exp(np.clip(h, -80, 80))
                return f - phase(P, weights / weights.sum())[0] - h

            h = seed.copy()
            for _ in range(25):
                delta = residual(h)
                if np.max(abs(delta)) < 1e-10:
                    break
                h += delta
            if np.max(abs(residual(h))) > 1e-9:
                # Near the spinodal a finite-difference root can collapse
                # onto the feed instead of the other stationary phase. Take
                # Newton steps from each substitution branch with the
                # implicit cubic derivative and normalized composition.
                a = h.copy()
                for _ in range(32):
                    w = z * np.exp(np.clip(a, -80, 80))
                    w /= w.sum()
                    phi, Z = phase(P, w)
                    r = f - phi - a
                    if max(abs(r)) < 5e-14:
                        h = a
                        break
                    tangent = (
                        phase(P, w[:, None] + 1.0e-24j * np.eye(len(w)), root_hint=Z)[
                            0
                        ].imag
                        / 1.0e-24
                    )
                    jac = np.eye(len(w)) + tangent @ (np.diag(w) - np.outer(w, w))
                    try:
                        delta = np.linalg.solve(jac, r)
                    except np.linalg.LinAlgError:
                        break
                    if not np.all(np.isfinite(delta)) or max(abs(delta)) > 2:
                        break
                    a += delta
            if np.max(abs(residual(h))) > 1e-9:
                # A failed hybrid iteration can propose NaN even when its
                # last substitution iterate is valid. Resume from that iterate.
                try:
                    candidate = root(residual, h, tol=1e-11).x
                    converged = np.max(abs(residual(candidate))) < 1e-9
                except (ArithmeticError, np.linalg.LinAlgError):
                    converged = False
                if converged:
                    h = candidate
                else:
                    for _ in range(250):
                        delta = residual(h)
                        h += delta
                        if max(abs(delta)) < 1e-11:
                            break
            if np.max(abs(residual(h))) < 1e-9:
                weights = z * np.exp(np.clip(h, -80, 80))
                # Evaluate the full tangent-plane distance. -log(sum)
                # alone still contains a first-order stationarity error.
                score = -np.log(weights.sum()) - (weights @ residual(h)) / weights.sum()
                # A fixed double-precision noise floor can delete a finite
                # phase when the critical tie line is short. Only re-evaluate
                # ambiguous, distinct trials, excluding the trivial feed root.
                if abs(score) <= 2e-13 and 1e-5 < np.max(abs(h)) < 0.5:
                    from .critical import tangent_distance

                    score = tangent_distance(
                        self,
                        P,
                        T,
                        z,
                        h,
                        phase(P, z)[1],
                        phase(P, weights / weights.sum())[1],
                    )
                    if abs(score) < 1e-22:
                        score = 0.0
                elif abs(score) <= 1e-13:
                    score = 0.0
                yield score, h

    def stability(self, P, T, z):
        """Michelsen TPD trials from Wilson vapor and liquid seeds."""
        if not np.isfinite(P) or P <= 0:
            raise ValueError("Expected positive pressure")
        trials = list(self._trials(self._eos(T), P, T, normalize(z)))
        if not trials:
            raise ArithmeticError("Stability failed")
        return min([0.0] + [t[0] for t in trials])

    def flash(self, P, T, z, single=None, *, split_tol=1e-10):
        """TPD flash. split_tol controls the target log-fugacity residual for two phases."""
        if not 0 < split_tol <= 1e-8:
            raise ValueError("Invalid phase split tolerance")
        if single not in (None, "liquid", "vapor"):
            raise ValueError("Invalid single phase hint")
        if not np.isfinite(P) or P <= 0:
            raise ValueError("Expected positive pressure")
        z = normalize(z)
        phase = self._eos(T)

        def split(u):
            if not np.all(np.isfinite(u)):
                raise ArithmeticError("Nonfinite phase split trial")
            k = np.exp(np.clip(u, -80, 80))

            def rr(b):
                return z @ ((k - 1) / ((1 - b) + b * k))

            b = (
                0.0
                if rr(0) <= 0
                else 1.0
                if rr(1) >= 0
                else brentq(rr, 0, 1, xtol=1e-14)
            )
            x = z / ((1 - b) + b * k)
            y = x * k
            x, y = x / x.sum(), y / y.sum()
            oil, v = phase(P, x), phase(P, y)
            return oil[0] - v[0] - u, b, x, y, oil[1], v[1]

        trials = list(self._trials(phase, P, T, z))
        if not trials:
            raise ArithmeticError("No converged stability trial")
        tpd = min(0.0, min(t[0] for t in trials))
        if tpd >= 0:
            _, Z = phase(P, z)
            if single is None:
                single = (
                    "liquid"
                    if Z * R * T / P < z @ self.vc and T <= z @ self.tc
                    else "vapor"
                )
            return dict(
                phase=single,
                beta=float(single == "vapor"),
                tpd=tpd,
                **{single: self._props(P, T, z, Z)},
            )
        seeds = [self._wilson(P, T)]
        for score, h in sorted(trials, key=lambda trial: trial[0]):
            if score < 0:
                seeds.append(
                    h if normalize(z * np.exp(h)) @ self.mw < z @ self.mw else -h
                )
        # Near criticality both stationary trial compositions can be unstable.
        # Use their ratio as a final seed spanning the tie line. Either
        # trial against the feed alone may collapse onto the trivial K=1 root.
        if len(trials) == 2 and all(score < 0 for score, _ in trials):
            seeds.append(trials[0][1] - trials[1][1])
        # A trial endpoint can lie just outside the basin of the
        # nontrivial root. Perturb only short tie lines, as a last resort.
        incipient = min(trials, key=lambda trial: trial[0])[1]
        if np.max(abs(incipient)) < 1:
            seeds.extend(scale * incipient for scale in (0.95, 1.05, 0.9, 1.1))

        def candidates():
            from .critical import refine

            # A shallow TPD well can be lost by clipping beta to its
            # endpoints during a nested RR solve. Start the coupled system
            # from the incipient branch and its partner if both are unstable.
            if np.max(abs(incipient)) < 0.25:
                Z = phase(P, z)[1]
                partner = max(trials, key=lambda trial: trial[0])
                pair = incipient - partner[1] if partner[0] < 0 else incipient
                for initial, beta in ((pair, 0.25), (1.5 * incipient, 0.3)):
                    try:
                        yield refine(self, P, T, z, phase, initial, beta, Z, Z)
                    except (ArithmeticError, np.linalg.LinAlgError):
                        continue
            for u in seeds:
                for _ in range(12):
                    d, *_ = split(u)
                    if np.max(abs(d)) < split_tol:
                        break
                    u += d
                if np.max(abs(split(u)[0])) > split_tol:
                    try:
                        u = root(lambda h: split(h)[0], u, tol=split_tol).x
                    except (ArithmeticError, np.linalg.LinAlgError):
                        continue
                    if not np.all(np.isfinite(u)):
                        continue
                d, b, x, y, L, V = split(u)
                # At a short tie line a small fugacity residual can still mean
                # a large beta error. Do not accept a stalled root at 1e-8.
                if (
                    0 < b < 1
                    and np.max(abs(d)) < max(1e-12, split_tol)
                    and np.max(abs(x - y)) > 1e-8
                ):
                    # For short tie lines a double-precision residual near zero
                    # may still cause significant noise in phase volume and flux.
                    if np.max(abs(u)) < 0.5:
                        try:
                            d, b, x, y, L, V, u = refine(
                                self, P, T, z, phase, u, b, L, V
                            )
                        except (ArithmeticError, np.linalg.LinAlgError):
                            continue
                    yield d, b, x, y, L, V, u

        for d, b, x, y, L, V, u in candidates():
            # Report the residual of the returned double-precision phases,
            # not the much smaller internal residual before rounding.
            if np.max(abs(u)) < 0.5:
                lf, L = phase(P, x)
                vf, V = phase(P, y)
                d = lf - vf - u
                if (
                    max(abs(d)) > max(1.0e-12, split_tol)
                    or max(abs((1 - b) * x + b * y - z)) > 1.0e-12
                ):
                    continue
            # Fugacity equality alone also admits metastable splits.
            # Recheck each converged feed trial against this common
            # tangent plane. x/z = 1/(1-beta+beta*K), even at trace z.
            relative = (
                phase(P, z)[0]
                - phase(P, x)[0]
                + np.log1p(b * np.expm1(np.clip(u, -80, 80)))
            )
            if any(
                score + normalize(z * np.exp(np.clip(h, -80, 80))) @ relative < -1e-9
                for score, h in trials
            ):
                continue
            if x @ self.mw < y @ self.mw:
                b, x, y, L, V = 1 - b, y, x, V, L
            return dict(
                phase="two",
                beta=b,
                tpd=tpd,
                liquid=self._props(P, T, x, L),
                vapor=self._props(P, T, y, V),
                residual=max(abs(d)),
            )
        raise ArithmeticError(f"Flash failed at {P:g} Pa, {T:g} K")

    def saturation(self, T, z, guess, kind=None):
        """Solve equality of fugacities and incipient mole sum in log space."""
        phase = self._eos(T)
        z = normalize(z)
        if not 0 < guess < 1e10 or kind not in (None, "dew", "bubble"):
            raise ValueError("Invalid saturation request")

        def residual(u):
            p = np.exp(np.clip(u[-1], 4, 24))
            w = z * np.exp(np.clip(u[:-1], -80, 80))
            return np.r_[
                phase(p, z)[0] - phase(p, w / w.sum())[0] - u[:-1], np.log(w.sum())
            ]

        fallback = []
        for ratio in (1.0, 0.8, 0.45, 0.2, 0.05):
            p = guess * ratio
            seeds = [
                h for _, h in self._trials(phase, p, T, z) if np.max(abs(h)) > 1e-4
            ]
            a = self._wilson(p, T)
            for h in seeds + [a, -a]:
                u = root(residual, np.r_[h, np.log(p)], tol=1e-10).x
                if not 4 < u[-1] < 24 or max(abs(residual(u))) > 1e-8:
                    continue
                w = normalize(z * np.exp(u[:-1]))
                if max(abs(w - z)) < 1e-6:
                    continue
                ps = np.exp(u[-1])
                Z = phase(ps, z)[1]
                k = "dew" if w @ self.mw > z @ self.mw else "bubble"
                # A dense branch destabilizing upon compression can be liquid-liquid.
                if (
                    T < z @ self.tc
                    and Z * R * T / ps < z @ self.vc
                    and phase(ps, w)[1] * R * T / ps < w @ self.vc
                    and self.stability(ps * 1.005, T, z) < -1e-8
                ):
                    k = "dense_split"
                if kind and k != kind:
                    continue
                if self.stability(ps, T, z) < -1e-7:
                    continue
                result = dict(
                    P_Pa=ps, kind=k, incipient=w.tolist(), feed=self._props(ps, T, z, Z)
                )
                distance = abs(np.log(ps / guess))
                if distance < np.log(3):
                    return result
                fallback.append((distance, result))
        if fallback:
            return min(fallback, key=lambda a: a[0])[1]
        raise ArithmeticError(f"No nontrivial saturation root at {T:g} K")

    def envelope(self, temperatures, z, guess, kind=None):
        rows = []
        for T in temperatures:
            try:
                result = self.saturation(T, z, guess, kind)
                rows.append(dict(T_K=T, **result))
                guess = result["P_Pa"]
            except ArithmeticError as exc:
                rows.append(dict(T_K=T, error=str(exc)))
        return rows

    def derivatives(self, P, T, z, step=1e-5):
        """Finite differences on one phase branch. Mole perturbations are renormalized."""
        z = normalize(z)
        if not 0 < step < 0.01:
            raise ValueError("Invalid differentiation step")
        base = self.flash(P, T, z)

        def flat(state):
            if state["phase"] != base["phase"]:
                raise ArithmeticError("Derivative crosses a phase boundary")
            out = {"beta": state["beta"]}
            for branch in ("liquid", "vapor"):
                if branch in state:
                    for key, v in state[branch].items():
                        out[branch + "." + key] = np.asarray(v)
            return out

        a = np.r_[P, T, z]
        jac = {}
        for i, key in enumerate(
            ["P_Pa", "T_K", *("n." + n for n in self.data["names"])]
        ):
            h = step * a[i] if i < 2 else step

            def sample(delta, i=i):
                u = a.copy()
                u[i] += delta
                return flat(self.flash(u[0], u[1], u[2:]))

            plus = sample(h)
            if a[i] >= h:
                minus = sample(-h)
                diff = {k: (v - minus[k]) / (2 * h) for k, v in plus.items()}
            else:
                initial, twice = flat(base), sample(2 * h)
                diff = {
                    k: (4 * v - 3 * initial[k] - twice[k]) / (2 * h)
                    for k, v in plus.items()
                }
            jac[key] = {k: np.asarray(v).tolist() for k, v in diff.items()}
        return jac
