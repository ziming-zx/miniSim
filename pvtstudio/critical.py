"""Iterative refinement for ill-conditioned cubic EOS phase splits.

Extra precision is local to the residual. In particular exp(log K), the two
cubic roots and the RR mole sum must not be rounded before subtraction.
The small linear correction uses the ordinary analytic double Jacobian.
"""

from decimal import Decimal, localcontext

import numpy as np


def _system(fluid, pressure, temperature, z):
    """Common cubic EOS at the caller's decimal precision."""
    from .eos import R

    P = Decimal(float(pressure))
    d, e = map(Decimal, map(float, fluid.d))
    ai = (
        np.sqrt(fluid.a)
        * (1 + fluid.k * (1 - np.sqrt(temperature / fluid.tc)))
        / (R * temperature)
    )
    aa = np.outer(ai, ai) * (1 - fluid.kij)
    a = [[P * Decimal(float(v)) for v in row] for row in aa]
    bi = [P * Decimal(float(v)) for v in fluid.b / (R * temperature)]
    feed = [Decimal(float(v)) for v in z]
    total = sum(feed)
    feed = [v / total for v in feed]

    def phi(x, Z):
        ax = [sum(v * w for v, w in zip(row, x)) for row in a]
        A = sum(v * w for v, w in zip(x, ax))
        B = sum(v * w for v, w in zip(x, bi))
        c2 = (d + e - 1) * B - 1
        c1 = A + d * e * B * B - (d + e) * B * (1 + B)
        c0 = -A * B - d * e * B * B * (1 + B)
        for _ in range(3):
            Z -= (((Z + c2) * Z + c1) * Z + c0) / ((3 * Z + 2 * c2) * Z + c1)
        if Z <= B:
            raise ArithmeticError("Invalid cubic branch")
        log = (Z - B).ln()
        factor = ((Z + d * B) / (Z + e * B)).ln() / ((d - e) * B)
        return [
            v / B * (Z - 1) - log - (2 * w - A * v / B) * factor for v, w in zip(bi, ax)
        ], Z

    return feed, phi


def tangent_distance(fluid, pressure, temperature, z, h, feed_root, trial_root):
    """Full TPD at the actual trial. Do not assume exact stationarity."""
    with localcontext() as ctx:
        ctx.prec = 32
        feed, phi = _system(fluid, pressure, temperature, z)
        shift = [Decimal(float(v)) for v in h]
        w = [v * u.exp() for v, u in zip(feed, shift)]
        total = sum(w)
        trial = [v / total for v in w]
        f, _ = phi(feed, Decimal(float(feed_root)))
        g, _ = phi(trial, Decimal(float(trial_root)))
        # log(trial/feed) = h - log(total), also valid for zero feed entries.
        return float(
            sum(v * (u + b - a) for v, u, a, b in zip(trial, shift, f, g)) - total.ln()
        )


def refine(fluid, pressure, temperature, z, phase, u, beta, zl, zv):
    with localcontext() as ctx:
        ctx.prec = 32
        n = len(z)
        feed, phi = _system(fluid, pressure, temperature, z)
        b = Decimal(float(beta))
        h = list(map(Decimal, map(float, u)))
        L, V = Decimal(float(zl)), Decimal(float(zv))

        for _ in range(14):
            K = [v.exp() for v in h]
            den = [1 + b * (v - 1) for v in K]
            x = [v / w for v, w in zip(feed, den)]
            y = [v * w for v, w in zip(x, K)]
            lf, L = phi(x, L)
            vf, V = phi(y, V)
            r = np.array(
                [float(oil - gas - w) for oil, gas, w in zip(lf, vf, h)]
                + [float(sum(y) - sum(x))]
            )
            X, Y = np.array(x, float), np.array(y, float)
            if max(abs(r)) < 1.0e-22:
                if max(abs(X - Y)) < 1.0e-8 or not 0 < b < 1:
                    break
                return r[:-1], float(b), X, Y, float(L), float(V), np.array(h, float)
            # Differentiate the two log fugacities and the mole sum together.
            k = np.array(K, float)
            dx = (
                np.column_stack((np.diag(-float(b) * Y), -X * (k - 1)))
                / np.array(den, float)[:, None]
            )
            dy = dx * k[:, None]
            dy[np.diag_indices(n)] += Y
            eps = 1.0e-24

            def tangent(comp, change, root):
                return (
                    phase(
                        pressure,
                        comp[:, None] + 1j * eps * change,
                        root_hint=float(root),
                    )[0].imag
                    / eps
                )

            J = tangent(X, dx, L) - tangent(Y, dy, V) - np.eye(n, n + 1)
            corr = np.linalg.solve(np.vstack((J, (dy - dx).sum(0))), r)
            if not np.isfinite(corr).all() or max(abs(corr)) > 0.5:
                break
            b -= Decimal(float(corr[-1]))
            if not 0 < b < 1:
                break
            h = [v - Decimal(float(w)) for v, w in zip(h, corr)]
    raise ArithmeticError("Unresolved near-critical split")
