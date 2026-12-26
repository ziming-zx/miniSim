import numpy as np


def corey(sw, params):
    swc, sor, kw, ko, nw, no = params
    span = 1 - swc - sor
    if span <= 0 or min(no, nw) < 1:
        raise ValueError("Invalid Corey interval or exponent")
    se = np.clip((sw - swc)/span, 0, 1)
    s = np.column_stack((1-se, se))
    kr = [ko, kw] * s**[no, nw]
    # Use the interior one-sided derivative at the two endpoints.
    derivative = [-ko*no, kw*nw] * s**[no-1, nw-1] / span
    derivative[(sw < swc) | (sw > 1-sor)] = 0
    return kr, derivative


def stone(sw, sg, water, gas):
    """Stone II and partials with respect to physical Sw and Sg."""
    swc, _, _, ko, _, _ = water
    sorg, kg, ng, nog = gas
    if min(swc, sorg, water[1]) < 0 or not 0 < min(ko, kg, water[2]) or max(ko, kg, water[2]) > 1:
        raise ValueError("Invalid saturation or permeability endpoint")
    ow, dw = corey(sw, water)
    og, dg = corey(sg, (0, swc+sorg, kg, ko, ng, nog))
    return combine(ow, dw, og, dg, ko)


def tabulated(sw, sg, tables, *, endpoint_width=None):
    def curve(s, table):
        x, kr, oil = np.array(table).T
        i = np.searchsorted(x, s, side="right").clip(1, len(x)-1)
        if endpoint_width is not None and len(s) >= 1024:
            # Repeated intervals share slopes. Gather 1-D columns instead of
            # repeatedly gathering two-column arrays for every cell.
            width = np.diff(x)
            ix = i - 1
            dx = s.clip(x[0], x[-1]) - x[ix]
            ratio = np.maximum(1, width / endpoint_width)[ix]
            outside = (s < x[0]) | (s > x[-1])
            value = np.empty((len(s), 2))
            d = np.empty_like(value)
            for k, y in enumerate((oil, kr)):
                slope = (np.diff(y) / width)[ix]
                v = y[ix] + slope * dx
                lo, hi = y[:-1], y[1:]
                edge = ((lo * hi == 0) & (lo != hi))[ix]
                frac = np.divide(v, np.maximum(lo, hi)[ix], out=np.zeros_like(v), where=edge)
                frac *= ratio
                edge &= frac < 1
                np.multiply(slope, 2 * frac, out=slope, where=edge)
                np.multiply(v, frac, out=v, where=edge)
                slope[outside] = 0
                value[:, k], d[:, k] = v, slope
            return value, d
        y = np.column_stack((oil, kr))
        d = (y[i]-y[i-1])/(x[i]-x[i-1])[:, None]
        value = y[i-1]+d*(s.clip(x[0], x[-1])-x[i-1])[:, None]
        # Default IMEX quadratic smoothing on each zero-to-mobile interval.
        edge = (y[i]*y[i-1]==0) & (y[i]!=y[i-1])
        fraction = np.divide(value, np.maximum(y[i], y[i-1]),
                             out=np.zeros_like(value), where=edge)
        if endpoint_width is not None:
            # QUADGEM rejoins the original straight line at the smaller of
            # the specified saturation width and the full table interval.
            fraction *= np.maximum(1, (x[i]-x[i-1])[:, None]/endpoint_width)
            edge &= fraction < 1
        d[edge] *= 2*fraction[edge]
        value[edge] *= fraction[edge]
        d[(s<x[0]) | (s>x[-1])] = 0
        return value, d

    ow, dw = curve(sw, tables["SWT"])
    if "SWT2" in tables:
        mask = tables["RTYPE"] == 2
        ow[mask], dw[mask] = curve(sw[mask], tables["SWT2"])
    og, dg = curve(1-sg, tables["SLT"])
    return combine(ow, dw, og, -dg, tables["SWT"][0][2])


def combine(ow, dw, og, dg, ko):
    a = ow[:, 0]/ko + ow[:, 1]
    b = og[:, 0]/ko + og[:, 1]
    oil = ko*(a*b - ow[:, 1] - og[:, 1])
    active = (oil >= 0) & (oil <= ko)
    dsw = (b*dw[:, 0] + ko*(b-1)*dw[:, 1])*active
    dsg = (a*dg[:, 0] + ko*(a-1)*dg[:, 1])*active
    kr = np.column_stack((oil.clip(0, ko), ow[:, 1], og[:, 1]))
    zero = np.zeros_like(a)
    return kr, np.column_stack((dsw, dw[:, 1], zero)), np.column_stack((dsg, zero, dg[:, 1]))
