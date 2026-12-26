"""Regional Corey curves. Pressure derivatives here exclude the common oil pressure."""
import ctypes as ct
import numpy as np
from . import accelerated

FIELDS = ("swc", "sor", "sgc", "ko", "kw", "kg", "no", "nw", "ng", "pcow", "pcgo")


def pack(regions):
    if not regions or any(set(r) != set(FIELDS) for r in regions):
        raise ValueError(f"SCAL requires {FIELDS}")
    a = np.array([[r[k] for k in FIELDS] for r in regions], dtype=float)
    if (not np.isfinite(a).all() or np.any(a < 0) or np.any(a[:, :3].sum(1) >= 1)
            or np.any(a[:, 3:6] > 1) or np.any(a[:, 6:9] < 1)):
        raise ValueError("Invalid Corey endpoints, exponents or capillary pressure")
    return a


def region_data(grid, c):
    data = c.get("scal_regions")
    a = pack(data) if data is not None else None
    ids = np.asarray(c.get("satnum", getattr(grid, "satnum", np.zeros(grid.n, np.int32))))
    if (ids.shape != (grid.n,) or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or np.any(ids >= (1 if a is None else len(a)))):
        raise ValueError("satnum must index a SCAL region for each cell")
    return ids.astype(np.int32), a


def regional_flow(ids, regions, p, sat, ds, native):
    n = len(ids)
    fn = getattr(accelerated.lib, "scal_v1", None) if native else None
    if fn:
        fn.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p]*9
        fn.restype = ct.c_int
        data = accelerated.buffers([p, sat, ds], n, [1, 3, 9])
        out = [np.empty_like(data[i]) for i in (2, 1, 1, 2)]
        if fn(n, len(regions), *(x.ctypes.data for x in [ids, regions, *data, *out])):
            raise ValueError("Invalid SATNUM")
        return tuple(out)
    r = regions[ids]
    span = 1 - r[:, :3].sum(1)
    raw = (sat - r[:, [1, 0, 2]])/span[:, None]
    e = raw.clip(0, 1)
    de = ds * (((raw >= 0) & (raw <= 1))/span[:, None])[:, :, None]
    k, power = r[:, 3:6], r[:, 6:9]
    kr = k*e**power
    dk = (k*power*e**(power-1))[:, :, None]*de
    press = np.column_stack((p, p-r[:, 9]*(1-e[:, 1]), p+r[:, 10]*e[:, 2]))
    dp = np.zeros_like(ds)
    dp[:, 1:] = r[:, 9:, None]*de[:, 1:]
    return dk, kr, press, dp
