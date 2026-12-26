"""Optional native fixed-temperature flash with the compositional tangent basis."""

import ctypes as ct
import os
import sys
from pathlib import Path

import numpy as np

from .eos import R


def load_native(name):
    if (
        sys.platform != "win32"
        or os.getenv("MINISIM_PORTABLE") == "1"
        or not ct.windll.kernel32.IsProcessorFeaturePresent(40)
    ):
        return None
    try:
        return ct.CDLL(str(Path(name).resolve()))
    except OSError:
        return None


lib = load_native(Path(__file__).with_name("batch.dll"))
if lib:
    lib.flash_batch.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
    lib.flash_batch.restype = ct.c_int


class BatchFlash:
    def __init__(self, f, T, ref):
        self.n = len(f.mw)
        if (
            not 2 <= self.n <= 40
            or not 0 <= ref < self.n
            or not (np.isfinite(T) and T > 0)
        ):
            raise ValueError("Invalid EOS dimension, reference or temperature")
        self.ref = ref
        ai = np.sqrt(f.a) * (1 + f.k * (1 - np.sqrt(T / f.tc))) / (R * T)
        aij = np.outer(ai, ai) * (1 - f.kij)
        m = f.mw * 1000
        low = f.dilute_viscosities(T)
        self.params = np.ascontiguousarray(
            np.r_[
                R * T,
                T,
                *f.d,
                aij.ravel(),
                f.b / (R * T),
                f.c,
                f.tc,
                f.pc,
                f.mw,
                f.vc,
                f.visvc,
                np.sqrt(m),
                low * np.sqrt(m),
                f._wilson(1.0, T),
            ],
            float,
        )
        self.nt = max(
            1, min(int(os.getenv("MINISIM_COMP_THREADS", "8")), os.cpu_count() or 1)
        )
        self.warm = None
        self.count = self.fallback = 0

    def __call__(self, p, z, reference):
        n = self.n
        p = np.ascontiguousarray(p, float)
        z = np.ascontiguousarray(z, float)
        cells = len(p)
        if cells * 2 * n * (n + 1) >= 2**31:
            raise OverflowError("Flash derivative buffers exceed native index range")
        if (
            p.shape != (cells,)
            or not np.all(np.isfinite(p))
            or np.any(p <= 0)
            or z.shape != (cells, n)
            or not np.all(np.isfinite(z))
            or np.any(z < 0)
            or not np.allclose(z.sum(1), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("Invalid batch shape or composition")
        if self.warm is None or self.warm.shape != z.shape:
            self.warm = np.full_like(z, np.nan)
        fields = [
            np.zeros((cells, 2, *dims))
            for dims in ((), (n + 1,), (n,), (n, n + 1), (), (n + 1,), (), (n + 1,))
        ]
        fields[4].fill(1.0)
        ptr = np.array([a.ctypes.data for a in fields], dtype=np.uintp)
        failed = np.empty(cells, np.int32)
        if lib.flash_batch(
            n,
            self.ref,
            cells,
            self.nt,
            *(a.ctypes.data for a in (self.params, p, z, self.warm, ptr, failed)),
        ):
            raise ValueError("Unsupported native flash dimensions")
        self.count += cells
        self.fallback += int(failed.sum())
        for i in np.flatnonzero(failed):
            self.warm[i].fill(np.nan)
            for a, value in zip(fields, reference(p[i], tuple(z[i]))):
                a[i] = value
        return fields
