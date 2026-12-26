"""Pressure-first block CPR, independent of phase and component definitions."""

import ctypes as ct
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator

from .fgmres import fgmres
from .linear_solver import LinearSolver

nt = max(1, min(int(os.getenv("MINISIM_COMP_THREADS", "8")), os.cpu_count() or 1))
try:
    if (
        sys.platform != "win32"
        or not ct.windll.kernel32.IsProcessorFeaturePresent(40)
        or os.getenv("MINISIM_PORTABLE") == "1"
        or os.getenv("MINISIM_PY_BLOCKS") == "1"
    ):
        raise OSError
    lib = ct.CDLL(str(Path(__file__).with_name("variable.dll")))
    for name, ni, npointers, status in [
        ("scale_blocks", 3, 7, True),
        ("factor", 2, 4, True),
        ("apply_ilu", 2, 5, False),
        ("multiply", 3, 5, False),
        ("pack_pressure", 3, 2, False),
        ("pressure_residual", 3, 6, False),
        ("flux_layered", 4, 20, False),
        ("component_terms", 3, 4, False),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_int] * ni + [ct.c_void_p] * npointers
        fn.restype = ct.c_int if status else None
    if hasattr(lib, "scale_and_pack"):
        lib.scale_and_pack.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 8
        lib.scale_and_pack.restype = ct.c_int
    if hasattr(lib, "factor_stream") and hasattr(lib, "apply_stream"):
        lib.factor_stream.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 8
        lib.factor_stream.restype = ct.c_int
        lib.apply_stream.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 8
        lib.apply_stream.restype = None
    if hasattr(lib, "smooth_forward"):
        lib.smooth_forward.argtypes = [ct.c_int] + [ct.c_void_p] * 5
        lib.smooth_forward.restype = None
    if hasattr(lib, "restrict_residual") and hasattr(lib, "prolong_add"):
        lib.restrict_residual.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 10
        lib.restrict_residual.restype = None
        lib.prolong_add.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 5
        lib.prolong_add.restype = None
    # Dependency-level scheduling is optional.
    if hasattr(lib, "ilu_levels"):
        for name, ni, npointers, status in (
            ("ilu_levels", 1, 5, True),
            ("factor_levels", 3, 6, True),
            ("apply_levels", 3, 7, False),
        ):
            fn = getattr(lib, name)
            fn.argtypes = [ct.c_int] * ni + [ct.c_void_p] * npointers
            fn.restype = ct.c_int if status else None
except (OSError, AttributeError):
    lib = None


def ptr(*arrays):
    return [a.ctypes.data for a in arrays]


def component_terms(nw, dnw, nh, dnh, sw, z, dz, conc, dc, mob, dmob, pv, dpv):
    n, m = dnw.shape
    args = [
        np.ascontiguousarray(x, np.float64)
        for x in (nw, dnw, nh, dnh, sw, z, dz, conc, dc, mob, dmob, pv, dpv)
    ]
    inputs = np.array(ptr(*args), dtype=np.uintp)
    flow = np.empty((n, 3, m))
    dflow = np.empty((n, 3, m, m))
    jac = np.empty((n, m, m))
    lib.component_terms(n, m, nt, *ptr(inputs, flow, dflow, jac))
    return flow, dflow, jac


class BlockPattern:
    """One block per connection. No nvar² integer scatter map."""

    component_terms = staticmethod(component_terms)

    def __init__(self, grid, wells, m):
        n = grid.n
        i, j = grid.edge_index.astype(np.int64)
        self.edges = np.ascontiguousarray(grid.edge_index, np.int64)
        pairs = [np.arange(n) * (n + 1), i * n + j, j * n + i]
        for w in wells:
            pairs.append((w.cells[:, None] * n + w.cells).ravel())
        keys, slots = np.unique(np.concatenate(pairs), return_inverse=True)
        row, col = np.divmod(keys, n)
        self.ptr = np.r_[0, np.bincount(row, minlength=n).cumsum()].astype(np.int32)
        self.col = col.astype(np.int32)
        if len(keys) * m * m >= 2**31:
            raise OverflowError("BSR data exceed native indices")
        self.diag, self.ij, self.ji, *self.groups = np.split(
            slots.astype(np.int32), np.cumsum([len(p) for p in pairs[:-1]])
        )
        self.J = bsr_matrix(
            (np.zeros((len(keys), m, m)), self.col, self.ptr), shape=(m * n, m * n)
        )
        self.J.diag_slots = self.diag
        self.m = m
        cells = self.edges.T.ravel()
        self.edge_ptr = np.r_[0, np.bincount(cells, minlength=n).cumsum()].astype(
            np.int32
        )
        self.incidence = (np.argsort(cells, kind="stable") // 2).astype(np.int32)
        self.native = lib is not None and len(
            np.unique(np.r_[self.ij, self.ji])
        ) == 2 * len(i)

    def assemble(self, g, a, r, dt, faces):
        blocks = self.J.data
        if self.native:
            available, rho, drho = getattr(a, "gravity", (a.sat, a.rho, a.drho))
            for slots in self.groups:
                blocks[slots] = 0.0
            arrays = (
                [self.edge_ptr, self.incidence, self.diag, self.ij, self.ji, self.edges]
                + [
                    np.ascontiguousarray(x, np.float64)
                    for x in (
                        g.transmissibility,
                        g.dz,
                        getattr(a, "flux_pressure", a.pressure),
                        a.dpress,
                        rho,
                        drho,
                        a.flow,
                        a.dflow,
                    )
                ]
                + [
                    r,
                    blocks,
                    np.ascontiguousarray(a.jac, dtype=float),
                    np.array([dt], dtype=float),
                    np.ascontiguousarray(available, dtype=float),
                    np.ascontiguousarray(g.thickness, dtype=float),
                ]
            )
            lib.flux_layered(g.n, self.m, len(self.ij), nt, *ptr(*arrays))
        else:
            blocks.fill(0.0)
            blocks[self.diag] = a.jac / dt
            left, right = faces(g, a, r)
            np.add.at(blocks, self.diag[g.cell_i], left)
            np.add.at(blocks, self.diag[g.cell_j], -right)
            np.add.at(blocks, self.ij, right)
            np.add.at(blocks, self.ji, -left)

    def add_wells(self, terms):
        m = self.m
        for slots, jac in zip(self.groups, terms):
            n = len(jac) // m
            self.J.data[slots] += (
                jac.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(-1, m, m)
            )
        return self.J


class BlockILU:
    def __init__(self, A, diag, storage=None, *, stream=False):
        self.stream = False
        if (
            storage is not None
            and storage.shape == A.data.shape
            and storage.dtype == A.data.dtype
            and storage.flags.c_contiguous
            and storage.flags.writeable
            and not np.may_share_memory(storage, A.data)
        ):
            self.lu = storage
        else:
            self.lu = np.empty_like(A.data, order="C")
        self.ptr, self.col, self.diag = A.indptr, A.indices, diag
        n, m = len(diag), A.blocksize[0]
        self.native = (
            lib
            and self.ptr.dtype == self.col.dtype == np.int32
            and self.lu.dtype == np.float64
            and self.lu.size < 2**31
            and self.ptr.flags.c_contiguous
            and self.col.flags.c_contiguous
        )
        self.args = (n, m, *ptr(self.ptr, self.col, diag, self.lu))
        if self.native:
            self.parallel = False
            if nt > 1 and n >= 4096 and hasattr(lib, "ilu_levels"):
                self.offset = np.empty(n + 1, dtype=np.int32)
                self.rows = np.empty(n, dtype=np.int32)
                levels = lib.ilu_levels(
                    n, *ptr(self.ptr, self.col, diag, self.offset, self.rows)
                )
                # Narrow dependency chains cost more in barriers than in arithmetic.
                self.parallel = levels * nt * 8 <= n
                if self.parallel:
                    self.args = (
                        levels,
                        m,
                        nt,
                        *ptr(self.ptr, self.col, diag, self.lu, self.offset, self.rows),
                    )
            if (
                stream
                and self.parallel
                and hasattr(lib, "factor_stream")
                and A.data.flags.c_contiguous
                and hasattr(lib, "apply_stream")
            ):
                self.stream = True
                self.shift = np.empty((n, 2), dtype=np.int32)
                self.args = (*self.args, self.shift.ctypes.data)
                if lib.factor_stream(*self.args, A.data.ctypes.data):
                    raise np.linalg.LinAlgError("Block ILU pivot")
                return
            np.copyto(self.lu, A.data)
            factor = lib.factor_levels if self.parallel else lib.factor
            if factor(*self.args):
                raise np.linalg.LinAlgError("Block ILU pivot")
        else:
            np.copyto(self.lu, A.data)
            lu = self.lu
            for i, d in enumerate(diag):
                slots = {self.col[k]: k for k in range(self.ptr[i], self.ptr[i + 1])}
                for k in range(self.ptr[i], d):
                    j = self.col[k]
                    lu[k] = lu[k] @ lu[diag[j]]
                    for u in range(diag[j] + 1, self.ptr[j + 1]):
                        if self.col[u] in slots:
                            lu[slots[self.col[u]]] -= lu[k] @ lu[u]
                lu[d] = np.linalg.inv(lu[d])

    def __call__(self, b):
        return self.apply_inplace(np.array(b, dtype=float, order="C", copy=True))

    def apply_inplace(self, x):
        if self.native:
            apply = lib.apply_levels if self.parallel else lib.apply_ilu
            if self.stream:
                apply = lib.apply_stream
            apply(*self.args, x.ctypes.data)
            return x
        y = x.reshape(len(self.diag), -1)
        for i, d in enumerate(self.diag):
            for j in range(self.ptr[i], d):
                y[i] -= self.lu[j] @ y[self.col[j]]
        for i in reversed(range(len(y))):
            d = self.diag[i]
            for j in range(d + 1, self.ptr[i + 1]):
                y[i] -= self.lu[j] @ y[self.col[j]]
            y[i] = self.lu[d] @ y[i]
        return x


class PressureCycle:
    """One zero-start V cycle for the explicit forward/backward GS setup.

    Reuse only scratch vectors, never a previous pressure correction.
    PyAMG supplies transfers, the backward sweep and the coarse solve.
    """

    def __init__(self, hierarchy, sweep):
        self.hierarchy = hierarchy
        self.sweep = sweep
        self.levels = []
        for level in hierarchy.levels[:-1]:
            a, p, r = level.A, level.P, level.R
            n, nc = p.shape
            aa = ptr(a.indptr, a.indices, a.data)
            down = (n, nc, nt, *aa, *ptr(r.indptr, r.indices, r.data))
            up = (n, nt, *ptr(p.indptr, p.indices, p.data))
            # Do not reorder a hierarchy. Unsorted levels use PyAMG directly.
            forward = (
                (n, *aa)
                if hasattr(lib, "smooth_forward") and a.has_canonical_format
                else None
            )
            self.levels.append((a, n, np.empty(n), np.empty(nc), down, up, forward))

    def __matmul__(self, rhs):
        rhs = np.ascontiguousarray(rhs, dtype=np.float64)
        if rhs.shape != (self.levels[0][1],):
            raise ValueError("Expected one scalar residual per cell")
        stack = []
        for a, n, tmp, coarse, down, up, forward in self.levels:
            if forward:
                x = np.empty(n)
                lib.smooth_forward(*forward, *ptr(rhs, x))
            else:
                x = np.zeros(n)
                self.sweep(a.indptr, a.indices, a.data, x, rhs, 0, n, 1)
            lib.restrict_residual(*down, *ptr(rhs, x, tmp, coarse))
            stack.append((a, n, rhs, x, up))
            rhs = coarse
        correction = np.ascontiguousarray(
            self.hierarchy.coarse_solver(self.hierarchy.levels[-1].A, rhs), dtype=float
        )
        for a, n, b, x, up in reversed(stack):
            lib.prolong_add(*up, *ptr(correction, x))
            self.sweep(a.indptr, a.indices, a.data, x, b, n - 1, -1, -1)
            correction = x
        return correction


def pressure_cycle(hierarchy, fast):
    if (
        fast
        and lib
        and hasattr(lib, "restrict_residual")
        and hasattr(lib, "prolong_add")
        and len(hierarchy.levels) > 1
    ):
        from pyamg import amg_core

        matrices = (
            a for level in hierarchy.levels[:-1] for a in (level.A, level.P, level.R)
        )
        if hasattr(amg_core, "gauss_seidel") and all(
            a.format == "csr"
            and a.dtype == np.float64
            and a.indices.dtype == a.indptr.dtype == np.int32
            and all(v.flags.c_contiguous for v in (a.data, a.indices, a.indptr))
            for a in matrices
        ):
            return PressureCycle(hierarchy, amg_core.gauss_seidel)
    return hierarchy.aspreconditioner(cycle="V")


class VariableCPR(LinearSolver):
    """Left block-Jacobi decoupling. Pressure unknown is the first in each cell."""

    def __init__(self, lag=False, pressure_solver=None, *, consume_blocks=False):
        super().__init__()
        self.lag = lag
        self.consume_blocks = consume_blocks
        self.pressure = pressure_solver
        self.label = "CPR-PF / AMG lag" if lag else "CPR-FPF / AMG"
        self.key = None
        self.stats.update(
            hierarchies=0,
            ilu_builds=0,
            cpr_restarts=0,
            scale_s=0.0,
            ilu_s=0.0,
            amg_s=0.0,
            krylov_s=0.0,
            max_relative_residual=0.0,
        )

    def solve(self, J, r, meta):
        t0 = perf_counter()
        m = meta["n_vars"]
        r = np.ascontiguousarray(r, dtype=float)
        if r.ndim != 1 or m < 1 or J.shape != (r.size, r.size) or r.size % m:
            raise ValueError("Expected one pressure-first residual block per cell")
        if not hasattr(J, "diag_slots"):
            J = J.tobsr(blocksize=(m, m), copy=True)
            J.sum_duplicates()
            J.sort_indices()
            rows = np.repeat(np.arange(len(J.indptr) - 1), np.diff(J.indptr))
            J.diag_slots = np.flatnonzero(rows == J.indices).astype(np.int32)
        diag = np.ascontiguousarray(J.diag_slots, np.int32)
        n = len(diag)
        if n * m != len(r) or J.shape != (n * m, n * m):
            raise ValueError("Missing diagonal block")
        colscale = np.ones(m)
        colscale[0] = 1.0e7
        native = (
            lib
            and J.indices.dtype == J.indptr.dtype == np.int32
            and J.data.size < 2**31
            and J.indices.flags.c_contiguous
            and J.indptr.flags.c_contiguous
        )
        fast = self.lag and not meta["retry"]
        packed = None
        if native and J.data.dtype == np.float64 and J.data.flags.c_contiguous:
            fused = hasattr(lib, "scale_and_pack")
            disposable = fused and self.consume_blocks and J.data.flags.writeable
            values = J.data if disposable else np.empty_like(J.data)
            rhs = np.ascontiguousarray(r, dtype=float)
            b = np.empty_like(rhs)
            args = ptr(J.indptr, diag, J.data, rhs, colscale, values, b)
            if fused and fast and m > 1:
                packed = np.empty((len(J.indices), m), dtype=float)
                args.append(packed.ctypes.data)
                scale = lib.scale_and_pack
            else:
                scale = lib.scale_blocks
            if scale(n, m, nt, *args):
                raise np.linalg.LinAlgError("Singular cell block")
        else:
            inv = np.linalg.inv(J.data[diag] * colscale)
            rows = np.repeat(np.arange(n), np.diff(J.indptr))
            values = inv[rows] @ (J.data * colscale)
            b = -np.einsum("ijk,ik->ij", inv, r.reshape(n, m)).ravel()
        A = bsr_matrix((values, J.indices, J.indptr), shape=J.shape)

        def multiply(x):
            if not native:
                return A @ x
            y = np.empty_like(x)
            lib.multiply(n, m, nt, *ptr(A.indptr, A.indices, A.data, x, y))
            return y

        t1 = perf_counter()
        key = (meta["step"], meta["retry"], n, m)
        rebuild = not self.lag or self.key != key or meta["iteration"] == 1
        if rebuild or getattr(self, "refresh", False):
            self.stats["ilu_builds"] += 1
            previous = getattr(self, "ilu", None)
            self.ilu = BlockILU(A, diag, previous.lu if previous else None, stream=True)
            del previous
        smoother = self.ilu
        t2 = perf_counter()

        def pressure_setup(fast):
            self.Ap = csr_matrix(
                (values[:, 0, 0].copy(), A.indices.copy(), A.indptr.copy()),
                shape=(n, n),
            )
            self.Ap.eliminate_zeros()
            if self.pressure is None:
                from pyamg import ruge_stuben_solver

                opts = (
                    dict(
                        presmoother=("gauss_seidel", dict(sweep="forward")),
                        postsmoother=("gauss_seidel", dict(sweep="backward")),
                    )
                    if fast
                    else {}
                )
                self.amg = pressure_cycle(ruge_stuben_solver(self.Ap, **opts), fast)
            elif hasattr(self.pressure, "prepare_pressure"):
                self.pressure.prepare_pressure(self.Ap)
            self.stats["hierarchies"] += 1
            self.key = key

        if (
            packed is None
            and fast
            and native
            and m > 1
            and values.dtype == np.float64
            and values.flags.c_contiguous
        ):
            packed = np.empty((len(A.indices), m), dtype=float)
            lib.pack_pressure(len(A.indices), m, nt, *ptr(values, packed))
        if rebuild:
            pressure_setup(fast)

        def pressure_into(v, res):
            rp = v[::m].copy()
            correction = (
                self.amg @ rp if self.pressure is None else self.pressure(self.Ap, rp)
            )
            p = np.ascontiguousarray(correction, dtype=np.float64)
            if p.shape != (n,):
                raise ValueError("Pressure solver returned wrong shape")
            lib.pressure_residual(
                n, m, nt, *ptr(A.indptr, A.indices, packed, p, v, res)
            )
            z = smoother.apply_inplace(res)
            z[::m] += p

        def precondition(v):
            if fast:
                z = np.zeros_like(v)
                rp = v[::m].copy()
            else:
                z = smoother(v)
                rp = (v - multiply(z))[::m].copy()
            z[::m] += (
                self.amg @ rp if self.pressure is None else self.pressure(self.Ap, rp)
            )
            return z + smoother(v - multiply(z))

        t3 = perf_counter()
        # Inexact Newton forcing in scaled residual units. The outer
        # per-component convergence threshold stays fixed.
        tol = 1e-8
        if self.lag and not meta["retry"] and "row_scaling" in meta:
            err = np.max(abs(r * meta["row_scaling"]))
            tol = min(1.0e-4, max(1.0e-5, 0.02 * err, 1.0e-13 / max(err, 1.0e-15)))
        history = []
        op = LinearOperator(A.shape, matvec=multiply, dtype=float)
        verified = []
        y, info = fgmres(
            op,
            b,
            precondition,
            rtol=tol,
            max_iter=30 if fast else 120,
            callback=history.append,
            residual_out=verified,
            apply_into=pressure_into if fast and packed is not None else None,
        )

        # Alternate Krylov implementations can omit the residual diagnostic.
        def checked_relative(x):
            if verified:
                return verified.pop()
            return np.linalg.norm(multiply(x) - b) / (np.linalg.norm(b) or 1.0)

        rel = checked_relative(y)
        if fast and (info or not rel <= tol):
            # Stale preconditioner or a difficult transport block. Rebuild
            # from the current operator and use the original full cycle.
            self.stats["cpr_restarts"] += 1
            self.stats["ilu_builds"] += 1
            self.ilu = smoother = BlockILU(A, diag, smoother.lu, stream=True)
            fast = False
            pressure_setup(False)
            tol = 1.0e-8
            y, info = fgmres(
                op,
                b,
                precondition,
                rtol=tol,
                max_iter=120,
                callback=history.append,
                residual_out=verified,
            )
            rel = checked_relative(y)
        self.stats["linear_iterations"] += len(history)
        self.stats["max_relative_residual"] = max(
            rel, self.stats["max_relative_residual"]
        )
        self.refresh = len(history) > 14
        if info or not rel <= tol:
            raise RuntimeError(f"CPR residual {rel:g}")
        t4 = perf_counter()
        for k, t in zip(
            ("scale_s", "ilu_s", "amg_s", "krylov_s"),
            (t1 - t0, t2 - t1, t3 - t2, t4 - t3),
        ):
            self.stats[k] += t
        return (y.reshape(n, m) * colscale).ravel()
