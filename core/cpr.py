"""Pressure-first CPR for cell-major [pressure, water, gas/solution ratio]."""
import ctypes as ct
import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix
from .accelerated import lib, THREADS
from time import perf_counter


def blocks(J):
    if J.shape[0] != J.shape[1] or J.shape[0] % 3:
        raise ValueError("Expected a square 3N system")
    if getattr(J, "blocksize", (3, 3)) != (3, 3):
        J = J.tocsr()
    A = bsr_matrix(J, blocksize=(3, 3), dtype=float, copy=True)
    A.check_format(full_check=True)
    A.data = np.ascontiguousarray(A.data)
    A.sum_duplicates()
    A.sort_indices()
    rows = np.repeat(np.arange(A.shape[0] // 3), np.diff(A.indptr))
    diag = np.flatnonzero(rows == A.indices)
    if len(diag) != A.shape[0] // 3:
        raise ValueError("Missing diagonal block")
    return A, rows, diag.astype(np.int32)


class BlockILU:
    """Block ILU(0), using MiniSim's native factors or portable equivalents."""
    def setup(self, J):
        if hasattr(J, "_scaled_diagonal"):
            A, diag = J, J._scaled_diagonal
        else:
            A, _, diag = blocks(J)
        self.A, self.diag = A, diag
        ptr, col = A.indptr, A.indices
        self.lu = np.empty_like(A.data, order="C")
        self.native = (hasattr(lib, "ilu3_factor") and
                       ptr.dtype == col.dtype == np.int32)
        if self.native:
            self.args = (len(diag), ptr.ctypes.data, col.ctypes.data, diag.ctypes.data)
            lib.ilu3_factor.argtypes = [ct.c_int] + [ct.c_void_p]*5
            lib.ilu3_factor.restype = None
            lib.ilu3_apply.argtypes = [ct.c_int] + [ct.c_void_p]*6
            lib.ilu3_apply.restype = None
            lib.ilu3_factor(*self.args, A.data.ctypes.data, self.lu.ctypes.data)
        else:
            lu = self.lu
            lu[:] = A.data
            for i, d in enumerate(diag):
                slots = {col[k]: k for k in range(ptr[i], ptr[i+1])}
                for k in range(ptr[i], d):
                    j = col[k]
                    lu[k] = lu[k] @ lu[diag[j]]
                    for u in range(diag[j]+1, ptr[j+1]):
                        if col[u] in slots:
                            lu[slots[col[u]]] -= lu[k] @ lu[u]
                lu[d] = np.linalg.inv(lu[d])
        if not np.isfinite(self.lu).all():
            raise np.linalg.LinAlgError("Invalid ILU pivot")
        return self

    def __call__(self, r):
        r = np.ascontiguousarray(r, dtype=float)
        if r.shape != (self.A.shape[0],):
            raise ValueError("Invalid ILU RHS")
        if self.native:
            y = np.empty_like(r)
            lib.ilu3_apply(*self.args, self.lu.ctypes.data, r.ctypes.data, y.ctypes.data)
            return y
        y = r.copy().reshape(-1, 3)
        ptr, col = self.A.indptr, self.A.indices
        for i, d in enumerate(self.diag):
            for k in range(ptr[i], d):
                y[i] -= self.lu[k] @ y[col[k]]
        for i in reversed(range(len(y))):
            d = self.diag[i]
            for k in range(d+1, ptr[i+1]):
                y[i] -= self.lu[k] @ y[col[k]]
            y[i] = self.lu[d] @ y[i]
        return y.ravel()


class CPRPreconditioner:
    def __init__(self, pressure_solver=None):
        self.pressure_solver = pressure_solver

    def setup(self, J, *, reuse_pressure=False):
        """Always refresh ILU. Only lag the pressure operator on scaled systems."""
        start = perf_counter()
        scaled = hasattr(J, "_scaled_diagonal")
        reuse = (scaled and reuse_pressure and hasattr(self,"Ap") and
                 self.Ap.shape[0]*3 == J.shape[0] and self.R is None)
        if scaled:
            # inv(J_ii C_i) J_ii C_i = I, so restriction is exactly row zero.
            self.J, self.R = J, None
            diag = J._scaled_diagonal
            if not reuse:
                entries = J.data[:,0,0].copy()
        else:
            self.J, rows, diag = blocks(J)
            self.R = np.linalg.inv(self.J.data[diag])[:,0,:]
            entries = np.einsum("ij,ij->i",self.R[rows],self.J.data[:,:,0])
        if not reuse:
            self.Ap = csr_matrix((entries,self.J.indices.copy(),self.J.indptr.copy()),
                                 shape=(len(diag),len(diag)))
            self.Ap.eliminate_zeros()
        end_extract = perf_counter()
        self.smoother = BlockILU().setup(self.J)
        end_ilu = perf_counter()
        if not reuse:
            if self.pressure_solver is None:
                from pyamg import ruge_stuben_solver
                self.amg = ruge_stuben_solver(self.Ap).aspreconditioner(cycle="V")
            elif hasattr(self.pressure_solver, "prepare_pressure"):
                self.pressure_solver.prepare_pressure(self.Ap)
        self.setup_times = dict(extract_s=end_extract-start,ilu_build_s=end_ilu-end_extract,
                                hierarchy_s=perf_counter()-end_ilu,builds=int(not reuse))
        return self

    def __call__(self, r):
        rp = (r[::3].copy() if self.R is None else
              np.einsum("ij,ij->i",self.R,r.reshape(-1,3)))
        dp = (self.amg @ rp if self.pressure_solver is None
              else np.asarray(self.pressure_solver(self.Ap,rp)))
        if dp.shape != rp.shape or not np.isfinite(dp).all():
            raise ValueError("Invalid pressure correction")
        z = np.zeros(len(r))
        z[::3] = dp
        return z + self.smoother(r - self.J @ z)


def scaled_system(J, r, free):
    """Block Jacobi scaling, with the existing native FixedCSR kernel if possible."""
    r = np.ascontiguousarray(r,dtype=np.float64)
    n = J.shape[0]//3
    flags = np.zeros(n,np.uint8) if free is None else np.ascontiguousarray(free,dtype=np.uint8)
    if r.shape!=(3*n,) or flags.shape!=(n,) or J.shape!=(3*n,3*n):
        raise ValueError("Expected a 3N system and per-cell flags")
    scale = np.empty((n,3))
    scale[:,0],scale[:,1],scale[:,2] = 1e6,1.,np.where(flags,1.,100.)
    layout = getattr(J,"block_layout",None)
    if (lib is not None and layout is not None and layout.J is J and layout.nv==3
            and J.data.size==layout.slots.size and len(layout.diagonal)==n
            and J.data.dtype==np.float64 and J.data.flags.c_contiguous):
        diag = layout.diagonal
        data = np.empty_like(layout.blocks)
        b = np.empty_like(r)
        arrays = (layout.ptr,layout.col,J.data,r,flags,data,b,diag)
        lib.scale_system(n,*(a.ctypes.data for a in arrays),3,THREADS)
        A = bsr_matrix((data,layout.col,layout.ptr),shape=J.shape)
        if not np.isfinite(b).all():
            raise np.linalg.LinAlgError("Invalid scaling pivot")
    else:
        A,rows,diag = blocks(J)
        A.data *= scale[A.indices,None,:]
        inv = np.linalg.inv(A.data[diag])
        A.data[:] = inv[rows] @ A.data
        b = np.einsum("ijk,ik->ij",inv,-r.reshape(-1,3))
    A._scaled_diagonal = diag
    return A,b.ravel(),scale.ravel()
