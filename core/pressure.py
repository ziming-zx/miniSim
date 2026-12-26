"""Pressure-first CPR with a full-system block Jacobi post-sweep."""
import numpy as np
from scipy.sparse import bsr_matrix,csr_matrix
from scipy.sparse.linalg import LinearOperator,bicgstab
from . import accelerated


def pressure_solve(J,r,free,stats,tol):
    try:
        from pyamg import ruge_stuben_solver
    except ImportError:
        return None
    layout=J.block_layout
    n,nv=len(layout.diagonal),layout.nv
    flags=np.zeros(n,np.uint8) if free is None else np.ascontiguousarray(free,np.uint8)
    rhs=np.ascontiguousarray(r,dtype=float)
    b=np.empty_like(rhs)
    if (J is not layout.J or rhs.shape!=(n*nv,) or flags.shape!=(n,) or
        J.data.dtype!=np.float64 or not J.data.flags.c_contiguous or J.data.size!=layout.slots.size):
        raise ValueError("Invalid block system")
    buffers=[layout.ptr,layout.col,J.data,rhs,flags,layout.blocks,b,layout.diagonal]
    accelerated.lib.scale_system(n,*(a.ctypes.data for a in buffers),nv,accelerated.THREADS)
    if not np.isfinite(b).all():return None
    A=bsr_matrix((layout.blocks,layout.col,layout.ptr),shape=J.shape)
    # After local block inversion, row zero approximates the pressure equation.
    # The hierarchy is only a preconditioner. Every product uses the new A.
    mg=getattr(layout,"amg",None)
    try:
        if mg is None:
            P=csr_matrix((layout.blocks[:,0,0].copy(),layout.col.copy(),layout.ptr.copy()),shape=(n,n))
            P.eliminate_zeros()
            mg=ruge_stuben_solver(P).aspreconditioner()
            stats["setups"]=stats.get("setups",0)+1
        def apply(v):
            z=np.zeros_like(v)
            z[::nv]=mg@v[::nv]
            return z+(v-A@z)
        M=LinearOperator(A.shape,matvec=apply,dtype=float)
        iterations=[]
        y,info=bicgstab(A,b,M=M,rtol=tol,maxiter=18,callback=lambda _:iterations.append(1))
        stats["cpr_steps"]=stats.get("cpr_steps",0)+1
        stats["linear_iterations"]+=len(iterations)
        layout.amg=mg if not info and len(iterations)<=8 else None
        if not info and np.linalg.norm(A@y-b)<=tol*np.linalg.norm(b):
            y[::nv]*=1e6
            if nv==3:y[2::3]*=np.where(flags,1.,100.)
            return y
    except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
        pass
    layout.amg=None
    layout.skip_amg=True
    return None
