import numpy as np
from scipy.sparse.linalg import spsolve, spilu, bicgstab, LinearOperator
from scipy.sparse import bsr_matrix
from . import accelerated
from .pressure import pressure_solve
import os


class LinearSolver:
    def __init__(self, preconditioner=None, pressure_solver=None, *,
                 restart=30, rtol=1e-4, max_iter=100, reuse_within_step=False):
        """Inject a callable M(v) with optional setup(A), or a pressure hook.

        Hooks select FGMRES on the block-scaled three-variable system.
        Pass preconditioner=CPRPreconditioner() for the AMG variant.
        """
        from .cpr import CPRPreconditioner
        if preconditioner is not None and pressure_solver is not None:
            raise ValueError("Choose either preconditioner or pressure_solver")
        self.reuse_within_step = reuse_within_step
        self._step_key = None
        self.preconditioner = preconditioner
        self.options = dict(restart=restart, rtol=rtol, max_iter=max_iter)
        if pressure_solver is not None:
            self.preconditioner = CPRPreconditioner(pressure_solver)
        self.inexact=os.environ.get("MINISIM_INEXACT","0")=="1"
        self.method=os.environ.get("MINISIM_SOLVER","auto")
        self.stats=dict(linear_iterations=0, fallback=0)

    def solve(self, J, r, meta):
        if self.preconditioner is not None:
            from .cpr import scaled_system
            from .fgmres import fgmres
            A, b, scale = scaled_system(J, r, meta.get("phase_state"))
            M = self.preconditioner
            from .cpr import CPRPreconditioner
            if isinstance(M, CPRPreconditioner) and self.reuse_within_step:
                key = (meta.get("step"),meta.get("retry"),meta.get("time"))
                reuse = self._step_key == key and meta.get("iteration",1)>1
                M.setup(A,reuse_pressure=reuse)
                self._step_key = key
            elif hasattr(M, "setup"):
                M.setup(A)
            history = []
            x, info = fgmres(A, b, M, callback=history.append, **self.options)
            self.stats["linear_iterations"] += len(history)
            rel = np.linalg.norm(b - A @ x) / (np.linalg.norm(b) or 1.)
            self.stats["max_relative_residual"] = max(self.stats.get("max_relative_residual", 0.), float(rel))
            if info:
                raise RuntimeError(f"FGMRES failed after {info} iterations, residual {rel:g}")
            return scale * x
        if not meta.get("export") and hasattr(J,"block_layout"):
            if self.method=="direct":
                return spsolve(J,-r)
            if accelerated.lib:
                layout=J.block_layout
                tol=1e-7 if self.inexact and meta["iteration"]==1 and not meta["retry"] else 1e-9
                use_pressure=self.method=="cpr" or (self.method=="auto" and len(layout.diagonal)>=16384)
                if use_pressure and not getattr(layout,"skip_amg",False):
                    dx=pressure_solve(J,r,meta.get("phase_state"),self.stats,tol)
                    if dx is not None:return dx
                    layout.skip_amg=True
                    self.stats["cpr_fallback"]=self.stats.get("cpr_fallback",0)+1
                dx=accelerated.blocksolve(J,r,meta.get("phase_state"),stats=self.stats,tol=tol)
                if dx is not None:
                    return dx
                self.stats["fallback"]+=1
            if meta["n_vars"]==3 and len(r)>=6000:
                return self.portable(J,r,meta)
        dx = spsolve(J, -r)
        if meta.get("export"):
            folder = meta["output"] / "gnn_dataset"
            folder.mkdir(parents=True, exist_ok=True)
            suffix = f"_retry_{meta['retry']:02}" if meta["retry"] else ""
            path = folder / f"step_{meta['step']:04}_iter_{meta['iteration']:02}{suffix}.npz"
            keys = ["edge_index", "n_vars", "state", "time", "dt"]
            if "phase_state" in meta:
                keys += ["phase_state", "variable_names", "component_names", "row_scaling"]
            np.savez(path, J_data=J.data, J_indices=J.indices, J_indptr=J.indptr,
                     J_shape=J.shape, r=r, dx=dx,
                     **{k: meta[k] for k in keys})
        return dx

    def portable(self,J,r,meta):
        # Block Jacobi scaling followed by incomplete LU.
        n=len(r)//3
        idx=np.arange(n)
        # Each offset diagonal starts at min(row, column) within the cell block.
        d=np.array([[J.diagonal(j-i)[min(i,j)::3][:n] for j in range(3)] for i in range(3)]).transpose(2,0,1)
        scale=np.tile([1e6,1.,1.],n)
        scale[2::3]=np.where(meta['phase_state'],1,100)
        inv=np.linalg.inv(d*scale.reshape(n,1,3))
        L=bsr_matrix((inv,idx,np.arange(n+1)),shape=J.shape)
        A=(L@J).tocsc()
        A.data*=np.repeat(scale,np.diff(A.indptr))
        A.eliminate_zeros()
        rhs=L@(-r)
        try:
            ilu=spilu(A,drop_tol=1e-4,fill_factor=7,diag_pivot_thresh=0,permc_spec='MMD_AT_PLUS_A')
            dx,info=bicgstab(A,rhs,M=LinearOperator(A.shape,ilu.solve),rtol=1e-9,maxiter=60)
            if not info and np.isfinite(dx).all():return dx*scale
        except RuntimeError:pass
        print('direct fallback',flush=True)
        return spsolve(A,rhs)*scale


