"""Restarted right-preconditioned flexible GMRES for real systems."""
from math import hypot
import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dgemv
from scipy.sparse.linalg import aslinearoperator


def fgmres(A, b, preconditioner=None, *, restart=30, rtol=1e-4, max_iter=100,
           x0=None, callback=None, residual_out=None, apply_into=None):
    """Return (x, info). Zero info means the true relative residual passed.

    Projected residuals go to callback. A variable M(v) is permitted.
    Optional apply_into(v, out) writes Z directly and must not change v.
    residual_out receives the actual final relative residual, never the estimate.
    """
    op = aslinearoperator(A)
    b = np.asarray(b, dtype=float)
    n = b.size
    if op.shape != (n,n) or b.shape != (n,) or min(restart,max_iter)<1 or rtol<0:
        raise ValueError("Invalid system or iteration parameters")
    norm = np.linalg.norm
    scale = norm(b)
    if not scale:
        if residual_out is not None:
            residual_out.append(0.)
        return np.zeros_like(b), 0
    x = np.zeros_like(b) if x0 is None else np.array(x0,dtype=float,copy=True)
    if x.shape != b.shape:
        raise ValueError("Expected a vector initial guess")
    M = preconditioner if preconditioner is not None else lambda v: v
    m = min(n,restart,max_iter)
    V = np.empty((m+1,n))
    Z = np.empty((m,n))
    R = np.empty((m,m))
    c,s,g = np.empty(m),np.empty(m),np.empty(m+1)
    r = b if x0 is None else b-op.matvec(x)
    total = 0
    final = scale if x0 is None else norm(r)
    while final>rtol*scale and total<max_iter:
        g[0] = final
        np.divide(r,g[0],out=V[0])
        for j in range(min(m,max_iter-total)):
            k = j+1
            if apply_into is not None:
                z = Z[j]
                apply_into(V[j], z)
            else:
                z = np.asarray(M(V[j].copy()))
            if z.shape != b.shape or not np.isfinite(z).all():
                raise ValueError("Invalid preconditioner output")
            if apply_into is None:
                Z[j] = z
            w = np.asarray(op.matvec(Z[j]),dtype=float)
            if not w.flags.writeable or np.may_share_memory(w,Z):
                w = w.copy()
            initial = norm(w)
            # DGKS selective reorthogonalization. V[:k].T is Fortran contiguous.
            h = V[:k]@w
            w = dgemv(-1.,V[:k].T,h,beta=1.,y=w,overwrite_y=1)
            beta = norm(w)
            if beta < .717*initial:
                correction = V[:k]@w
                h += correction
                w = dgemv(-1.,V[:k].T,correction,beta=1.,y=w,overwrite_y=1)
                beta = norm(w)
            for i in range(j):
                a,d = h[i],h[i+1]
                h[i],h[i+1] = c[i]*a+s[i]*d, c[i]*d-s[i]*a
            rho = hypot(h[j],beta)
            total += 1
            if rho == 0:
                if callback is not None:
                    callback(abs(g[j])/scale)
                if residual_out is not None:
                    residual_out.append(norm(r)/scale)
                return x,total
            c[j],s[j] = h[j]/rho,beta/rho
            h[j] = rho
            R[:k,j] = h
            g[j],g[k] = c[j]*g[j],-s[j]*g[j]
            estimate = abs(g[k])/scale
            if callback is not None:
                callback(estimate)
            breakdown = beta <= np.finfo(float).eps*initial
            if breakdown or estimate<=rtol:
                break
            np.divide(w,beta,out=V[k])
        y = solve_triangular(R[:k,:k],g[:k],check_finite=False)
        x += y@Z[:k]
        r = b-op.matvec(x)
        final = norm(r)
        if breakdown:
            break
    if residual_out is not None:
        residual_out.append(final/scale)
    return x, 0 if final<=rtol*scale else total
