"""Optional double-precision kernels. Use the portable SciPy path when unavailable."""
from pathlib import Path
import ctypes as ct
import os
import sys
import numpy as np

ptr=ct.c_void_p
try:
    # Windows PF_AVX2_INSTRUCTIONS_AVAILABLE. Avoid loading AVX2 code on older CPUs.
    if sys.platform=="win32" and not ct.windll.kernel32.IsProcessorFeaturePresent(40):
        raise OSError
    if os.getenv("MINISIM_PORTABLE")=="1":
        raise OSError
    lib=ct.CDLL(str(Path(__file__).with_name('fast.dll')))
    lib.solve_v2.argtypes=[ct.c_int]+[ptr]*6+[ct.c_double]+[ptr]*3+[ct.c_int]*4
    lib.solve_v2.restype=ct.c_int
    lib.faces_v2.argtypes=[ct.c_int]+[ptr]*16+[ct.c_int]
    lib.faces_v2.restype=None
    lib.pvt.argtypes=[ct.c_int]*4+[ptr]*19+[ct.c_int]
    lib.pvt.restype=ct.c_int
    lib.scale_system.argtypes=[ct.c_int]+[ptr]*8+[ct.c_int]*2
    lib.scale_system.restype=None
    lib.segment_head.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ptr]*6
    lib.stock3.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ptr]*10
    lib.mobility.argtypes=[ct.c_int]+[ptr]*8
    lib.segment_head.restype=lib.stock3.restype=lib.mobility.restype=None
except (OSError,AttributeError):
    lib=None

THREADS=max(1,min(16,int(os.environ.get("MINISIM_THREADS","1"))))
SPLIT=os.environ.get("MINISIM_SPLIT","1")=="1"
REUSE=os.environ.get("MINISIM_REUSE","0")=="1"


def blocksolve(J,r,free,stats=None,tol=1e-9):
    layout=getattr(J,'block_layout',None)
    if layout is None or J is not layout.J or J.data.size!=layout.slots.size:
        return None
    rhs=np.ascontiguousarray(r,dtype=np.float64)
    n=layout.ptr.size-1
    flags=np.zeros(n,np.uint8) if free is None else np.ascontiguousarray(free,dtype=np.uint8)
    if (J.shape!=(rhs.size,rhs.size) or rhs.size!=layout.nv*n or flags.size!=n
        or not J.data.flags.c_contiguous or J.data.dtype!=np.float64):
        raise ValueError("Inconsistent block system")
    x=np.empty_like(rhs)
    inputs=[layout.ptr,layout.col,J.data,rhs,flags,x]
    work=[layout.blocks,layout.lu,layout.diagonal]
    reuse=REUSE and layout.last_flags is not None and np.array_equal(flags,layout.last_flags)
    for cached in ([1,0] if reuse else [0]):
        status=lib.solve_v2(n,*(a.ctypes.data for a in inputs),tol,
                            *(a.ctypes.data for a in work),cached,THREADS,layout.nv,int(SPLIT and not REUSE))
        layout.last_flags=flags.copy() if REUSE and status>=0 and not cached else None
        if status>=0:
            if stats is not None:
                stats["linear_iterations"]+=status
                stats["reuse"]=stats.get("reuse",0)+cached
            return x
    return None


def buffers(fields,n,widths):
    packed=[np.ascontiguousarray(a,dtype=np.float64) for a in fields]
    if [a.size for a in packed]!=[n*k for k in widths]:
        raise ValueError("Inconsistent kernel dimensions")
    return packed


def stock(pv,cr,pr,p,sat,ds,b,db,rs,drs):
    n=len(p)
    a=buffers([pv,p,sat,ds,b,db,rs,drs],n,[1,1,3,9,3,9,1,3])
    a.extend((np.empty((n,3)),np.empty((n,3,3))))
    lib.stock3(n,cr,pr,*(x.ctypes.data for x in a))
    return a[-2],a[-1]


def mobility(kr,dk,b,db,mu,dmu):
    n=len(kr)
    a=buffers([kr,dk,b,db,mu,dmu],n,[3,9,3,9,3,9])
    a.extend((np.empty((n,3)),np.empty((n,3,3))))
    lib.mobility(n,*(x.ctypes.data for x in a))
    return a[-2],a[-1]
