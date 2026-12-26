"""Clip vertical rectangles to the box and integrate them on coarse cells."""
import numpy as np


def upscale(box, spec, stages, footprints=None):
    shape, size = box.shape, np.array(box.size,float)
    d = size/shape
    volume = d.prod()
    area = np.zeros(shape)
    tensor = np.zeros((*shape,3))
    polygons = []
    if spec.mode == "simple":
        return (np.full(shape,spec.pore_fraction,float), np.full_like(tensor,spec.permeability),
                area, polygons)

    rng = np.random.default_rng(spec.seed)
    planes = [np.linspace(0,L,n+1) for n,L in zip(shape,size)]
    for _ in range(spec.count):
        center = size*rng.random(3)
        if spec.falloff_m:
            # Truncated two-sided exponential distance from a cluster plane.
            i = rng.integers(len(stages))
            x = stages[i]
            if footprints is not None:
                centers, half = footprints
                center[1:] = centers[i]-[0,box.top]+rng.uniform(-1,1,2)*half[i]
            bounds = np.array([-x,size[0]-x])
            u = -np.expm1(-abs(bounds)/spec.falloff_m)
            sign = -1 if rng.random()*u.sum()<u[0] else 1
            center[0] = x-sign*spec.falloff_m*np.log1p(-rng.random()*u[int(sign>0)])
        theta = rng.random()*np.pi
        unit = np.array([np.cos(theta),np.sin(theta)])
        lo,hi = -spec.length/2,spec.length/2
        cuts = []
        for a in range(2):
            if abs(unit[a])>1e-15:
                ts = (planes[a]-center[a])/unit[a]
                lo,hi = max(lo,ts.min()),min(hi,ts.max())
                cuts.extend(ts)
        z0,z1 = max(0.,center[2]-spec.height/2),min(size[2],center[2]+spec.height/2)
        start,stop = center[:2]+lo*unit,center[:2]+hi*unit
        polygons.append([[*v,z+box.top] for v,z in ((start,z0),(stop,z0),(stop,z1),(start,z1))])
        heights = np.maximum(0,np.minimum(z1,planes[2][1:])-np.maximum(z0,planes[2][:-1]))
        t = np.unique([lo,hi,*[v for v in cuts if lo<v<hi]])
        for a,b in zip(t,t[1:]):
            i,j = np.floor((center[:2]+.5*(a+b)*unit)/d[:2]).astype(int).clip(0,np.array(shape[:2])-1)
            piece = (b-a)*heights
            area[i,j] += piece
            tensor[i,j] += piece[:,None]*np.r_[unit**2,1.]

    # Pool sub-threshold pieces into the nearest retained parent, including
    # their original directional conductance. No artificial permeability floor.
    tiny = (area>0) & (area*spec.aperture < volume*spec.min_dfn_pore_fraction)
    keep = np.argwhere((area>0) & ~tiny)
    if not len(keep):
        raise ValueError("DFN threshold would remove all active parents")
    for idx in np.argwhere(tiny):
        dst = tuple(keep[np.argmin((((keep-idx)*d)**2).sum(1))])
        src = tuple(idx)
        area[dst] += area[src]
        tensor[dst] += tensor[src]
        area[src] = tensor[src] = 0
    return (area*spec.aperture/volume, tensor*(spec.k_plane*spec.aperture/volume),
            area, polygons)
