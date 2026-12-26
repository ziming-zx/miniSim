"""Parallel +I laterals. Distances in metres; landing layers are one-based."""
from dataclasses import dataclass, replace
import re
import numpy as np


@dataclass
class Lateral:
    name: str
    start: float
    end: float
    y: float
    z: float
    control: object
    fractures: list   # (parent I, actual Main parameters)


def parallel(count, spacing, box, *, start=0., length=None, layer=None):
    if type(count) is not int or count < 1 or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Expected a positive well count and spacing")
    return [dict(name=f"H{i+1}", x_start=start,
                 length=box.size[0]-start if length is None else length,
                 y=box.size[1]/2+(i-(count-1)/2)*spacing,
                 layer=(box.shape[2]+1)//2 if layer is None else layer)
            for i in range(count)]


def resolve(case):
    b, m = case.box, case.main
    nx, _, nz = b.shape
    X,Y,Z = b.size
    dx = X/nx
    if not case.wells:
        # Exact legacy layout, including even layer counts.
        groups = np.linspace(0,nx,m.n_stages+1).astype(int)
        cols = [(a+b-m.clusters_per_stage+1)//2+j
                for a,b in zip(groups,groups[1:]) for j in range(m.clusters_per_stage)]
        return [Lateral("H1",0.,X,Y/2,b.top+Z/2,case.well,[(int(i),m) for i in cols])]
    if not isinstance(case.wells,list):
        raise ValueError("wells must be an array")
    required = {"name","x_start","length","y","layer"}
    controls = {"radius","bhp_min","target_rate"}
    optional = controls | {"active","main","stage_spacing","cluster_spacing","seed",
                           "length_variation","conductivity_variation"}
    names, pad = set(), []
    for spec in case.wells:
        if not isinstance(spec,dict) or not required<=spec.keys() or spec.keys()-required-optional:
            raise ValueError("Each well requires name, x_start, length, y, layer and known fields only")
        name = spec["name"]
        if (not isinstance(name,str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,15}",name)
                or name.upper() in names or type(spec.get("active",True)) is not bool):
            raise ValueError(f"Invalid or duplicate well name / active flag: {name}")
        names.add(name.upper())
        overrides = spec.get("main",{})
        if not isinstance(overrides,dict) or set(overrides)-set(vars(m)) or "method" in overrides:
            raise ValueError(f"{name}: override main properties, not the grid method")
        for k,v in list(spec.items())+list(overrides.items()):
            if k in ("main","active","name") or (k=="conductivity" and v is None):
                continue
            if type(v) not in (int,float) or not np.isfinite(v):
                raise ValueError(f"{name}: invalid {k}")
        if not spec.get("active",True):
            continue
        x,y,k,L = (spec[a] for a in ("x_start","y","layer","length"))
        if not (type(k) is int and 1<=k<=nz and 0<y<Y and 0<=x<x+L<=X+1e-9):
            raise ValueError(f"{name}: lateral must fit the grid; layer is 1-based")
        z = b.top+(k-.5)*Z/nz
        for prev in pad:
            if (prev.y==y and prev.z==z and max(x,prev.start)<=min(x+L,prev.end)):
                raise ValueError(f"{name} and {prev.name}: coincident laterals")
        w = replace(case.well,**{key:spec[key] for key in controls if key in spec})
        f = replace(m,**overrides)
        ns,nc = f.n_stages,f.clusters_per_stage
        if (any(type(n) is not int or n<1 for n in (ns,nc)) or ns*nc>nx or
                not 1e5<=w.bhp_min<case.pvt["PINIT"] or not 0<f.porosity<=1 or
                min(w.radius,w.target_rate,f.height,f.kw,f.kf_mD,f.width_m,f.half_length)<=0 or
                (m.method=="lgr" and f.width_m>case.lgr.center_width)):
            raise ValueError(f"{name}: invalid fracture dimensions, counts or controls")
        ds,dc = spec.get("stage_spacing",L/ns),spec.get("cluster_spacing",dx)
        seed = spec.get("seed",len(pad))
        lv,cv = spec.get("length_variation",0),spec.get("conductivity_variation",0)
        if (min(ds,dc)<=0 or type(seed) is not int or seed<0 or not 0<=lv<1 or not 0<=cv<1
                or (ns>1 and ds<=(nc-1)*dc)):
            raise ValueError(f"{name}: invalid spacing, seed or variation")
        rng = np.random.default_rng(seed)
        fractures,used = [],set()
        for stage in range(ns):
            center = x+L/2+(stage-(ns-1)/2)*ds
            for j in range(nc):
                pos = center+(j-(nc-1)/2)*dc
                col = int(np.floor(pos/dx+1e-10))
                if (not x<=pos<x+L or not 0<=col<nx or not x<=(col+.5)*dx<=x+L
                        or col in used):
                    raise ValueError(f"{name}: cluster outside lateral or repeated I column; increase spacing or refine I")
                used.add(col)
                actual = replace(f,half_length=f.half_length*rng.uniform(1-lv,1+lv),
                                 conductivity=f.kw*rng.uniform(1-cv,1+cv))
                if (actual.half_length>min(y,Y-y)+1e-9 or
                        f.height/2>min(z-b.top,b.top+Z-z)+1e-9):
                    raise ValueError(f"{name}: fracture exceeds Y or Z extent")
                fractures.append((col,actual))
        pad.append(Lateral(name,x,x+L,y,z,w,fractures))
    if not pad:
        raise ValueError("At least one well must be active")
    return pad
