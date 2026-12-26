"""Coarse SRV → conservative local refinement → two-continuum TPFA graph."""
from collections import defaultdict
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from .secondary import upscale


def normal_faces(dx, lgr):
    n = lgr.cells_i//2
    span = (dx-lgr.center_width)/2
    widths = np.full(n,span/n)
    if lgr.spacing == "logarithmic":
        powers = np.arange(1,n+1)
        ratio = brentq(lambda r: lgr.center_width*(r**powers).sum()-span,
                       0,1+span/lgr.center_width)
        widths = lgr.center_width*ratio**powers
    left = np.r_[0.,widths[::-1].cumsum()[:-1],span]
    return np.r_[left,dx-left[::-1]]


def faces(boxes,parents):
    # Opposite faces in a common plane. Match by positive overlap on both
    # transverse axes, including hanging faces on either side of an LGR.
    lo,hi = boxes.transpose(1,0,2)
    for a in range(3):
        left = defaultdict(list)
        for idx,x in enumerate(lo[:,a]):
            left[round(x,10),parents[idx,(a+1)%3],parents[idx,(a+2)%3]].append(idx)
        for i,x in enumerate(hi[:,a]):
            candidates = left.get((round(x,10),parents[i,(a+1)%3],parents[i,(a+2)%3]))
            if not candidates:
                continue
            j = np.asarray(candidates)
            extent = np.minimum(hi[i],hi[j])-np.maximum(lo[i],lo[j])
            b,c = (a+1)%3,(a+2)%3
            live = (extent[:,b]>1e-10)&(extent[:,c]>1e-10)
            for k,area in zip(j[live],extent[live,b]*extent[live,c]):
                yield i,k,a,area


def compile_graph(case):
    case.validate()
    b,m,l = case.box,case.main,case.lgr
    size = np.array(b.size,float)
    d = size/b.shape
    origin = np.array([0.,0.,b.top])
    mid = origin+size/2
    # Divide i into stage intervals, then place contiguous clusters at each center.
    groups = np.linspace(0,b.shape[0],m.n_stages+1).astype(int)
    columns = [int((start+stop-m.clusters_per_stage+1)//2)+j
               for start,stop in zip(groups,groups[1:]) for j in range(m.clusters_per_stage)]
    stages = (np.asarray(columns)+.5)*d[0]
    half = np.array([m.half_length,m.height/2])
    f0,f1 = mid[1:]-half,mid[1:]+half
    phi = np.zeros(b.shape)
    perm = np.zeros((*b.shape,3))
    areas,polys,labels = [],[],[]
    for name in ("natural","induced"):
        por,k,area,polygons = upscale(b,getattr(case,name),stages)
        phi += por
        perm += k
        areas.append(area)
        polys.extend(polygons)
        labels.extend([name]*len(polygons))

    def overlap(lo,hi):
        return np.maximum(0,np.minimum(hi[1:],f1)-np.maximum(lo[1:],f0)).prod()

    boxes,addresses,main_area,secondary_pv,secondary_kv = [],[],[],[],[]
    for ijk in np.ndindex(*b.shape):
        base = origin+d*ijk
        hit = ijk[0] in columns and overlap(base,base+d)>0
        fine = hit and m.method=="lgr"
        axes = ([normal_faces(d[0],l),np.linspace(0,d[1],l.cells_j+1),
                 np.linspace(0,d[2],l.cells_k+1)] if fine else [[0.,v] for v in d])
        first = len(boxes)
        for sub in product(*(range(len(axis)-1) for axis in axes)):
            lo = base+[axis[j] for axis,j in zip(axes,sub)]
            hi = base+[axis[j+1] for axis,j in zip(axes,sub)]
            v = (hi-lo).prod()
            central = hit and (not fine or sub[0]==l.cells_i//2)
            area = overlap(lo,hi) if central else 0.
            boxes.append([lo,hi])
            addresses.append((*ijk,*sub))
            main_area.append(area)
            secondary_pv.append(phi[ijk]*v)
            secondary_kv.append(perm[ijk]*v)
        if fine and 0<phi[ijk]<l.min_side_pore_fraction:
            # Redistribute pruned secondary storage and conductance by main area.
            ids = range(first,len(boxes))
            total = sum(main_area[i] for i in ids)
            for i in ids:
                v = d.prod()*main_area[i]/total
                secondary_pv[i] = phi[ijk]*v
                secondary_kv[i] = perm[ijk]*v

    boxes = np.asarray(boxes)
    addresses = np.asarray(addresses)
    width = boxes[:,1]-boxes[:,0]
    volume = width.prod(1)
    area = np.asarray(main_area)
    frac_pv = np.asarray(secondary_pv)+area*m.width_m*m.porosity
    if np.any(volume<=0) or np.any(frac_pv/volume+b.por_m>1):
        raise ValueError("Invalid cell volume or combined pore fraction")
    kf = (np.array(secondary_kv)+area[:,None]*m.kw*[0.,1.,1.])/volume[:,None]
    km = np.array([b.kx_m,b.ky_m,b.kz_m])
    n = len(boxes)
    km = np.broadcast_to(km,(n,3))
    if len(b.layer_k_scale):
        km = km*np.asarray(b.layer_k_scale)[addresses[:,2],None]
    active = np.flatnonzero(frac_pv>0)
    frac = np.full(n,-1,int)
    frac[active] = n+np.arange(len(active))
    host = np.r_[np.arange(n),active]
    satnum = np.r_[np.zeros(n,np.int32),np.ones(len(active),np.int32)]
    tags = np.full(len(host),"matrix",dtype="U16")
    tags[n:] = np.where(area[active]>0,"main_frac_lgr" if m.method=="lgr" else "main_frac_dpdk","srv_frac")
    pv = np.r_[volume*b.por_m,frac_pv[active]]
    depth = boxes[host,:,2].mean(1)
    edges,trans,kinds = [],[],[]
    for i,j,a,A in faces(boxes,addresses):
        def link(u,v,ki,kj,kind):
            if ki>0 and kj>0:
                edges.append((u,v))
                trans.append(2*A/(width[i,a]/ki+width[j,a]/kj))
                kinds.append(kind)
        link(i,j,km[i,a],km[j,a],"mm")
        if frac[i]>=0 and frac[j]>=0:
            link(frac[i],frac[j],kf[i,a],kf[j,a],"ff")
    shape_factor = 4*np.sum(km/np.square(b.block_lengths),axis=1)
    for i in active:
        edges.append((i,frac[i]))
        trans.append(volume[i]*shape_factor[i])
        kinds.append("mf")

    # Horizontal x-directed well, half-open ownership at y/z boundaries.
    perfs = np.flatnonzero((area>0) & np.all((boxes[:,0,1:]<=mid[1:]) &
                                              (mid[1:]<boxes[:,1,1:]),axis=1))
    if len(perfs)!=len(columns):
        raise ValueError("Expected one perforation per cluster")
    dx,dy,dz = width[perfs].T
    ky,kz = kf[perfs,1:].T
    r = np.sqrt(kz/ky)
    re = .28*np.sqrt(r*dy**2+dz**2/r)/(np.sqrt(r)+1/np.sqrt(r))
    if np.any(re<=case.well.radius):
        raise ValueError("Peaceman radius must exceed well radius")
    wi = 2*np.pi*dx*np.sqrt(ky*kz)/np.log(re/case.well.radius)
    static = dict(pv=pv,depth=depth,satnum=satnum,edge_index=np.asarray(edges).T.copy(),
                  trans=np.asarray(trans),edge_kind=np.array(kinds),perfs=frac[perfs],wi=wi,
                  permeability=np.vstack((km,kf[active])))
    geometry = dict(boxes=boxes[host],domain=tags,host=host,ijk_local=addresses[host],
                    main_area=area,main_kv=area*m.kw,secondary_pv=secondary_pv,
                    dfn_area=np.asarray(areas),dfn_polygons=np.asarray(polys,float).reshape(-1,4,3),
                    dfn_family=np.asarray(labels,dtype="U8"),cluster_x=stages,
                    trajectory=[[x,*mid[1:]] for x in (0.,size[0])],
                    perforations=frac[perfs],perf_xyz=[[x,*mid[1:]] for x in stages],
                    perf_ijk=addresses[perfs],peaceman_radius=re)
    return static,geometry


def build(case, folder):
    static,geometry = compile_graph(case)
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"static.npz",**static)
    from .deck import export
    export(folder,case,geometry)
    np.savez_compressed(folder/"geometry.npz",**{k:v for k,v in geometry.items()
                        if k not in ("dfn_polygons","dfn_family")})
    data = dict(format="minisim.fracstudio.v1",units="SI",index_base=0,
                constraints=asdict(case),nodes=len(static["pv"]),edges=len(static["trans"]))
    (folder/"manifest.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return folder
