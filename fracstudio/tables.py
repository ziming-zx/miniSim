"""Shared SI samples for the IMEX exporter and the optional matched-table MiniSim run."""
import numpy as np
if "." in __package__:
    from ..core.pvt import BranchedOilPVT,interpolate
else:
    from core.pvt import BranchedOilPVT,interpolate


def pvt_samples(c):
    p=c.controls()
    rs,pb,bo,mu=p["PVTO"].T
    pg,bg,mg=p["PVDG"].T
    axis=np.union1d(pb,pg)
    pts=np.arange(max(axis.min(),c.well.bhp_min-2e6),axis.max(),2e5)
    knots=np.unique(np.r_[axis,pts])
    bg_table=np.column_stack((knots,interpolate(knots,pg,bg)[0],interpolate(knots,pg,mg)[0]))
    saturated=np.column_stack((interpolate(knots,pb,rs)[0],knots,interpolate(knots,pb,bo)[0],
                               interpolate(knots,pb,mu)[0]))
    branches=[]
    for r,ref,b,m in p["PVTO"]:
        dp=np.arange(0,max(2e6,axis.max()-ref+2e6),1e6)
        absolute=np.column_stack((ref+dp,b*np.exp(-p["COMP_OIL"]*dp),m*np.exp(p["CMU"]*dp)))
        branches.append((r,absolute))
    return saturated,bg_table,branches


def scal_samples(r):
    e=np.linspace(0,1,201)
    return np.column_stack([r["k"+phase]*e**r["n"+phase] for phase in "owg"])


def matched_fluid(c):
    # Use the existing branched oil kernel with linear water and interpolation in Eg.
    oil,gas,branches=pvt_samples(c)
    fluid=BranchedOilPVT(dict(c.controls(),PVTO=oil,PVDG=gas,COMP_OIL=0.,CMU=0.,CVO=0.))
    fluid.branches=[(r,values-values[0]) for r,values in branches]
    return fluid


def sampled_kr(sat,ds,ids,regions,samples):
    # Both oil endpoints have the same curve in effective So, hence straight
    # equal-kr lines. The linear Pc curves are already exact in regional_flow.
    r=regions[ids,:3]
    span=1-r.sum(1)
    e=(sat-r[:,[1,0,2]])/span[:,None]
    x=e.clip(0.,1.)*200
    i=np.minimum(x.astype(int),199)
    phase=np.arange(3)
    low=samples[ids[:,None],i,phase]
    slope=samples[ids[:,None],i+1,phase]-low
    kr=low+(x-i)*slope
    dk=(200*slope*((e>=0)&(e<=1))/span[:,None])[:,:,None]*ds
    return kr,dk
