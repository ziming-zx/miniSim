"""Summarize a miniSim CLI archive without loading 3D histories."""
import argparse
import json
import numpy as np

def check(path, days=None, limit=None):
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if "property_keys" in keys:
            scale = 1.
        elif "matrix_pressure" in keys or "fracture_pressure" in keys:
            scale = 86400.
        else:
            raise ValueError("Unrecognized archive units. Supply a miniSim CLI result.")
        t = z["times"] / scale
        if t.ndim != 1 or len(t)<2 or t[0]!=0 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError("Invalid accepted time grid")
        if days is not None and not np.isclose(t[-1],days,rtol=1e-10,atol=1e-10):
            raise ValueError(f"Expected day {days}, reached {t[-1]}")
        out = dict(end_day=float(t[-1]), steps=len(t)-1, cumulative_sm3={})
        for k in ("solves","rejected","runtime","linear_solver","linear_iterations","fallback"):
            if k in keys:
                out[k] = z[k].item()
        if "residual" in keys:
            residual=z["residual"]
            if not np.isfinite(residual).all():
                raise ValueError("Non-finite residual")
            out["max_residual"]=float(np.max(abs(residual)))
        phases=["oil","water"]+(["gas"] if "gas_rate" in keys else [])
        shut=z["well_control"]=="SHUT" if "well_control" in keys else None
        for k in phases+["injection","gas_injection","free_gas"]:
            if k not in phases and k+"_rate" not in keys:
                continue
            q=z[k+"_rate"]*scale
            cum=z["cum_"+k]
            if q.ndim!=2 or q.shape!=cum.shape or len(q)!=len(t) or not np.isfinite(q).all() or not np.isfinite(cum).all():
                raise ValueError(f"Invalid {k} history")
            if shut is not None and np.any(q[shut]!=0):
                raise ValueError(f"{k} flow during shut-in")
            integral=np.cumsum(q*np.diff(t,prepend=0)[:,None],axis=0)
            np.testing.assert_allclose(cum,integral,rtol=1e-8,atol=1e-8,err_msg=k)
            out["cumulative_sm3"][k]=float(cum[-1].sum())
        out["reported_balance_peak"]=None
        if "balance_peak" in keys:
            peak=z["balance_peak"]
            if peak.shape!=(len(phases),) or not np.isfinite(peak).all() or np.any(peak<0):
                raise ValueError("Invalid component peaks")
            out["reported_balance_peak"]=dict(zip(phases,peak.tolist()))
        if limit is not None and ("balance_peak" not in keys or not max(peak)<limit):
            raise ValueError(f"Balance missing or above strict bound {limit}: {out['reported_balance_peak']}")
        return out

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--days",type=float)
    parser.add_argument("--balance",type=float)
    args=parser.parse_args()
    print(json.dumps(check(args.archive,args.days,args.balance),indent=2,allow_nan=False))
