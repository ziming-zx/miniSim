"""Load a compiled graph and integrate it with MiniSim's implicit black oil."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .schema import Case

if "." in __package__:
    from ..core.black_oil import BlackOil
    from ..core.fixed_csr import FixedCSR
    from ..core.simulator import simulate, LinearSolver
else:
    from core.black_oil import BlackOil
    from core.fixed_csr import FixedCSR
    from core.simulator import simulate, LinearSolver


class GraphModel(BlackOil):
    def __init__(self, case, a):
        case.validate()
        self.case = case
        self.events = case.well.events
        pv, z, tr = (np.asarray(a[k],float) for k in ("pv","depth","trans"))
        i,j = a["edge_index"]
        if (pv.ndim!=1 or z.shape!=pv.shape or tr.shape!=i.shape or
                not np.isfinite(np.r_[pv,z,tr]).all() or np.any(pv<=0) or np.any(tr<0)):
            raise ValueError("Invalid PORV, DEPTH or transmissibility")
        grid = SimpleNamespace(n=len(z),pv=pv,depth=z,edge_index=a["edge_index"],
                               cell_i=i,cell_j=j,dz=z[i]-z[j],transmissibility=tr)
        super().__init__(grid,dict(case.controls(),satnum=a["satnum"],
                                   scal_regions=case.scal_regions,wells=[]))
        self.initial[1::3][self.satnum==1] = case.sw_frac
        cells,wi = a["perfs"],np.asarray(a["wi"],float)
        if (not len(cells) or wi.shape!=cells.shape or np.any(wi<=0)
                or not np.all(np.isfinite(wi)) or np.any(self.satnum[cells]!=1)):
            raise ValueError("Invalid fracture completion or WI")
        self.wells = [SimpleNamespace(name="H1",kind="PROD",cells=cells,wi=wi)]
        self.layout = FixedCSR(grid,self.wells)

    def well_terms(self,p,pvt,mob,dm,residual,diag):
        # Solve sum WI*lambda_o*max(p-BHP,0)=surface oil target, subject to BHPmin.
        spec = self.case.well
        rates,block,self._well_linearization = self.controlled_producer(
            self.wells[0],p,pvt,mob,dm,residual,diag,spec.bhp_min,default_rate=spec.target_rate)
        return rates[None,:],[block]

    def update(self,x,dx):
        # A full rate-controlled step can overshoot the pressure limit, close
        # connections and oscillate between active sets. Cross just beyond the
        # predicted switch and relinearize with the actual BHP constraint.
        margin,gradient = self._well_linearization
        if margin>0:
            drop = -np.sum(gradient*dx.reshape(-1,3)[self.wells[0].cells])
            if drop>margin:
                dx = dx*(.05+.95*margin/drop)
        return super().update(x,dx)

    def report(self, states, rates, times, flags):
        out = super().report(states,rates,times,flags)
        out["bhp"] = rates[:,:,4]
        for k,region in enumerate(("matrix","fracture")):
            mask = self.satnum==k
            if mask.any():
                out[region+"_pressure"] = np.average(out["pressure"][:,mask],axis=1,
                                                     weights=self.grid.pv[mask])
        return out


class MatchedGraphModel(GraphModel):
    """Calibration only. Use precisely the knots supplied to IMEX."""
    def __init__(self,case,a):
        super().__init__(case,a)
        from .tables import matched_fluid,scal_samples
        self.fluid=matched_fluid(case)
        self.samples=np.array([scal_samples(r) for r in case.scal_regions])

    def flow(self,p,sat,ds):
        from .tables import sampled_kr
        _,_,phase_p,dphase_p=super().flow(p,sat,ds)
        kr,dk=sampled_kr(sat,ds,self.satnum,self.scal_regions,self.samples)
        return dk,kr,phase_p,dphase_p


def load(folder,matched_tables=False):
    folder = Path(folder)
    data = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    if data["format"]!="minisim.fracstudio.v1" or data["units"]!="SI":
        raise ValueError("Unsupported graph")
    with np.load(folder/"static.npz",allow_pickle=False) as a:
        cls=MatchedGraphModel if matched_tables else GraphModel
        return cls(Case.from_dict(data["constraints"]),dict(a))


def run(model,progress=None,solver=None):
    w = model.case.well
    cfg = dict(TMAX=w.duration,REPORT_DAYS=np.linspace(0,w.duration,w.report_steps+1)[1:],
               DT_INIT=w.dt_init,DT_MAX=w.dt_max,EXPORT_GNN=False,RESUME_AFTER_REPORT=True)
    if solver is None:
        solver = LinearSolver()
        solver.method = "direct"
    return simulate(model,cfg,solver=solver,tolerance=1e-8,progress=progress,max_iterations=18)
