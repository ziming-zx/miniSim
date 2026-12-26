"""Fully implicit black oil. Tensor axes are cell, phase/component, primary."""
import numpy as np
from .physics import TwoPhase
from .pvt import BlackOilPVT, interpolate
from .rock_fluid import stone, tabulated
from .wells import Well, G, producer
from .parser import BAR
from .fixed_csr import FixedCSR
from . import accelerated
from .scal import region_data, regional_flow


def components(phase, derivative, rs, drs):
    """Convert phase volumes to components using the oil carrier's Rs."""
    total, jac = phase.copy(), derivative.copy()
    total[:, 2] += rs*phase[:, 0]
    jac[:, 2] += rs[:, None]*derivative[:, 0] + phase[:, :1]*drs
    return total, jac


class BlackOil(TwoPhase):
    n_vars = 3
    variable_names = ["P", "Sw", "Sg_or_Rs"]
    component_names = ["oil", "water", "gas"]

    def __init__(self, grid, c):
        self.grid = grid
        self.satnum, self.scal_regions = region_data(grid, c)
        self.layout = FixedCSR(grid)
        self.fluid = BlackOilPVT(c)
        self.tables = c if "SWT" in c else None
        self.water, self.gas = c.get("COREY"), c.get("GAS_COREY")
        self.cr, self.pr = c.get("CPOR", 0.), c.get("PRPOR", 0.)
        self.wells = [Well(w, grid, self.fluid.density[0], c.get("well_options", {}).get(w[0])) for w in c["wells"]]
        p, sw, sg = c["PINIT"], c["SWINIT"], c.get("SGINIT", 0.)
        limit = self.fluid.saturated(p)[0]
        rs = c.get("RSINIT", limit)
        if sg < 0 or sw+sg > 1 or not 0 <= rs <= limit+1e-9 or (sg and abs(rs-limit)>1e-9):
            raise ValueError("Initial saturations or Rs inconsistent with bubble point")
        self.initial_phase_state = np.full(grid.n, sg > 0)
        self.phase_state = self.initial_phase_state
        self.initial = np.tile([p, sw, sg if sg else rs], grid.n)

        if "REFDEPTH" in c:
            # Hydrostatic oil column at constant Rs, no initial free gas.
            head = G*(grid.depth-c["REFDEPTH"])
            pressure = self.initial[::3]
            for _ in range(5):
                mid = .5*(p+pressure)
                rho = self.fluid.evaluate(mid, self.initial[2::3], self.phase_state)[4][0]
                pressure[:] = p+head*rho[:, 0]

    def properties(self, x):
        p, sw, third = x.reshape(-1, 3).T
        sg = np.where(self.phase_state, third, 0.)
        sat = np.column_stack((1-sw-sg, sw, sg))
        ds = np.zeros((len(p), 3, 3))
        ds[:, 1, 1] = 1
        ds[:, 2, 2] = self.phase_state
        ds[:, 0] = -ds[:, 1]-ds[:, 2]
        return sat, ds, self.fluid.evaluate(p, third, self.phase_state)

    def stock(self, p, sat, ds, pvt):
        (rs, drs), _, (b, db), _, _ = pvt
        if accelerated.lib:
            return accelerated.stock(self.grid.pv,self.cr,self.pr,p,sat,ds,b,db,rs,drs)
        v = (self.grid.pv*(1+self.cr*(p-self.pr)))[:, None]/b
        derivative = v[:, :, None]*(ds-(sat/b)[:, :, None]*db)
        derivative[:, :, 0] += self.cr*self.grid.pv[:, None]*sat/b
        return components(v*sat, derivative, rs, drs)

    def _matches(self,x):
        cached=getattr(self,"_last_assembly",None)
        return (cached is not None and np.array_equal(cached[0],x)
                and np.array_equal(cached[1],self.phase_state))

    def inventory(self,x):
        if self._matches(x):
            return self._last_assembly[3].copy()
        return self.stock(x[::3], *self.properties(x))[0]

    def scaling(self,x,dt):
        if self._matches(x):
            return (dt*self._last_assembly[2]/self.grid.pv[:,None]).ravel()
        b=self.fluid.evaluate(x[::3], x[2::3], self.phase_state)[2][0]
        return (dt*b/self.grid.pv[:,None]).ravel()


    def flow(self, p, sat, ds):
        if self.scal_regions is not None:
            return regional_flow(self.satnum, self.scal_regions, p, sat, ds, self.layout.native)
        if self.tables:
            kr, dw, dg = tabulated(sat[:, 1], sat[:, 2], self.tables)
        else:
            kr, dw, dg = stone(sat[:, 1], sat[:, 2], self.water, self.gas)
        dkr = dw[:, :, None]*ds[:, 1:2] + dg[:, :, None]*ds[:, 2:3]
        return dkr, kr, p[:, None], None

    def controlled_producer(self,w,p,pvt,mob,dm,residual,diag,floor,head=0.,default_rate=None):
        c = w.cells
        q,dq,coef,grad,bhp,margin = producer(w,p,mob,dm,floor,head,default_rate)
        rs,drs = pvt[0]
        total,jac = components(q,dq,rs[c],drs[c])
        residual[c] += total
        diag[c] += jac
        coef[:,2] += rs[c]*coef[:,0]
        rates = np.array([*(-total.sum(0)),-q[:,2].sum(),bhp])
        return rates,-np.outer(coef,grad),(margin,grad)

    def well_terms(self, p, pvt, mob, dm, residual, diag):
        rs, drs = pvt[0]
        rates = np.zeros((len(self.wells), 5))
        coupling = []
        for k, well in enumerate(self.wells):
            cells = well.cells
            scheduled = hasattr(well,"control")
            if scheduled and well.kind=="PROD" and (well.shut or well.control):
                rates[k],block,_ = self.controlled_producer(
                    well,p,pvt,mob,dm,residual,diag,well.target,well.head)
                if getattr(well,"coupled",False):
                    coupling.append(block)
                continue
            if getattr(well,"coupled",False):
                coupling.append(0.)
            if scheduled and well.kind!="PROD":
                q,dq,_,_ = well.scheduled(p,mob,dm,pvt[2:])
            else:
                q, dq = well.rates(p, mob, dm)
            rates[k, 4] = getattr(well, "bhp", 0.)
            rates[k, 3] = q[:, 2].sum()
            q, dq = components(q, dq, rs[cells], drs[cells])
            rates[k, :3] = q.sum(axis=0)
            residual[cells] -= q
            diag[cells] -= dq

        return rates, coupling

    def assemble(self, x, old, dt):
        grid = self.grid
        p = x[::3]
        # A newly accepted state is the next initial guess. Only cell properties
        # are reusable: the schedule, wells and time discretization may change.
        if not self._matches(x):
            sat, ds, pvt = self.properties(x)
            b,db=pvt[2]
            mu,dmu=pvt[3]
            stock, jac = self.stock(p,sat,ds,pvt)
            dkr,kr,press,dpress=self.flow(p,sat,ds)
            if accelerated.lib:
                mob,dm=accelerated.mobility(kr,dkr,b,db,mu,dmu)
            else:
                mob=kr/(mu*b)
                dm=dkr/(mu*b)[:,:,None]-mob[:,:,None]*(db/b[:,:,None]+dmu/mu[:,:,None])
            self._last_assembly=(x.copy(),self.phase_state.copy(),b,stock,
                                 jac,pvt,mob,dm,press.copy(),dpress)
        _,_,_,stock,jac,pvt,mob,dm,press,dpress=self._last_assembly
        rs,drs=pvt[0]
        rho,drho=pvt[4]
        residual=(stock-old)/dt
        diag=jac/dt
        rates, coupling = self.well_terms(p, pvt, mob, dm, residual, diag)
        i, j = grid.cell_i, grid.cell_j
        head = .5*G*grid.dz[:, None]
        if self.layout.native:
            if dpress is None:
                press=np.broadcast_to(press,rho.shape)
                dpress=self.layout.zeros
            jac=self.layout.assemble_faces(grid,head,press,dpress,rho,drho,mob,dm,rs,drs,
                                           residual,diag,coupling)
            return residual.ravel(),jac,rates
        potential = (press[i]-press[j]) - head*(rho[i]+rho[j])
        up = np.where(potential >= 0, i[:, None], j[:, None])
        oil = up[:, 0]
        conductance = grid.transmissibility[:, None]*mob[up, np.arange(3)]
        flux = conductance*potential

        def face(cells, sign):
            dp = -head[:, :, None]*drho[cells]
            dp[:, :, 0] += sign
            if dpress is not None:
                dp += sign*dpress[cells]
            weight = grid.transmissibility[:, None]*potential*(up == cells[:, None])
            df = conductance[:, :, None]*dp + weight[:, :, None]*dm[cells]
            return components(flux, df, rs[oil], drs[cells]*(cells == oil)[:, None])

        total, left = face(i, 1)
        _, right = face(j, -1)
        np.add.at(residual, i, total)
        np.add.at(residual, j, -total)
        return residual.ravel(), self.layout.update(grid,diag,left,right,coupling), rates

    def update(self, x, dx):
        free = self.phase_state
        dp, dw, du = dx.reshape(-1, 3).T
        factor = max(1., np.max(abs(dp))/(40*BAR), np.max(abs(dw))/.18,
                     np.max(abs(du)/np.where(free, .12, 25.)))
        y = x+dx/factor
        p, sw, u = y.reshape(-1, 3).T
        p[:] = np.maximum(p, BAR)
        sw[:] = sw.clip(0, 1)
        limit = self.fluid.saturated(p)[0]
        if np.any(limit < 0):
            raise ValueError("Negative saturated Rs. Extend PVTO to lower pressures")
        appear = ~free & (u > limit+1e-8)
        vanish = free & (u < -1e-10)
        u[appear] = 0.
        u[vanish] = limit[vanish]
        self.phase_state = (free | appear) & ~vanish
        u[:] = np.minimum(np.maximum(u, 0.), np.where(self.phase_state, 1-sw, limit))
        return y

    def report(self, states, rates, times, flags):
        out = super().report(states, rates, times)
        if self.tables:
            out["bhp"] = rates[:, :, 4]/BAR
        p, u = out["pressure"], states[:, 2::3]
        sg = np.where(flags, u, 0.)
        rs = np.where(flags, self.fluid.saturated(p)[0], u)
        out.update(sg=sg, so=1-out["sw"]-sg, rs=rs, phase_state=flags,
                   pb=interpolate(rs, self.fluid.rs, self.fluid.pb)[0])
        for key, q in (("gas", -rates[:, :, 2]), ("free_gas", -rates[:, :, 3]),
                       ("gas_injection", rates[:, :, 2])):
            rate = np.maximum(q, 0.)
            out[key+"_rate"] = rate
            out["cum_"+key] = np.cumsum(rate*np.diff(times, prepend=0)[:, None], axis=0)
        oil = out["oil_rate"]
        out["gor"] = np.divide(out["gas_rate"], oil, out=np.zeros_like(oil), where=oil>0)
        return out
