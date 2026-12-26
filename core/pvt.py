import numpy as np
from . import accelerated


class Fluid:
    def __init__(self, c):
        self.pref = c["PREF"]
        self.mu, self.rho_ref, self.comp = [
            np.array([c[key+"_OIL"], c[key+"_WATER"]])
            for key in ("VISC", "DENSITY", "COMP")]

    def evaluate(self, p):
        b = np.exp(-self.comp * (p[:, None] - self.pref))
        rho = self.rho_ref / b
        return b, -self.comp*b, rho, self.comp*rho


def interpolate(x, axis, values):
    """Linear segments, including continuation of the two end slopes."""
    i = np.searchsorted(axis, x, side="right").clip(1, len(axis)-1)
    slope = (values[i]-values[i-1])/(axis[i]-axis[i-1])
    return values[i-1]+slope*(x-axis[i-1]), slope


class BlackOilPVT:
    def __init__(self, c):
        self.rs, self.pb, self.bo, self.mo = c["PVTO"].T
        self.pg, self.bg, self.mg = c["PVDG"].T
        self.pref, self.bw, self.cw, self.mw = c["PVTW"]
        self.density = c["DENSITY"]
        self.cvo = c.get("CVO")
        self.co, self.cmu = c["COMP_OIL"], c["CMU"]
        if min(self.bw, self.mw, *self.density, *self.bo, *self.mo, *self.bg, *self.mg) <= 0:
            raise ValueError("Require positive B, viscosity and standard density")
        if min(self.co, self.cw, self.rs[0]) < 0:
            raise ValueError("Negative compressibility or solution ratio")
        for axis in (self.rs, self.pb, self.pg):
            if len(axis) < 2 or np.any(np.diff(axis) <= 0):
                raise ValueError("PVTO Rs, Pb and PVDG pressure must increase strictly")

    def saturated(self, p):
        return interpolate(p, self.pb, self.rs)

    def _tables(self):
        oil=np.column_stack((self.rs,self.pb,self.bo,self.mo)).astype(float)
        gas=np.column_stack((self.pg,self.bg,self.mg)).astype(float)
        branches=getattr(self,"branches",[])
        br=np.array([r for r,_ in branches],dtype=float)
        offsets=np.cumsum([0]+[len(t) for _,t in branches],dtype=np.int32)
        inc=np.vstack([t for _,t in branches]).astype(float) if branches else np.empty((0,3))
        if len(br)==1 or inc.shape[1]!=3 or np.any(np.diff(offsets)<2):
            raise ValueError("Invalid undersaturated oil tables")
        cfg=np.array([self.pref,self.bw,self.cw,self.mw,self.co,self.cmu,self.cvo or 0.,
                      0.,0.,self.cvo is not None,*self.density],dtype=float)
        if len(cfg)!=13:
            raise ValueError("Expected three surface densities")
        return tuple(np.ascontiguousarray(t) for t in (oil,gas,br,offsets,inc,cfg))

    def evaluate(self,p,third,free):
        if accelerated.lib is None:
            return self._numpy(p,third,free)
        if not hasattr(self,"_packed"):
            self._packed=self._tables()
        oil,gas,br,*_=self._packed
        n=len(p)
        state=[np.ascontiguousarray(x,dtype=t) for x,t in zip((p,third,free),(float,float,np.uint8))]
        if any(x.shape!=(n,) for x in state):
            raise ValueError("Expected one pressure, phase variable and flag per cell")
        data=tuple((np.empty(shape),np.zeros((*shape,3))) for shape in [(n,)]*2+[(n,3)]*3)
        arrays=(*self._packed,*state,*(a for pair in data for a in pair))
        valid=accelerated.lib.pvt(n,len(oil),len(gas),len(br),
            *(a.ctypes.data for a in arrays),accelerated.THREADS if n>=10000 else 1)
        if not valid:
            raise ValueError("Nonpositive fluid property. Check pressure and PVT table range")
        return data

    def _numpy(self, p, third, free):
        """Return property, gradient pairs. Last gradient axis is P, Sw, Sg/Rs."""
        ep, _, et = np.eye(3)
        limit, slope = self.saturated(p)
        rs = np.where(free, limit, third)
        drs = np.where(free[:, None], slope[:, None]*ep, et)
        pb, inverse = interpolate(rs, self.rs, self.pb)
        dpb = inverse[:, None]*drs

        def oil(table, coef):
            sat, grad = interpolate(pb, self.pb, table)
            factor = np.exp(coef*(p-pb))
            value = sat*factor
            derivative = (grad*factor)[:, None]*dpb + coef*value[:, None]*(ep-dpb)
            return value, derivative

        bo, dbo = oil(self.bo, -self.co)
        mo, dmo = oil(self.mo, self.cmu)
        bg, dbg = interpolate(p, self.pg, self.bg)
        mg, dmg = interpolate(p, self.pg, self.mg)
        bw = self.bw*np.exp(-self.cw*(p-self.pref))
        dbw = -self.cw*bw
        if self.cvo is not None:
            # FIELD-style tables interpolate gas expansion and use linear slopes.
            eg, deg = interpolate(p, self.pg, 1/self.bg)
            bg, dbg = 1/eg, -deg/eg**2
            bo0, dbo0 = interpolate(pb, self.pb, self.bo)
            mo0, dmo0 = interpolate(pb, self.pb, self.mo)
            factor = 1-self.co*(p-pb)
            bo = bo0*factor
            dbo = (dbo0*factor)[:, None]*dpb - (bo0*self.co)[:, None]*(ep-dpb)
            mo = mo0+self.cvo*(p-pb)
            dmo = dmo0[:, None]*dpb+self.cvo*(ep-dpb)
            bw = self.bw*(1-self.cw*(p-self.pref))
            dbw = np.full_like(p, -self.bw*self.cw)
        b = np.column_stack((bo, bw, bg))
        mu = np.column_stack((mo, np.full_like(p, self.mw), mg))
        if np.any(b <= 0) or np.any(mu <= 0):
            raise ValueError("Nonpositive fluid property. Check pressure and PVT table range")
        db = np.stack((dbo, dbw[:, None]*ep, dbg[:, None]*ep), axis=1)
        dm = np.stack((dmo, np.zeros_like(dmo), dmg[:, None]*ep), axis=1)
        rho = self.density/b
        rho[:, 0] += rs*self.density[2]/bo
        drho = -(rho/b)[:, :, None]*db
        drho[:, 0] += (self.density[2]/bo)[:, None]*drs
        return (rs, drs), (pb, dpb), (b, db), (mu, dm), (rho, drho)


class BranchedOilPVT(BlackOilPVT):
    def _numpy(self,p,u,free):
        data=super()._numpy(p,u,free)
        (rs,drs),(pb,dpb),(b,db),(mu,dm),(rho,drho)=data
        # Interpolate undersaturated increments at equal pressure above Pb.
        axis=np.array([r for r,t in self.branches])
        j=np.searchsorted(axis,rs).clip(1,len(axis)-1)
        inv=1/(axis[j]-axis[j-1])
        f=(rs-axis[j-1])*inv
        for col,v,dv in [(1,b,db),(2,mu,dm)]:
            increments,slopes=map(np.array,zip(*(interpolate(p-pb,t[:,0],t[:,col]) for r,t in self.branches)))
            idx=np.arange(len(p))
            l,h=increments[j-1,idx],increments[j,idx]
            g=(1-f)*slopes[j-1,idx]+f*slopes[j,idx]
            v[:,0]+=l+f*(h-l)
            dv[:,0]+=((h-l)*inv)[:,None]*drs+g[:,None]*([1,0,0]-dpb)
        rho[:,0]=(self.density[0]+rs*self.density[2])/b[:,0]
        drho[:,0]=(self.density[2]*drs-rho[:,:1]*db[:,0])/b[:,:1]
        return data


