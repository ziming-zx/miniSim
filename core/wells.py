import numpy as np

G = 9.80665


def producer(w, p, mob, dm, floor, head=0., default_rate=None):
    """Positive surface withdrawals and derivative of the eliminated common BHP."""
    c = w.cells
    pc = p[c]-head
    if getattr(w,"shut",False):
        # A shut well has no wellbore equation. Report connected pressure only.
        return (np.zeros_like(mob[c]),np.zeros_like(dm[c]),np.zeros_like(mob[c]),
                np.zeros_like(mob[c]),np.average(pc,weights=w.wi),0.)
    mode, value = getattr(w,"control",None) or ("RATE",default_rate)
    margin = 0.
    bhp = value
    weight = w.wi*mob[c,0]
    if mode=="RATE":
        order = np.argsort(-pc)
        den = np.cumsum(weight[order])
        num = np.cumsum((weight*pc)[order])-value
        bhp = np.divide(num,den,out=np.zeros_like(den),where=den>0).max(initial=floor)
        margin = bhp-floor
    live = pc>bhp
    wi = (w.wi*live)[:,None]
    draw = (pc-bhp)[:,None]
    coef = wi*mob[c]
    q = coef*draw
    dq = (wi*draw)[:,:,None]*dm[c]
    dq[:,:,0] += coef
    grad = dq[:,0]/weight[live].sum() if margin>0 else np.zeros_like(dq[:,0])
    return q,dq,coef,grad,bhp,margin


class Well:
    def __init__(self, spec, grid, oil_density, options=None):
        self.name, self.kind, i, j, top, bottom, radius, self.target = spec
        if bottom < top or radius <= 0 or self.target < 0:
            raise ValueError(f"Invalid completion or target for {self.name}")
        self.cells = np.ravel_multi_index((i, j, np.arange(top, bottom+1)),
                                          grid.shape, order="F")
        dx, dy, dz = grid.size
        kx, ky = grid.perm[self.cells, :2].T
        a = np.sqrt(ky/kx)
        re = .28*np.sqrt(a*dx**2 + dy**2/a)/(np.sqrt(a)+1/np.sqrt(a))
        self.options = options
        if options and self.kind == "PROD" and options[1]:
            re = options[1]*np.sqrt(dx*dy/np.pi)
        dz = grid.thickness[self.cells]*grid.ntg
        if options and len(self.cells) != 1:
            raise ValueError("Combined rate and BHP controls require a single completion")
        if np.any(radius >= re):
            raise ValueError("Well radius exceeds Peaceman radius")
        self.wi = 2*np.pi*dz*np.sqrt(kx*ky)/np.log(re/radius)
        z = grid.depth[self.cells]
        self.gdz = G*(z-z[0])
        self.head = oil_density*G*(z-z[0])

    def scheduled(self,p,mob,dm,pvt):
        c = self.cells
        if self.kind=="PROD":
            q,dq,coef,grad,self.bhp,_ = producer(self,p,mob,dm,self.target,self.head)
            return -q,-dq,coef,grad
        phase = 2 if self.kind=="GINJ" else 1
        q,dq = np.zeros_like(mob[c]),np.zeros_like(dm[c])
        if self.shut:
            self.bhp = np.average(p[c],weights=self.wi)
            return q,dq,None,None
        mode,value = self.control or ("RATE",self.target)
        if self.options:
            limit,pi = self.options
            head,dhead,dlog = 0.,0.,0.
        else:
            # Fully flooded injection connection. Use injected phase PVT at cell pressure.
            (b,db),(mu,dmu),(rho,drho) = pvt
            if mob.shape[1]==2:
                visc = mu[phase]
                dlog = db[c,phase]/b[c,phase]
                dhead = self.gdz*drho[c,phase]
            else:
                visc = mu[c,phase]
                dlog = db[c,phase,0]/b[c,phase]+dmu[c,phase,0]/visc
                dhead = self.gdz*drho[c,phase,0]
            pi = self.wi/(visc*b[c,phase])
            head = self.gdz*rho[c,phase]
        if mode=="RATE":
            q[:,phase] = value*self.wi/self.wi.sum()
            self.bhp = np.average(p[c]-head+q[:,phase]/pi,weights=self.wi)
            if not self.options or self.bhp<=limit:
                return q,dq,None,None
            value = limit
        self.bhp = value
        draw = value+head-p[c]
        q[:,phase] = pi*np.maximum(draw,0.)
        dq[:,phase,0] = pi*(draw>0)*(dhead-1)-q[:,phase]*dlog
        return q,dq,None,None

    def rates(self, p, mob, dm):
        cells = self.cells
        if self.kind in ("INJ", "WINJ", "GINJ"):
            q = np.zeros_like(mob[cells])
            q[:, 2 if self.kind == "GINJ" else 1] = self.target*self.wi/self.wi.sum()
            dq = np.zeros_like(dm[cells])
            if self.options:
                limit, pi = self.options
                capacity = pi*(limit-p[cells[0]])
                if capacity < self.target:
                    q[0, 2 if self.kind=="GINJ" else 1] = max(0., capacity)
                    if capacity > 0:
                        dq[0, 2 if self.kind=="GINJ" else 1, 0] = -pi
                self.bhp = p[cells[0]] + q.sum()/pi
            return q, dq
        # Fixed reference oil gradient, BHP at first completion. No backflow.
        draw = p[cells] - (self.target + self.head)
        factor = -self.wi[:, None]*np.maximum(draw[:, None], 0)
        dq = factor[:, :, None]*dm[cells]
        dq[:, :, 0] -= (self.wi*(draw > 0))[:, None]*mob[cells]
        q = factor*mob[cells]
        self.bhp = self.target
        if self.options and -q[0, 0] > self.options[0]:
            # Eliminate BHP algebraically under a single-cell oil-rate constraint.
            target = self.options[0]
            c = cells[0]
            ratio = mob[c]/mob[c, 0]
            self.bhp = p[c]-target/(self.wi[0]*mob[c, 0])
            q[0] = -target*ratio
            dq[0] = -target*(dm[c]-ratio[:, None]*dm[c, 0])/mob[c, 0]
        return q, dq


def segment_head(depth,p,coef,rho,target):
    from . import accelerated
    n=len(depth)
    if n<1:
        raise ValueError("Empty completion string")
    if accelerated.lib:
        a=accelerated.buffers([depth,p,coef,rho],n,[1,1,3,3])
        a.extend((np.empty(n),np.empty(4*n)))
        accelerated.lib.segment_head(n,target,G,*(x.ctypes.data for x in a))
        return a[-2]
    dz=np.diff(depth)
    weight=coef.sum(1)
    local=(coef*rho).sum(1)/np.maximum(weight,1e-20)
    def gradient(density):
        return G*np.r_[0,np.cumsum(dz*density[1:])]
    head=gradient(local)
    for _ in range(30):
        eff=p-head
        order=np.argsort(-eff)
        bhp=np.max((np.cumsum((weight*eff)[order])-target)/
                   np.maximum(np.cumsum(weight[order]),1e-20))
        q=coef*np.maximum(eff-bhp,0)[:,None]
        stream=np.cumsum(q[::-1],axis=0)[::-1]
        mixed=np.divide((stream*rho).sum(1),stream.sum(1),
                        out=local.copy(),where=stream.sum(1)>1e-14)
        delta=gradient(mixed)-head
        head+=.35*delta
        if np.max(abs(delta))<1.:break

    return head
