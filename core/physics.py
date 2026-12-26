import numpy as np
from scipy.sparse import coo_matrix
from .pvt import Fluid
from .fixed_csr import FixedCSR
from .rock_fluid import corey
from .wells import Well, G


class TwoPhase:
    n_vars = 2
    initial_phase_state = phase_state = None

    def scaling(self, x, dt):
        return np.repeat(dt/self.grid.pv, self.n_vars)


    def __init__(self, grid, c):
        self.grid = grid
        self.layout = FixedCSR(grid,nv=2)
        self.fluid = Fluid(c)
        self.params = c["COREY"]
        self.wells = [Well(w, grid, self.fluid.rho_ref[0]) for w in c["wells"]]
        self.initial = np.tile([c["PINIT"], c["SWINIT"]], grid.n)

    def update(self, x, dx):
        scale = min(1., .25/max(1e-12, np.max(abs(dx[1::2]))))
        y = x + scale*dx
        y[1::2] = y[1::2].clip(0, 1)
        return y

    def inventory(self, x):
        p, sw = x.reshape(-1, 2).T
        b = self.fluid.evaluate(p)[0]
        return self.grid.pv[:, None]*np.column_stack((1-sw, sw))/b

    def assemble(self, x, old, dt):
        # Array axes: cell (or face), phase, differentiated variable.
        grid = self.grid
        p, sw = x.reshape(-1, 2).T
        b, db, rho, drho = self.fluid.evaluate(p)
        kr, dkr = corey(sw, self.params)
        mob = kr/(self.fluid.mu*b)
        dm = np.stack((-mob*db/b, dkr/(self.fluid.mu*b)), axis=2)
        volume = grid.pv[:, None]/b
        stock = volume*np.column_stack((1-sw, sw))
        residual = (stock-old)/dt
        diag = np.stack((-stock*db/b, volume*[-1, 1]), axis=2)/dt
        rates = np.empty((len(self.wells), 2))
        coupling = []
        for k, well in enumerate(self.wells):
            block = 0.
            if hasattr(well,"control") and (well.shut or well.control or well.kind!="PROD"):
                q,dq,coef,grad = well.scheduled(p,mob,dm,((b,db),(self.fluid.mu,None),(rho,drho)))
                if coef is not None:
                    block = -np.outer(coef,grad)
            else:
                q, dq = well.rates(p, mob, dm)
            if getattr(well,"coupled",False):
                coupling.append(block)
            rates[k] = q.sum(axis=0)
            residual[well.cells] -= q
            diag[well.cells] -= dq

        i, j = grid.cell_i, grid.cell_j
        head = .5*G*grid.dz[:, None]
        if self.layout.native:
            self.layout.water_faces(grid,head,p,rho,drho,mob,dm,residual,diag)
            return residual.ravel(), self.layout.add_wells(coupling),rates
        potential = (p[i]-p[j])[:, None] - head*(rho[i]+rho[j])
        up = np.where(potential >= 0, i[:, None], j[:, None])
        phases = np.arange(2)
        conductance = grid.transmissibility[:, None]*mob[up, phases]
        flux = conductance*potential
        np.add.at(residual, i, flux)
        np.add.at(residual, j, -flux)

        def derivative(cells, sign):
            weight = grid.transmissibility[:, None]*potential*(up == cells[:, None])
            block = weight[:, :, None]*dm[cells]
            block[:, :, 0] += conductance*(sign - head*drho[cells])
            return block

        left, right = derivative(i, 1), derivative(j, -1)
        return residual.ravel(), self.layout.update(grid,diag,left,right,coupling), rates

    def report(self, states, rates, times, flags=None):
        oil = np.maximum(-rates[:, :, 0], 0)
        water = np.maximum(-rates[:, :, 1], 0)
        injection = np.maximum(rates[:, :, 1], 0)
        cut = np.divide(water, oil+water, out=np.zeros_like(oil), where=oil+water > 0)
        report = dict(pressure=states[:, ::self.n_vars], sw=states[:, 1::self.n_vars], water_cut=cut,
                      well_names=[w.name for w in self.wells],
                      well_types=[w.kind for w in self.wells],
                      well_cells=np.array([[w.cells[0], w.cells[-1]]
                                           for w in self.wells], dtype=int).reshape(-1, 2))
        for key, rate in zip(("oil", "water", "injection"), (oil, water, injection)):
            report[key+"_rate"] = rate
            report["cum_"+key] = np.cumsum(rate*np.diff(times, prepend=0)[:, None], axis=0)
        return report


def block_matrix(grid, diag, left, right):
    """Accumulate oriented face derivatives and assemble interleaved CSR."""
    nv = diag.shape[1]
    phases = np.arange(nv)
    i, j = grid.cell_i, grid.cell_j
    np.add.at(diag, i, left)
    np.add.at(diag, j, -right)
    cells = np.arange(grid.n)
    rows = nv*np.concatenate((cells, i, j))[:, None, None] + phases[:, None]
    cols = nv*np.concatenate((cells, j, i))[:, None, None] + phases
    rows, cols = np.broadcast_arrays(rows, cols)
    data = np.concatenate((diag, right, -left))
    jac = coo_matrix((data.ravel(), (rows.ravel(), cols.ravel())),
                     shape=(nv*grid.n, nv*grid.n)).tocsr()
    return jac
