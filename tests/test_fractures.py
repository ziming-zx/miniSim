import unittest
import numpy as np
from fracstudio.checks import balance
from fracstudio.schema import Case, DAY
from fracstudio.builder import compile_graph
from fracstudio.model import GraphModel, run
from core import accelerated

def small():
    return Case.from_dict(dict(box=dict(shape=[3,1,1],size=[54.,14.,6.]),
                              main=dict(n_stages=1,half_length=7.,height=6.),
                              well=dict(duration=.1*DAY,report_steps=1)))


class Physics(unittest.TestCase):
    def test_high_contrast(self):
        c = small()
        c.main.method = "lgr"
        c.box.shape = (3,3,3)
        c.box.size = (54.,42.,18.)
        c.main.half_length = 21.
        c.main.height = 18.
        c.box.ky_m /= 40
        c.well.duration = DAY
        a,_ = compile_graph(c)
        self.assertGreater(a["trans"].max()/a["trans"].min(),1e8)
        m = GraphModel(c,a)
        o = run(m)
        self.assertEqual(o["rejected"],0)
        self.assertGreater(o["sg"].max(),0)
        self.assertLess(np.max(balance(m,o)),1e-7)
        self.assertTrue(np.all(o["bhp"]>=c.well.bhp_min))
        self.assertTrue(np.all(o["oil_rate"]<=c.well.target_rate*(1+1e-10)))

    def test_mixed_modes_and_seed(self):
        c = Case.from_dict(dict(main=dict(method="lgr",clusters_per_stage=2),
                                induced=dict(mode="dfn",count=25,seed=13)))
        a,g = compile_graph(c)
        b,h = compile_graph(c)
        np.testing.assert_array_equal(a["trans"],b["trans"])
        np.testing.assert_array_equal(g["dfn_polygons"],h["dfn_polygons"])
        self.assertEqual(len(a["perfs"]),6)
        self.assertTrue(np.all(g["dfn_family"]=="induced"))
        # For full-area center cells the transverse permeability increment
        # must be kw / center_width even in a mixed SRV.
        c.main.conductivity = 2*c.main.kw
        twice,_ = compile_graph(c)
        diff = twice["permeability"]-a["permeability"]
        perf = a["perfs"]
        np.testing.assert_allclose(diff[perf,1:],c.main.kw/2/c.lgr.center_width,
                                   rtol=1e-12,atol=0)
        np.testing.assert_array_equal(diff[:,0],0)

    def test_decoupled(self):
        case = small()
        a,_ = compile_graph(case)
        a["trans"][a["edge_kind"]=="mf"] = 0
        m = GraphModel(case,a)
        o = run(m)
        mat = m.satnum==0
        for key,value in [("pressure",24e6),("sw",.24),("sg",0.),("rs",100.)]:
            np.testing.assert_allclose(o[key][:,mat],value,rtol=2e-15,atol=1e-15)
        self.assertGreater(o["cum_oil"][-1,0],0.)
        self.assertLess(o["pressure"][-1,~mat].min(),20e6)

    def test_equivalence(self):
        # Two equal blocks, x conductance split 70/30, completion in block 0 only.
        c = small()
        c.scal_regions[0] = c.scal_regions[1]
        c.sw_frac = c.pvt["SWINIT"]
        c.well.dt_init = c.well.dt_max = .025*DAY
        c.well.target_rate = 100/DAY
        def solve(split):
            a = dict(pv=np.array([70.,70.,30.,30.] if split else [100.,100.]),
                     satnum=np.array([0,0,1,1] if split else [1,1]),
                     edge_index=np.array([[0,1],[2,3],[0,2],[1,3]] if split else [[0,1]]).T,
                     trans=np.array([7e-16,3e-16,1e-10,1e-10] if split else [1e-15]),
                     wi=np.array([2e-16]),perfs=np.array([2 if split else 0]))
            a["depth"] = np.full(len(a["pv"]),2400.)
            o = run(GraphModel(c,a))
            return o,np.average(o["pressure"],axis=1,weights=a["pv"])
        ref,p = solve(False)
        dual,q = solve(True)
        np.testing.assert_allclose(q,p,rtol=2e-7)
        for name in ("oil","gas","water"):
            np.testing.assert_allclose(ref["cum_"+name],dual["cum_"+name],rtol=2e-5)

    def test_conservation(self):
        for method in ("dpdk","lgr"):
            for mode in ("simple","dfn"):
                c = Case()
                c.main.method = method
                c.natural.mode = c.induced.mode = mode
                c.lgr.cells_j = 3
                c.lgr.cells_k = 2
                a,g = compile_graph(c)
                m = GraphModel(c,a)
                b,h = c.box,c.main
                v = np.prod(b.size)
                area = h.n_stages*h.clusters_per_stage*2*h.half_length*h.height
                self.assertAlmostEqual(g["main_area"].sum(),area)
                np.testing.assert_allclose(g["main_kv"].sum(),h.kw*area,atol=0,rtol=1e-12)
                second = 0.
                for k,s in enumerate((c.natural,c.induced)):
                    if mode=="simple":
                        second += v*s.pore_fraction
                    else:
                        p = g["dfn_polygons"][g["dfn_family"]==("natural","induced")[k]]
                        A = np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,3]-p[:,0]),axis=1).sum()
                        np.testing.assert_allclose(A,g["dfn_area"][k].sum(),rtol=2e-13)
                        second += A*s.aperture
                mv,fv = v*b.por_m,second+area*h.width_m*h.porosity
                np.testing.assert_allclose([m.grid.pv[m.satnum==r].sum() for r in (0,1)],
                                           [mv,fv],rtol=1e-12)
                # Initial Rs=100 is exactly the third saturated oil row.
                bo = 1.255*np.exp(-1.2e-9*4e6)
                bw = 1.02*np.exp(-4e-10*4e6)
                oil = (.76*mv+.92*fv)/bo
                water = (.24*mv+.08*fv)/bw
                np.testing.assert_allclose(m.inventory(m.initial).sum(0),[oil,water,100*oil],rtol=1e-12)
                mf = a["edge_kind"]=="mf"
                idx = a["edge_index"][0,mf]
                vb = np.prod(g["boxes"][idx,1]-g["boxes"][idx,0],axis=1)
                expected = 4*vb*np.sum(np.array([b.kx_m,b.ky_m,b.kz_m])/np.square(b.block_lengths))
                np.testing.assert_allclose(a["trans"][mf],expected,rtol=1e-13,atol=0)
                np.testing.assert_array_equal(m.grid.dz[mf],0)
                if method=="lgr":
                    self.assertTrue(np.all(g["perf_ijk"][:,3]==2))
                    self.assertTrue(np.all(g["ijk_local"][:len(g["main_area"]),3][g["main_area"]>0]==2))

    def test_faces_and_pruning(self):
        c = small()
        c.main.method = "lgr"
        c.lgr.cells_j,c.lgr.cells_k = 3,2
        c.lgr.spacing = "uniform"
        c.lgr.min_side_pore_fraction = .001
        a,g = compile_graph(c)
        self.assertAlmostEqual(sum(g["secondary_pv"]),np.prod(c.box.size)*.00036)
        left = (a["edge_kind"]=="mm") & (a["edge_index"][0]==0)
        self.assertEqual(left.sum(),6)
        side_width = (18.-.1)/4
        np.testing.assert_allclose(a["trans"][left],c.box.kx_m*14*6/6*2/(18+side_width),atol=0)
        self.assertEqual(np.sum(a["satnum"]),8)

    def test_regional_jacobian(self):
        c = small()
        c.scal_regions[0]["pcgo"] = 32000.
        a,_ = compile_graph(c)
        m = GraphModel(c,a)
        x = m.initial.copy()
        m.phase_state = np.ones(m.grid.n,bool)
        x[::3] = np.linspace(16e6,19e6,m.grid.n)
        x[2::3] = .07
        old = m.inventory(x)
        v = (np.random.default_rng(4).normal(size=(m.grid.n,3))*[1e5,.02,.01]).ravel()
        for native in ([False,True] if accelerated.lib else [False]):
            m.layout.native = native
            m._last_assembly = None
            r,J,q = m.assemble(x,old,300.)
            if not native:
                reference = r.copy(),J.data.copy(),q.copy()
            else:
                for got,ref in zip((r,J.data,q),reference):
                    np.testing.assert_allclose(got,ref,atol=1e-15,rtol=1e-11)
            jv = J@v
            h = 1e-5
            fd = (m.assemble(x+h*v,old,300.)[0]-m.assemble(x-h*v,old,300.)[0])/(2*h)
            np.testing.assert_allclose(fd,jv,rtol=1e-6,atol=1e-12)

    def test_invalid_constraints(self):
        for cfg in [dict(lgr=dict(cells_i=4)),dict(natural=dict(mode="xyz")),
                    dict(main=dict(n_stages=100)),dict(pvt=dict(PINIT=float("nan"))),
                    dict(box=dict(unknown=0))]:
            with self.assertRaises(ValueError):
                Case.from_dict(cfg)
        a,_ = compile_graph(small())
        a["satnum"][0] = 2
        with self.assertRaises(ValueError):
            GraphModel(small(),a)
