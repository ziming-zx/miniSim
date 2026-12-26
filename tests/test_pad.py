"""Parallel laterals share one reservoir. No commercial simulator is needed."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fracstudio.builder import build,compile_graph
from fracstudio.deck import parse_graph,render
from fracstudio.model import GraphModel,load,run
from fracstudio.pad import parallel,resolve
from fracstudio.schema import Case,DAY
from fracstudio.checks import balance

ROOT=Path(__file__).resolve().parents[1]


class PadTests(unittest.TestCase):
    def setUp(self):
        self.c=Case.load(ROOT/"cases/MSHF_Parallel_3W/constraints.json")

    def test_common_graph(self):
        a,g=compile_graph(self.c)
        n=len(a["pv"])
        edges=a["edge_index"].T
        self.assertEqual(len(np.unique(np.sort(edges,axis=1),axis=0)),len(edges))
        self.assertEqual(connected_components(coo_matrix((a["trans"],edges.T),shape=(n,n)),directed=False)[0],1)
        np.testing.assert_array_equal(np.bincount(a["perf_well"]),[6,4,6])
        np.testing.assert_array_equal(g["main_well"][g["host"][a["perfs"]]],a["perf_well"])
        self.assertEqual(len(set(a["perfs"])),16)
        self.assertTrue(np.all(a["wi"]>0))
        for i,w in enumerate(resolve(self.c)):
            ids=g["main_well"]==i
            self.assertAlmostEqual(g["main_area"][ids].sum(),sum(2*f.height*f.half_length for _,f in w.fractures))
            self.assertAlmostEqual(g["main_kv"][ids].sum()*1e12,sum(2*f.height*f.half_length*f.kw for _,f in w.fractures)*1e12)
        self.assertEqual(len(g["dfn_family"]),90)
        bad=dict(a,perf_well=a["perf_well"]*0)
        with self.assertRaises(ValueError):GraphModel(self.c,bad)

    def test_layout_and_layer(self):
        c=self.c
        c.well.events=[]
        c.box.size[1]=340
        c.wells=parallel(4,80,c.box,start=30,length=300)
        for i,w in enumerate(c.wells):
            w["layer"]=1+i%3
            w["main"]=dict(height=6.)
        c.wells[1]["active"]=False
        a,g=compile_graph(c)
        np.testing.assert_array_equal(g["well_names"],["H1","H3","H4"])
        np.testing.assert_allclose(g["trajectories"][:,0,2],c.box.top+np.array([3,15,3]))
        self.assertEqual(len(a["perfs"]),18)

    def test_conflicts(self):
        c=self.c
        c.wells=parallel(3,40,c.box)
        with self.assertRaisesRegex(ValueError,"share main fracture parent"):compile_graph(c)
        c.wells[1]["active"]=False
        with self.assertRaisesRegex(ValueError,"Unknown well"):c.validate()
        c.well.events=[]
        c.wells[0]["cluster_spacing"]=.001
        with self.assertRaisesRegex(ValueError,"repeated I"):c.validate()
        c.wells[2]["name"]="h1"
        del c.wells[0]["cluster_spacing"]
        with self.assertRaisesRegex(ValueError,"duplicate"):c.validate()
        c.wells[2]["name"]="H3"
        c.wells[0]["y"]=1.
        with self.assertRaisesRegex(ValueError,"exceeds"):c.validate()

    def test_decks_and_intervals(self):
        c=self.c
        c.wells=parallel(3,80,c.box)
        c.main.n_stages=c.main.clusters_per_stage=1
        with tempfile.TemporaryDirectory() as tmp:
            folder=build(c,Path(tmp)/"pad")
            self.assertEqual([w.name for w in load(folder).wells],["H1","H2","H3"])
            dat=render(c)
            self.assertEqual(parse_graph(dat,folder)[0],c)
            with self.assertRaisesRegex(ValueError,"rebuild"):
                parse_graph(dat.replace('"x_start": 0.0','"x_start": 1.0'),folder)

    def test_short_dynamic(self):
        c=self.c
        c.main.method="dpdk"
        c.box.shape=[19,17,1]
        for w in c.wells:w["layer"]=1
        c.well.duration=.12*DAY
        c.well.dt_max=.02*DAY
        c.well.events=[dict(time=.02*DAY,well="H1",action="RATE",value=2/DAY),
                       dict(time=.04*DAY,well="H2",action="SHUT"),
                       dict(time=.06*DAY,well="H3",action="BHP",value=18e6),
                       dict(time=.08*DAY,well="H2",action="OPEN")]
        m=GraphModel(c,compile_graph(c)[0])
        out=run(m)
        t=out["times"]/DAY
        q=out["oil_rate"]*DAY
        mask=(t>.04)&(t<=.08)
        self.assertTrue(mask.any() and np.all(q[mask,1]==0))
        self.assertTrue(np.all(q[~mask,1]>0) and np.all(q[:,[0,2]]>0))
        np.testing.assert_allclose(q[t>.02,0],2.)
        np.testing.assert_allclose(out["bhp"][t>.06,2],18e6)
        self.assertLess(max(balance(m,out)[0]),1e-7)

    def test_legacy(self):
        c=Case.load(ROOT/"cases/ridge.json")
        self.assertFalse(c.wells)
        a,g=compile_graph(c)
        self.assertEqual(GraphModel(c,a).wells[0].name,"H1")
        self.assertEqual(len(a["perfs"]),3)
