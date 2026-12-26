"""Read the existing headless graph format for the MiniSim WebView bridge."""
from ui.transport import encode
import json
from pathlib import Path
import uuid

import numpy as np

from fracstudio.schema import DAY, MD

from case_catalog import FORMAT
HISTORY = {"pressure": ("Pressure", "MPa", 1e-6),
           "sw": ("Water saturation", "fraction", 1),
           "sg": ("Gas saturation", "fraction", 1),
           "so": ("Oil saturation","fraction",1), "rs": ("Dissolved gas ratio","Sm³/Sm³",1),
           "pb": ("Bubble point","MPa",1e-6),"phase_state": ("Phase state","state",1)}
COMPONENTS = ("oil", "water", "gas", "injection", "gas_injection", "free_gas")


def is_bundle(path):
    if path.name.lower() not in {"manifest.json", "static.npz", "geometry.npz", "result.npz","results.npz"}:
        return False
    try:
        return json.loads((path.parent/"manifest.json").read_text(encoding="utf-8-sig")).get("format")==FORMAT
    except (OSError, ValueError, AttributeError):
        return False


def planes(path):
    with np.load(path,allow_pickle=False) as src:
        poly,family=src["dfn_polygons"],src["dfn_family"]
        if poly.shape!=(len(family),4,3) or not np.isfinite(poly).all():
            raise ValueError("Invalid DFN planes")
        return dict(dfn=encode(poly),induced=encode(family=="induced","u1"))


class Bundle:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.result = max((self.folder/name for name in ("results.npz","result.npz")),
                          key=lambda p:p.stat().st_mtime_ns if p.exists() else -1)
        self.token = uuid.uuid4().hex

    def read(self,dfn_path=None):
        manifest = self.folder/"manifest.json"
        meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if meta["format"]!=FORMAT or meta["units"]!="SI" or meta["index_base"]!=0:
            raise ValueError("Expected a MiniSim SI graph with zero-based indices")
        spec = meta["constraints"]
        box = spec["box"]
        n = self.nodes = meta["nodes"]
        with np.load(self.folder/"geometry.npz",allow_pickle=False) as g:
            host, domains = g["host"], g["domain"]
            matrix = np.flatnonzero(domains=="matrix")
            m = len(matrix)
            if (len(host)!=n or not np.array_equal(matrix, np.arange(m)) or
                    not np.array_equal(host[:m],matrix) or np.any((host<0)|(host>=m)) or
                    len(np.unique(host[m:]))!=n-m):
                raise ValueError("Inconsistent matrix and fracture host indices")
            boxes = g["boxes"][:m]
            if boxes.shape!=(m,2,3) or not np.isfinite(boxes).all() or np.any(boxes[:,1]<=boxes[:,0]):
                raise ValueError("Invalid cell bounds")
            volume = np.prod(boxes[:,1]-boxes[:,0],axis=1)
            ids = np.ravel_multi_index(g["ijk_local"][:m,:3].T,box["shape"],order="F")
            domain = np.where(domains=="matrix",0,np.where(domains=="srv_frac",1,2))
            if dfn_path is None:
                dfn_path=self.folder/"dfn.npz"
                if not dfn_path.exists() and "dfn_polygons" in g:
                    dfn_path=self.folder/"geometry.npz"
            layer=planes(dfn_path) if dfn_path.is_file() else dict(dfn=encode([]),induced=encode([],"u1"))
            out = dict(graph=True,token=self.token,shape=box["shape"],top=box["top"],
                       size=(np.array(box["size"])/box["shape"]).tolist(),
                       method=spec["main"]["method"],stages=spec["main"]["n_stages"],
                       matrix=m,nodes=n,main=int((domain==2).sum()),edges=meta["edges"],
                       host=encode(host,"<u4"),parent=encode(ids,"<u4"),boxes=encode(boxes,"<f8"),
                       domain=encode(domain,"u1"),**layer,
                       trajectory=g["trajectory"].tolist(),perfs=g["perf_xyz"].tolist(),
                       times=[0],well_names=["H1"],well_cells=[],well_types=["PROD"],
                       property_keys=[],property_names=[],property_units=[])

            if "trajectories" in g:
                names=g["well_names"].tolist()
                out.update(trajectories=g["trajectories"].tolist(),perfWell=g["perf_well"].tolist(),
                           mainWell=encode(g["main_well"],"<i4"),well_names=names,
                           well_types=["PROD"]*len(names),
                           stages=sum(w.get("main",{}).get("n_stages",out["stages"])
                                      for w in spec["wells"] if w.get("active",True)))

        def prop(key,name,unit):
            out["property_keys"].append(key)
            out["property_names"].append(name)
            out["property_units"].append(unit)

        prop("domain","Domain","medium")
        with np.load(self.folder/"static.npz",allow_pickle=False) as a:
            pv,perm = a["pv"],a["permeability"]
            if pv.shape!=(n,) or perm.shape!=(n,3) or len(a["trans"])!=meta["edges"]:
                raise ValueError("Geometry and static graph sizes disagree")
            # Each matrix edge is one shared rectangular patch, even at an LGR boundary.
            left,right = a["edge_index"][:,a["edge_kind"]=="mm"]
            overlap = np.minimum(boxes[left,1],boxes[right,1])-np.maximum(boxes[left,0],boxes[right,0])
            axis = overlap.argmin(axis=1)
            swap = boxes[left,0,axis]>boxes[right,0,axis]
            out["interfaces"] = encode(np.column_stack((np.where(swap,right,left),
                                      np.where(swap,left,right),axis)),"<u4")
            prop("satnum","SATNUM","region")
            prop("poro","PORO","fraction")
            prop("porv","PORV","m³")
            out.update(satnum=encode(a["satnum"],"u1"),poro=encode(pv/volume[host]),porv=encode(pv))
            for axis,name in enumerate("xyz"):
                prop("perm"+name,"PERM"+name.upper(),"mD")
                out["perm"+name] = encode(perm[:,axis]/MD)

        out["solved"] = self.result.is_file()
        if out["solved"]:
            self.modified = self.result.stat().st_mtime_ns
            with np.load(self.result,allow_pickle=False) as z:
                times = z["times"]/DAY
                self.steps = len(times)
                if not self.steps or not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
                    raise ValueError("Invalid simulation times")
                if "trajectories" in out and out["well_names"]!=z["well_names"].tolist():
                    raise ValueError("Well order does not match the grid")
                out.update(times=times.tolist(),well_names=z["well_names"].tolist(),
                           well_types=z["well_types"].tolist())
                for key in ("well_control","well_limited","event_time","event_well","event_action"):
                    if key in z:
                        out[key]=z[key].tolist()
                if "trajectories" in out:
                    # A base oil target may also hit its BHP floor without a RATE event.
                    active=[w for w in spec["wells"] if w.get("active",True)]
                    targets=np.array([w.get("target_rate",spec["well"]["target_rate"]) for w in active])
                    shape=(self.steps,len(active))
                    modes=np.asarray(out.get("well_control",np.full(shape,"BASE")))
                    limited=np.asarray(out.get("well_limited",np.zeros(shape,bool)))
                    out["well_control"]=modes.tolist()
                    out["well_limited"]=(limited | ((modes=="BASE") &
                        (z["oil_rate"]<targets*(1-1e-7)))).tolist()
                for component in COMPONENTS:
                    out[component+"_rate"] = (z[component+"_rate"]*DAY).tolist()
                    out["cum_"+component] = z["cum_"+component].tolist()
                for key in ("matrix_pressure","fracture_pressure","bhp"):
                    if key in z:
                        values=z[key]/1e6
                        out[key]=(values.reshape(self.steps,-1) if key=="bhp" else values.reshape(-1)).tolist()
                for key,(name,unit,_) in HISTORY.items():
                    if key in z:
                        prop(key,name,unit)
        return out

    def history(self,key):
        if key not in HISTORY or self.result.stat().st_mtime_ns!=self.modified:
            raise ValueError("Reopen the case to load current results")
        with np.load(self.result,allow_pickle=False) as z:
            values = np.asarray(z[key],dtype=float)
            if values.shape!=(self.steps,self.nodes) or not np.isfinite(values).all():
                raise ValueError("Result dimensions or values do not match the grid")
            scale=HISTORY[key][2]
            if scale!=1:
                values*=scale
            return encode(values)
