"""MiniSim Display file bridge. All parsing and simulation use the CLI entry points."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import numpy as np
import webview

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"outputs"
sys.path.insert(0,str(ROOT))
from case_catalog import catalog,external,graph_entry
from core.parser import parse,DAY
from run_cli import run,OPTIONS
from ui.transport import connect,encode
from ui.bundles import Bundle,is_bundle,planes
from fracstudio.deck import is_graph,render
from fracstudio.schema import Case


def pack(data):
    keys = ["shape","size","xyz","times","property_names","property_units","property_keys",
            "well_names","well_cells","well_types","oil_rate","water_rate","injection_rate",
            "cum_oil","cum_water","cum_injection",*data["property_keys"]]
    keys.extend(k for k in ("layer_dz","gas_rate","cum_gas","free_gas_rate","cum_free_gas",
                "gas_injection_rate","cum_gas_injection","gor","active_ids","corners","bhp",
                "well_control","well_limited","event_time","event_well","event_action") if k in data)
    payload = {}
    available=set(data.keys())
    for key in keys:
        if key not in available and data.get("preview",False):continue
        a = np.asarray(data[key])
        if key=="pressure":
            payload["avg_pressure"]=np.average(a,axis=1,weights=data.get("pv_ref",data["por"])).tolist()
        if a.size>=4096 and a.dtype.kind in "fiu":
            dtype="<f4" if key!="xyz" and a.ndim==2 and a.size>80000 else "<f8"
            payload[str(key)]=dict(encode(a,dtype),shape=a.shape)
        else:
            payload[str(key)]=a.tolist()
    return payload


def preview(text,path):
    """Build the initial grid from the selected deck without taking a timestep."""
    from core.deck_model import build_model,geometry
    from core.parser import BAR
    case=parse(text,path.parent)
    model=build_model(case)
    fields=geometry(case,model.grid)
    state=model.initial.reshape(-1,model.n_vars)
    fields.update(preview=True, times=[0],pressure=state[:,0][None,:]/BAR,sw=state[:,1][None,:],
                  well_names=[w.name for w in model.wells],well_types=[w.kind for w in model.wells],
                  well_cells=[[int(w.cells[0]),int(w.cells[-1])] for w in model.wells],
                  property_keys=["por","ki","kj","kk","pressure","sw"],
                  property_names=["Porosity","Permeability I","Permeability J","Permeability K",
                                  "Initial pressure","Initial water saturation"],
                  property_units=["fraction","mD","mD","mD","bar","fraction"])
    return dict(pack(fields),deck=[path.name,text],solved=False,black=case["MODEL"]=="BLACK_OIL")


def library():
    return {name:Path(info["path"]) for name,info in catalog(ROOT/"cases").items()}


def read_deck(path):
    text=path.read_bytes().decode("utf-8-sig")
    if not any(line.strip().upper()=="*MODEL" for line in text.splitlines()):
        raise ValueError("Select a miniSim .dat deck")
    return text


def rebase(text,folder,target):
    def ref(match):
        prefix,name=match.groups()
        path=folder/name.strip('"').strip("'")
        try:
            value=os.path.relpath(path,target)
        except ValueError:
            value=str(path)
        return prefix+'"'+value.replace("\\","/")+'"'
    return re.sub(r'(?im)^([ \t]*(?:GRAPH|FILE|RTYPE|PERMI|PERMJ|PERMK|POR)[ \t]+(?:\w+[ \t]+)?)(["\']?[^#\r\n]*?\.(?:json|npz|npy)["\']?)',ref,text)


class Api:
    def __init__(self):
        self._deck=ROOT/"cases/five_spot_3d.dat"
        self._status=[0,"Ready"]
        self._bundle=None
        self._reference=False

    def _open_bundle(self,path,deck=None,bind=True):
        folder=path.parent
        bundle=Bundle(folder)
        if path.name in ("results.npz","result.npz"):
            bundle.result=path
        dat=deck or graph_entry(folder)
        meta=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
        case=Case.from_dict(meta["constraints"])
        reference=external(dat) or (bool(meta.get("schedule_days")) and not dat.is_file())
        if reference:
            text="\n\n".join("*"+k.upper()+"\n"+json.dumps(v,indent=2)
                              for k,v in meta["constraints"].items())
            text+="\n\n*SCHEDULE_DAYS\n"+json.dumps(meta.get("schedule_days",[]))
        else:
            text=read_deck(dat) if dat.exists() else render(case,(folder/"dfn.npz").exists())
        dfn=None
        if dat.exists() and not reference:
            ref=re.search(r'(?im)^[ \t]*FILE[ \t]+([^#\r\n]+)',text)
            dfn=dat.parent/(ref[1].strip().strip('"') if ref else "")
        payload=bundle.read(dfn)
        if bind:
            self._deck=dat
            self._reference=reference
            payload["reference"]=reference
            payload["deck"]=[("manifest.json · Reference" if reference else dat.name),text]
            if not reference:
                try:
                    payload["stale"]=parse(text,dat.parent)["GRAPH"]!=case
                except (ValueError,KeyError,OSError):
                    payload["stale"]=True
        self._bundle=bundle
        return [folder.name,payload]

    def field(self,token,key):
        bundle=self._bundle
        if bundle is None or token!=bundle.token:
            raise ValueError("Case changed. Reopen the results.")
        return bundle.history(key)

    def pad_template(self):
        if self._bundle:
            meta=json.loads((self._bundle.folder/"manifest.json").read_text(encoding="utf-8-sig"))
            if meta["constraints"].get("wells"):
                from dataclasses import asdict
                return asdict(Case.from_dict(meta["constraints"]))
        return json.loads((ROOT/"cases/MSHF_Parallel_3W/constraints.json").read_text(encoding="utf8"))

    def pad_preview(self,config):
        from fracstudio.pad import resolve
        case=Case.from_dict(config)
        from fracstudio.builder import intersections
        wells=resolve(case)
        intersections(case.box,wells)
        dx=case.box.size[0]/case.box.shape[0]
        return [dict(name=w.name,x=w.start,end=w.end,y=w.y,
                     clusters=[[(int(i)+.5)*dx,f.half_length] for i,f in w.fractures])
                for w in wells]

    def build_pad(self,name,config):
        from fracstudio.builder import build
        folder=ROOT/"cases"/name
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,50}",name) or folder.is_reserved():
            raise ValueError("Use letters, numbers, _ or - and start with a letter.")
        if folder.exists():
            raise ValueError("This case already exists. Pick a new case name.")
        case=Case.from_dict(config)
        if not case.wells:
            raise ValueError("Add a well before building.")
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage=build(case,Path(tmp)/name)
            (stage/"constraints.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf8")
            stage.rename(folder)
        return self._open_bundle(folder/"manifest.json")

    def cases(self):
        return {k:v["group"] for k,v in catalog(ROOT/"cases").items()}

    def solvers(self):
        return OPTIONS

    def deck(self,choose=False,name=None):
        if name:
            path=library()[name]
        elif choose:
            paths=window.create_file_dialog(webview.FileDialog.OPEN,directory=str(ROOT/"cases"),
                                            file_types=("MiniSim (*.dat;*.json;*.npz)",))
            if not paths:return
            path=Path(paths[0])
        else:
            return [self._deck.name,read_deck(self._deck)]
        if path.suffix.lower()!=".dat":
            if is_bundle(path):return self._open_bundle(path)
            raise ValueError("Choose a .dat or manifest.json")
        if external(path) and is_bundle(path.parent/"manifest.json"):
            return self._open_bundle(path.parent/"manifest.json",path)
        text=read_deck(path)
        if is_graph(text):
            ref=re.search(r'(?im)^[ \t]*GRAPH[ \t]+([^#\r\n]+)',text)
            if ref:
                target=path.parent/ref[1].strip().strip('"')
                if target.is_file():return self._open_bundle(target,path)
        payload=preview(text,path)
        self._deck=path
        self._reference=False
        self._bundle=None
        return [path.name,payload]

    def save(self,text,copy=False):
        if self._reference:raise ValueError("Reference model is read-only")
        path=self._deck
        if copy:
            choice=window.create_file_dialog(webview.FileDialog.SAVE,directory=str(path.parent),
                save_filename=path.name,file_types=("MiniSim (*.dat)",))
            if not choice:return
            path=Path(choice if isinstance(choice,str) else choice[0])
            if not path.suffix:path=path.with_suffix(".dat")
            if path.suffix.lower()!=".dat":raise ValueError("Use .dat for a deck")
            if path.parent!=self._deck.parent:text=rebase(text,self._deck.parent,path.parent)
        bom=self._deck.exists() and self._deck.read_bytes().startswith(b"\xef\xbb\xbf")
        path.write_bytes(text.encode("utf-8-sig" if bom else "utf8"))
        self._deck=path
        return [path.name,text]

    def attach(self):
        paths=window.create_file_dialog(webview.FileDialog.OPEN,directory=str(self._deck.parent),
                                        file_types=("DFN (*.npz)",))
        if not paths:return
        path=Path(paths[0])
        return [str(path),planes(path)]

    def results(self,choose=True):
        path=OUTPUT/"results.npz"
        if choose:
            paths=window.create_file_dialog(webview.FileDialog.OPEN,file_types=("Results (*.npz)",))
            if not paths:return
            path=Path(paths[0])
            if is_bundle(path):return self._open_bundle(path)
        if path.exists():
            with np.load(path) as data:
                name=str(data.get("case_name",""))
                out=pack(data)
                deck=library().get(name)
                if deck and deck.suffix==".dat":
                    self._reference=False
                    self._deck=deck
                    out["deck"]=[name,read_deck(deck)]
                elif not choose:
                    return None
                else:
                    self._reference=True
                    out.update(reference=True,deck=["Results only","# No matching local deck. Open a .dat to run."])
                self._bundle=None
                return [f"{path.name} | {name}" if name else path.name,out]

    def status(self):
        return self._status

    def simulate(self,text,mode="default"):
        if self._reference:raise ValueError("External schedule requires its original simulator")
        self._status=[0,"Preparing grid"]
        case=parse(text,self._deck.parent)
        case["case_name"]=self._deck.name
        def progress(step,day,dt,it,error,elapsed):
            self._status=[day*DAY/case["TMAX"],f"Step {step} · Day {day:.2f} · Newton {it}"]
        output=OUTPUT
        if "GRAPH" in case:
            root=OUTPUT/"display_runs"
            root.mkdir(parents=True,exist_ok=True)
            output=Path(tempfile.mkdtemp(dir=root,prefix=self._deck.stem+"-"))
        data=run(case,output,progress,mode)
        if "GRAPH" in case:
            result=self._open_bundle(output/"results.npz",bind=False)
        else:
            result=[self._deck.name,pack(data)]
        result[1]["runInfo"]=dict(path=str(output/"results.npz"),
            **{k:np.asarray(data[k]).tolist() for k in ("linear_solver","steps","solves","rejected",
                "runtime","linear_iterations","active_cells","fallback","balance_peak") if k in data})
        return result


def main(test=None,hidden=False):
    global window
    window=webview.create_window("miniSim Display",str(ROOT/"ui/web/index.html"),js_api=Api(),
        hidden=hidden,width=1320,height=850,min_size=(960,620),background_color="#10171f")
    connect(window)
    webview.start(test,http_server=True)


if __name__=="__main__":
    main()
