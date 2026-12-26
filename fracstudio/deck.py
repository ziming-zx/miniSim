"""SI keyword deck adapter for compiled dual-continuum graphs."""
from dataclasses import asdict
import json
from pathlib import Path
import re
import numpy as np
from .schema import Case, DAY

def sections(case):
    d = json.loads(json.dumps(asdict(case)))
    b,w,p = d["box"],d["well"],d["pvt"]
    w.pop("events")
    return dict(GRID={k:b.pop(k) for k in ("shape","size","top")},PROPERTIES=b,
                DPDK={k:d[k] for k in ("natural","induced")},MAIN_FRAC=d["main"],
                **({"LGR":d["lgr"]} if case.main.method=="lgr" else {}),
                INITIAL={k:p.pop(k) for k in ("PINIT","SWINIT","RSINIT")}|{"sw_frac":case.sw_frac},
                PVT=p,ROCKFLUID={"scal_regions":d["scal_regions"]},
                WELLS={k:w.pop(k) for k in ("radius","bhp_min","target_rate")} | ({"laterals":d["wells"]} if case.wells else {}),SCHEDULE=w)

def render(case,dfn=True):
    lines=["*MODEL","BLACK_OIL","# SI: m, Pa, seconds, Sm3/s, m2 except kf_mD"]
    for section,fields in sections(case).items():
        lines+=["","*"+section]
        if section=="GRID":
            lines+=["GRAPH manifest.json"]
        for key,value in fields.items():
            lines.append(key.upper()+" "+json.dumps(value,allow_nan=False))
    for event in case.well.events:
        value = " "+str(event["value"]) if "value" in event else ""
        lines.append(f'EVENT {event["time"]} {event["well"]} {event["action"]}{value}')
    if dfn:
        lines+=["","*DFN","FILE dfn.npz"]
    return "\n".join(lines)+"\n"

def export(folder,case,g):
    has=len(g["dfn_polygons"])>0
    if has:
        np.savez_compressed(folder/"dfn.npz",dfn_polygons=g["dfn_polygons"],dfn_family=g["dfn_family"])
    (folder/(folder.name+".dat")).write_text(render(case,has),encoding="utf8")

if "." in __package__:
    from ..core.parser import is_graph
else:
    from core.parser import is_graph

def parse_graph(text,folder):
    groups={}
    events=[]
    for raw in text.splitlines():
        line=raw.partition("#")[0].strip()
        if not line: continue
        if line.startswith("*"):
            section=line[1:].upper()
            groups.setdefault(section,{})
        else:
            if not groups: raise ValueError("Expected *MODEL")
            key,*rest=line.split(None,1)
            key=key.upper()
            if section=="SCHEDULE" and key=="EVENT":
                if "." in __package__:
                    from ..core.schedule import event_row
                else:
                    from core.schedule import event_row
                events.append(event_row(line.split()[1:]))
                continue
            if key in groups[section]: raise ValueError(f"Duplicate {section} {key}")
            groups[section][key]=rest[0] if rest else ""
    reference=Path(groups.get("GRID",{}).pop("GRAPH","").strip('"'))
    if groups.pop("MODEL",None)!={"BLACK_OIL":""} or reference.name!="manifest.json":
        raise ValueError("Expected BLACK_OIL and GRAPH manifest.json")
    dfn=groups.pop("DFN",{})
    if set(dfn)-{"FILE"}: raise ValueError("Expected FILE under DFN")
    path=(Path(folder)/reference).resolve()
    meta=json.loads(path.read_text(encoding="utf8"))
    original=Case.from_dict(meta["constraints"])
    expected=sections(original)
    if set(groups)!=set(expected): raise ValueError("Unexpected or missing graph keyword. Rebuild the graph.")
    updated=asdict(original)
    updated['well']['events']=events
    for section,fields in expected.items():
        if set(groups[section])!={k.upper() for k in fields}:
            raise ValueError(f"Missing or unknown field under *{section}")
        for k,old in fields.items():
            value=json.loads(groups[section][k.upper()])
            if section in ("PVT","INITIAL") and k!="sw_frac": updated["pvt"][k]=value
            elif section=="WELLS" and k=="laterals":
                def layout(rows):
                    return [{a:b for a,b in r.items() if a not in ("target_rate","bhp_min")} for r in rows]
                if not isinstance(value,list) or not all(isinstance(r,dict) for r in value) or layout(value)!=layout(old):
                    raise ValueError("Lateral changes require a graph rebuild")
                updated["wells"]=value
            elif section in ("SCHEDULE","WELLS") and k!="radius": updated["well"][k]=value
            elif k in ("sw_frac","scal_regions"): updated[k]=value
            elif value!=old:
                raise ValueError(f"{section} {k} changes compiled geometry or WI. Rebuild from JSON before running.")
    return Case.from_dict(updated),dfn.get("FILE","").strip('"'),path.parent

def simulate_graph(case,folder,output,solver,progress,text,dfn=None):
    import shutil
    from .model import GraphModel,run
    from .checks import balance
    with np.load(folder/"static.npz") as src:
        model=GraphModel(case,dict(src))
    out=run(model,progress,solver)
    peak,final=balance(model,out)
    if not np.isfinite(peak).all() or max(peak)>=1e-7:
        raise RuntimeError(f"Mass balance failed: {peak}")
    out.update(balance_peak=peak,balance_final=final)
    output.mkdir(parents=True,exist_ok=True)
    if folder.resolve()!=output.resolve():
        for key in ("geometry.npz","static.npz"):
            if (folder/key).exists(): shutil.copyfile(folder/key,output/key)
        if dfn and dfn.is_file() and dfn.suffix.lower()==".npz":
            with np.load(dfn,allow_pickle=False) as src:
                poly,family=src["dfn_polygons"],src["dfn_family"]
                if poly.shape!=(len(family),4,3) or not np.isfinite(poly).all():
                    raise ValueError("Invalid DFN planes")
            np.savez_compressed(output/"dfn.npz",dfn_polygons=poly,dfn_family=family)
            text=re.sub(r"(?im)^[ \t]*FILE[ \t]+[^\r\n]+","FILE dfn.npz",text)
        meta=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
        meta["constraints"]=asdict(case)
        (output/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        text=re.sub(r"(?im)^[ \t]*GRAPH[ \t]+[^\r\n]+","GRAPH manifest.json",text)
        (output/(output.name+".dat")).write_text(text,encoding="utf8")
    return out
