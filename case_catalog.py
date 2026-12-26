"""Discover local miniSim entry points without importing the solver or the UI."""
import json
from pathlib import Path

FORMAT = "minisim.fracstudio.v1"


def external(path):
    """Identify commercial exports without reading their grid arrays."""
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        header=stream.read(2048).decode("utf-8-sig",errors="replace").upper()
    return "*INUNIT" in header and "*MODEL" not in header.splitlines()


def graph_entry(folder):
    """A miniSim sidecar can coexist with a commercial deck of the same case."""
    sidecar=folder/"miniSim.dat"
    return sidecar if sidecar.is_file() else folder/(folder.name+".dat")


def discover(root):
    root=Path(root)
    for directory in [root,*sorted(p for p in root.iterdir() if p.is_dir())]:
        manifest=directory/"manifest.json"
        if manifest.is_file():
            try:
                meta=json.loads(manifest.read_text(encoding="utf-8-sig"))
            except (OSError,ValueError):
                continue
            if not isinstance(meta,dict) or meta.get("format")!=FORMAT:
                continue
            dat=graph_entry(directory)
            reference=external(dat) or (bool(meta.get("schedule_days")) and not dat.is_file())
            entry=dat if dat.is_file() and not reference else manifest
            group="Reference models" if reference else "Fractured reservoirs"
            yield directory.name,group,entry,not reference,meta.get("nodes")
            continue
        for dat in sorted(directory.glob("*.dat")):
            if external(dat):
                continue
            group="Examples" if directory==root else directory.name.upper()
            yield dat.name,group,dat,True,None


def catalog(root):
    entries={}
    for name,group,path,runnable,nodes in discover(root):
        key=name if name not in entries else path.relative_to(root).as_posix()
        entries[key]=dict(group=group,path=path.as_posix(),runnable=runnable,nodes=nodes)
    return entries


if __name__=="__main__":
    print(json.dumps(catalog(Path(__file__).parent/"cases"),indent=2,ensure_ascii=False))
