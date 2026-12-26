"""Well control events in SI. Changes at t apply to the interval starting at t."""
import math
import numpy as np


def event_row(args, day=1., bar=1.):
    if len(args) not in (3, 4):
        raise ValueError("EVENT time well SHUT|OPEN|RATE|BHP [value]")
    time, name, action, *value = args
    event = dict(time=float(time)*day, well=name, action=action.upper())
    if value:
        event["value"] = float(value[0])*(bar if action.upper()=="BHP" else 1/day)
    return event


def validate(events, end, names):
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    last = -1
    seen = set()
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Invalid schedule event")
        t, name, action = (event.get(k) for k in ("time","well","action"))
        if type(t) not in (float,int) or not math.isfinite(t) or not last<=t<end or t<0:
            raise ValueError("Events must be chronological, 0 <= time < duration")
        if name not in names or action not in ("OPEN","SHUT","RATE","BHP"):
            raise ValueError(f"Unknown well or action: {name} {action}")
        keys = {"time","well","action"}
        control = action in ("RATE","BHP")
        if control:
            keys.add("value")
            v = event.get("value")
            if type(v) not in (float,int) or not math.isfinite(v) or v<=0 or (action=="BHP" and v<1e5):
                raise ValueError("Expected positive rate or BHP >= 1 bar. Use SHUT for zero flow.")
        signature = (t,name,control)
        if set(event)!=keys or signature in seen:
            raise ValueError(f"Invalid or conflicting event at {t} for {name}")
        seen.add(signature)
        last = t


class Schedule:
    def __init__(self, model, events, end):
        self.wells = {w.name:w for w in model.wells}
        if len(self.wells)!=len(model.wells):
            raise ValueError("Duplicate well name")
        validate(events,end,self.wells)
        self.events = events
        self.index = 0
        self.rows = []
        self.pressures = []
        self.limits = []
        for w in self.wells.values():
            w.shut = False
            w.control = None

    def apply(self, time):
        changed = False
        while self.index<len(self.events) and self.events[self.index]["time"]==time:
            e = self.events[self.index]
            w = self.wells[e["well"]]
            if e["action"] in ("OPEN","SHUT"):
                w.shut = e["action"]=="SHUT"
            else:
                w.control = (e["action"],e["value"])
            self.index += 1
            changed = True
        return changed

    def record(self, rates):
        self.rows.append(["SHUT" if w.shut else w.control[0] if w.control else "BASE"
                          for w in self.wells.values()])
        self.limits.append([bool(not w.shut and w.control and w.control[0]=="RATE" and
                                 (abs(row[0]) if w.kind=="PROD" else row[2 if w.kind=="GINJ" else 1])
                                 < w.control[1]*(1-1e-7)) for w,row in zip(self.wells.values(),rates)])
        self.pressures.append(rates[:,4] if rates.shape[1]==5 else
                              [getattr(w,"bhp",0.) for w in self.wells.values()])

    def export(self, result):
        result["well_limited"] = np.array(self.limits)
        result["well_control"] = np.array(self.rows)
        result.setdefault("bhp",np.array(self.pressures)/1e5)
        for k in ("time","well","action","value"):
            result["event_"+k] = np.array([e.get(k,0.) for e in self.events])
