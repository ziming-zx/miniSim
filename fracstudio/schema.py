"""Strict JSON → dataclasses. SI except the explicit kf_mD convenience input."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import numpy as np

if "." in __package__:
    from ..core.scal import pack
    from ..core.pvt import BlackOilPVT
else:
    from core.scal import pack
    from core.pvt import BlackOilPVT

MD = 9.869233e-16
DAY = 86400.


@dataclass
class Box:
    shape: tuple = (15, 9, 3)
    size: tuple = (270., 126., 18.)
    top: float = 2400.
    por_m: float = .08
    kx_m: float = .001*MD
    ky_m: float = .0008*MD
    kz_m: float = .00015*MD
    block_lengths: tuple = (6., 8., 9.)
    layer_k_scale: tuple = ()


@dataclass
class Secondary:
    mode: str = "simple"
    pore_fraction: float = .00018
    permeability: float = .04*MD
    seed: int = 71
    count: int = 140
    length: float = 55.
    height: float = 13.
    aperture: float = .00045
    k_plane: float = 400*MD
    falloff_m: float = 0.
    min_dfn_pore_fraction: float = 1e-6


@dataclass
class Main:
    method: str = "dpdk"
    n_stages: int = 3
    clusters_per_stage: int = 1
    half_length: float = 35.
    height: float = 18.
    width_m: float = .003
    porosity: float = .35
    kf_mD: float = 15000.
    conductivity: float | None = None

    @property
    def kw(self):
        return self.kf_mD*MD*self.width_m if self.conductivity is None else self.conductivity


@dataclass
class LGR:
    spacing: str = "logarithmic"
    cells_i: int = 5
    center_width: float = .10
    cells_j: int = 1
    cells_k: int = 1
    min_side_pore_fraction: float = 1e-6


@dataclass
class Well:
    radius: float = .07
    bhp_min: float = 14e6
    target_rate: float = 12/DAY
    duration: float = 365*DAY
    report_steps: int = 12
    dt_init: float = .0005*DAY
    dt_max: float = 10*DAY
    events: list = field(default_factory=list)


def fluid():
    return dict(PVTO=[[0,1e5,1.015,.004],[45,1e7,1.125,.00255],[100,2e7,1.255,.0017],
                      [162,3e7,1.395,.00123],[230,4e7,1.545,.00098]],
                PVDG=[[1e5,1.16,1.1e-5],[1e7,.0101,1.5e-5],[2e7,.0053,2e-5],
                      [3e7,.004,2.6e-5],[4e7,.0032,3.2e-5]],
                PVTW=[2e7,1.02,4e-10,.0005], DENSITY=[845.,1000.,.82],
                COMP_OIL=1.2e-9, CMU=6e-9, PINIT=24e6, RSINIT=100., SWINIT=.24)


def curves():
    return [dict(swc=.18,sor=.18,sgc=0.,ko=.85,kw=.36,kg=.8,no=2.,nw=2.,ng=2.,
                 pcow=120000.,pcgo=0.),
            dict(swc=0.,sor=0.,sgc=0.,ko=1.,kw=1.,kg=1.,no=1.,nw=1.,ng=1.,
                 pcow=0.,pcgo=0.)]


@dataclass
class Case:
    box: Box = field(default_factory=Box)
    main: Main = field(default_factory=Main)
    natural: Secondary = field(default_factory=Secondary)
    induced: Secondary = field(default_factory=lambda: Secondary(seed=97,falloff_m=15.))
    lgr: LGR = field(default_factory=LGR)
    well: Well = field(default_factory=Well)
    pvt: dict = field(default_factory=fluid)
    scal_regions: list = field(default_factory=curves)
    sw_frac: float = .08
    wells: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        case = cls()
        if not isinstance(data,dict) or set(data)-set(asdict(case)):
            raise ValueError("Unknown case key or invalid object")
        for key, value in data.items():
            old = getattr(case,key)
            if hasattr(old,"__dataclass_fields__"):
                args = asdict(old)
                if not isinstance(value,dict) or set(value)-set(args):
                    raise ValueError(f"Invalid {key} parameters")
                value = type(old)(**(args | value))
            elif key == "pvt":
                if not isinstance(value,dict):
                    raise ValueError("Expected PVT object")
                value = old | value
            setattr(case,key,value)
        return case.validate()

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def controls(self):
        return {k: np.asarray(v,float) if isinstance(v,(tuple,list)) else float(v)
                for k,v in self.pvt.items()}

    def validate(self):
        def numbers(x,key=""):
            if isinstance(x,dict):
                for k,v in x.items():
                    numbers(v,k)
            elif isinstance(x,(list,tuple)):
                for v in x:
                    numbers(v)
            elif key=="conductivity" and x is None:
                return
            elif key in ("mode","method","spacing") and isinstance(x,str):
                return
            elif type(x) is bool or not isinstance(x,(float,int,np.number)) or not np.isfinite(x):
                raise ValueError("Expected finite number")
        data = asdict(self)
        events = data["well"].pop("events")
        if not isinstance(data.pop("wells"),list):
            raise ValueError("wells must be an array")
        numbers(data)
        if "." in __package__:
            from ..core.schedule import validate
        else:
            from core.schedule import validate
        b,m,l,w = self.box,self.main,self.lgr,self.well
        if len(b.layer_k_scale) and (len(b.layer_k_scale)!=b.shape[2] or min(b.layer_k_scale)<=0):
            raise ValueError("Expected one positive permeability multiplier per layer")
        counts = (*b.shape, m.n_stages,m.clusters_per_stage,l.cells_i,l.cells_j,l.cells_k,w.report_steps)
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError("Positive integer counts required")
        if any(len(v)!=3 for v in (b.shape,b.size,b.block_lengths)) or min(
                *b.size,*b.block_lengths,b.kx_m,b.ky_m,b.kz_m,m.half_length,m.height,
                m.kw,m.kf_mD,m.width_m,l.center_width,w.radius,w.target_rate,w.duration,w.dt_init,w.dt_max)<=0:
            raise ValueError("Invalid lengths, permeability or schedule")
        if not (0 < b.por_m < 1 and 0 < m.porosity <= 1 and 0 <= self.sw_frac < 1):
            raise ValueError("Invalid pore or fluid fraction")
        if m.method not in ("dpdk","lgr") or (not self.wells and (
                m.n_stages*m.clusters_per_stage>b.shape[0] or m.half_length*2>b.size[1]
                or m.height>b.size[2])):
            raise ValueError("Main fractures must fit the box in distinct columns")
        if (l.spacing not in ("logarithmic","uniform") or l.cells_i<3 or l.cells_i%2==0
                or not 0 <= l.min_side_pore_fraction < 1 or
                (m.method=="lgr" and not m.width_m <= l.center_width < b.size[0]/b.shape[0])):
            raise ValueError("Invalid refinement")
        for s in (self.natural,self.induced):
            if (s.mode not in ("simple","dfn") or type(s.seed) is not int or s.seed<0
                    or type(s.count) is not int or s.count<1 or min(s.length,s.height,s.aperture,s.k_plane)<=0
                    or min(s.pore_fraction,s.permeability,s.falloff_m,s.min_dfn_pore_fraction)<0
                    or s.pore_fraction>=1 or s.min_dfn_pore_fraction>=1
                    or (s.mode=="simple" and (s.pore_fraction==0)!=(s.permeability==0))):
                raise ValueError("Invalid secondary fracture parameters")
        if (not isinstance(self.scal_regions,list) or len(self.scal_regions)<2
                or not all(isinstance(r,dict) for r in self.scal_regions)):
            raise ValueError("Require matrix and fracture SCAL")
        pack(self.scal_regions)
        if set(self.pvt)!=set(fluid()):
            raise ValueError("Invalid PVT fields")
        c = self.controls()
        for name,ncol in (("PVTO",4),("PVDG",3)):
            table = c[name]
            if table.ndim!=2 or table.shape[1]!=ncol or len(table)<2:
                raise ValueError(f"Invalid {name} table dimensions")
        if np.shape(c["PVTW"])!=(4,) or np.shape(c["DENSITY"])!=(3,):
            raise ValueError("Expected four PVTW and three density values")
        f = BlackOilPVT(c)
        if (np.any(c["PVDG"]<=0) or not 1e5 <= w.bhp_min < c["PINIT"] or not 0 <= c["SWINIT"] < 1
                or not 0 <= c["RSINIT"] <= f.saturated(c["PINIT"])[0]):
            raise ValueError("Inconsistent pressure, saturation or Rs")
        from .pad import resolve
        validate(events,self.well.duration,[w.name for w in resolve(self)])
        return self
