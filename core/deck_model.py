"""Shared construction and display geometry for conventional miniSim decks."""
from .grid import Grid
from .parser import MD
from .physics import TwoPhase
from .black_oil import BlackOil


def build_model(case):
    if case["MODEL"] == "COMPOSITIONAL":
        if "." in __package__:
            from ..compositional.model import Compositional
        else:
            from compositional.model import Compositional
        return Compositional(Grid(case),case)
    model = BlackOil if case["MODEL"] == "BLACK_OIL" else TwoPhase
    return model(Grid(case), case)


def geometry(case, grid=None):
    """Return common geometry in metres and permeability in mD."""
    data = dict(shape=grid.shape, size=grid.size, xyz=grid.xyz, por=grid.por)
    perm = grid.perm/MD
    if "LAYER_DZ" in case:
        data.update(layer_dz=case["LAYER_DZ"], netgross=grid.ntg, pv_ref=grid.pv)
    data["ki"], data["kj"], data["kk"] = perm.T
    return data
